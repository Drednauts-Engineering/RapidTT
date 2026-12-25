from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41 import kv_plan
from rapidtt.v41.compressor import compress, key, query
from rapidtt.v41.graph import Storage
from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, plan
from tests.v41_graph import Plan


def weight(name):
    if name.endswith('.attn_compressor_norm.weight'):
        return np.linspace(1.5, 0.5, 512, dtype='f')
    if name.endswith('.indexer.k_norm.weight'):
        return np.linspace(-1.5, 1.5, 128, dtype='f')
    raise AssertionError(name)


class CompressPlanTests(unittest.TestCase):
    def test_cache_and_projection_edges_across_batches(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.CBDescriptor.side_effect = lambda size, cores, formats: size
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        self.addCleanup(kv_plan.configure)
        kv_plan.configure(8, 131072)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card], weight=weight), 0, 8)
        storage.context = LONG_CONTEXT
        for batch in (1, 7, 32):
            for layer in (2, 8, 14, 20):
                g = Plan(storage, 0, batch, [])
                g.layer = layer
                spec = plan(layer, batch)
                cfg = spec.config
                values = g.cache(f'attn.global.{layer}', 8*spec.slot_capacity, spec.value_words)
                keys = g.cache(f'attn.keys.{layer}', 8*KEY_RING, 128)
                paired = layer < 20
                latent = g.empty(batch*(1+paired), 512)         # the rows of the gate follow
                normalized = compress(g, latent, values, cfg)
                projected, q, rotated = g.empty(batch, 128), g.empty(batch, 4096), g.empty(batch*32, 128)
                key(g, projected, keys, spec.key_config)
                query(g, q, rotated, cfg, index_start=512)
                self.assertEqual(normalized.shape, (batch, 512))
                self.assertIsNot(normalized, latent)
                self.assertEqual(len(g.ops), 3)
                edges = [set(map(id, tensors)) for _, tensors, _ in g.ops]
                self.assertTrue({id(latent), id(values), id(normalized),
                                 id(g.weights[f'blk.{layer}.attn_compressor_norm.weight'])} <= edges[0])
                self.assertTrue({id(projected), id(keys),
                                 id(g.weights[f'blk.{layer}.indexer.k_norm.weight'])} <= edges[1])
                self.assertTrue({id(q), id(rotated)} <= edges[2])
                carry = f'attn.partial.{layer}'
                if paired:
                    self.assertEqual(g.pages[carry].shape, (8*17, 1024))
                    self.assertIn(id(g.pages[carry]), edges[0])
                else:
                    self.assertNotIn(carry, g.pages)
                for op, (_, tensors, desc) in enumerate(g.ops):
                    reader, writer, compute = desc.kernels
                    self.assertIs(tensors[0], g.ctrl)
                    self.assertTrue(all(t.dtype is tt.uint32 for t in tensors))
                    self.assertLess(sum(desc.cbs), 300 << 10)
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                    heads = int(dict(compute.defines)['RAPIDTT_DSA_Q_HEADS']) if op == 2 else 1
                    work = []
                    for x, row in reader.runtime_args.items():
                        for y, args in row.items():
                            self.assertEqual(args, writer.runtime_args[x][y])
                            first, stride, count = args[:3]
                            tasks = range(first, count, stride)
                            self.assertEqual([len(tasks)], compute.runtime_args[x][y])
                            work.extend(t*heads+h for t in tasks for h in range(heads))
                    self.assertEqual(sorted(work), list(range(batch*(32 if op == 2 else 1))))
        self.assertEqual(len(storage.pages[0]), 11)
        tt.generic_op.assert_not_called()
