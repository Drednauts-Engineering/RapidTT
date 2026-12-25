from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41.attention_inputs import output, prepare
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.reference_attention import rms, rotary
from rapidtt.v41.weight_stream import tile_rows
from tests.v41_graph import HEADS, Plan, execute


# The draft has no records, and its window keeps FP32 numbers.
DRAFT = {'RAPIDTT_ATTN_PREFIX': '0', 'RAPIDTT_ATTN_CONTEXT': str(LONG_CONTEXT)}
KV_NORM = 'mtp.0.attn.kv_norm.weight'


def weight(name):
    if name.endswith('q_a_norm.weight'):
        return np.linspace(-1.5, 2, 1280, dtype='f')
    if name.endswith(('kv_a_norm.weight', KV_NORM)):
        return np.linspace(0.5, 1.5, 512, dtype='f')
    raise AssertionError(name)


class PreparePlanTests(unittest.TestCase):
    def graph(self, layer, batch):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBDescriptor.side_effect = lambda size, cores, formats: size
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        g = Plan(Storage(SimpleNamespace(tt=tt, cards=[card], weight=weight), 0, 1), 0, batch, [])
        g.layer = layer
        return g

    def check(self, g, edges, work):
        """Which buffers every launch has, and that its cores share out all rows and heads."""
        for (_, tensors, desc), expected, n in zip(g.ops, edges, work, strict=True):
            self.assertTrue(set(map(id, expected)) <= set(map(id, tensors)))
            reader, writer, compute = desc.kernels
            self.assertLess(sum(desc.cbs), 300 << 10)
            self.assertTrue(compute.config.fp32_dest_acc_en)
            self.assertIs(compute.config.unpack_to_dest_mode[0], g.tt.UnpackToDestMode.UnpackToDestFp32)
            assigned = []
            for x, row in reader.runtime_args.items():
                for y, args in row.items():
                    self.assertEqual(args, writer.runtime_args[x][y])
                    first, stride, count = args[:3]
                    self.assertEqual(args[3:3+len(tensors)], [t.buffer_address() for t in tensors])
                    tasks = range(first, count, stride)
                    self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
                    assigned.extend(tasks)
            self.assertEqual(sorted(assigned), list(range(n)))
        g.tt.generic_op.assert_not_called()

    def test_target(self):
        """The owner's hub writes the packet for all cards; each card rotates the output of its 16 heads back."""
        for layer, b, lookup in ((0, 1, False), (2, 5, True), (7, 8, False), (24, 8, True)):
            with self.subTest(layer=layer, batch=b):
                g = self.graph(layer, b)
                cfg = plan(layer, b).config
                merged, window, packet = g.empty(b, 34560), g.empty(160, 512), g.bf16(2*b, 1024)
                qr = g.empty(b, 1280) if lookup else None
                slab, out = g.empty(110*48, 1024), g.bf16(b*2, 4096)
                coeffs = prepare(g, merged, None, qr, window, cfg, fan=packet)
                output(g, slab, out, {**cfg, **HEADS})
                self.assertEqual({f'blk.{layer}.attn_kv_a_norm.weight', *([f'blk.{layer}.attn_q_a_norm.weight'] if lookup else [])},
                                 set(g.weights))
                self.check(g, ([g.ctrl, merged, window, coeffs, packet, *([qr] if lookup else [])], [g.ctrl, slab, out]),
                           (2*b, 16*b))

    def test_draft_on_one_card(self):
        g = self.graph(0, 5)
        merged, q, window, pv, out = g.empty(5, 34560), g.empty(5*64, 512), g.empty(160, 512), g.empty(5*32, 1024), g.bf16(5*8, 4096)
        prepare(g, merged, q, None, window, DRAFT, kv_norm=KV_NORM)
        output(g, pv, out, DRAFT)
        self.check(g, ([g.ctrl, merged, window], [merged, q], [g.ctrl, pv, out]), (2*5, 64*5, 64*5))
        self.assertTrue(set(map(id, g.ops[0][1])) & set(map(id, g.ops[1][1])) - {id(merged)})      # the coefficients
        seed = self.graph(0, 6)
        kv = seed.empty(6, 512)
        prepare(seed, kv, None, None, window, DRAFT, kv_norm=KV_NORM, seed=True)
        self.check(seed, ([seed.ctrl, kv, window],), (6,))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class PrepareDeviceTests(unittest.TestCase):
    def test_norms_rotations_and_cache_against_cpu(self):
        import ttnn as tt
        from rapidtt.v41.executor import controls
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card], weight=weight), 0, 3)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        schedule = [(1, 159), (1, 160), (0, 2047), (2, 0)]
        b = len(schedule)
        g = Graph(storage, 0, b, [])
        self.addCleanup(g.close)
        g.layer = 0
        # The controls of a private context may have several slots (see draft.py).
        slots, positions = zip(*schedule)
        g.ctrl = g.const(controls(positions, slots, LONG_CONTEXT+5))
        merged = rng.standard_normal((b, 34560), dtype='f')
        qb, qa, kv = np.split(merged, (32768, 34048), axis=1)
        qa *= 2.5
        kv *= 0.3
        # Epsilon-dominated, all-zero and final-lane-only inputs.
        qa[1] *= 1.e-11
        kv[1] *= 1.e-10
        qa[2:] = kv[2:] = 0
        qb[1:3] *= 1.e-10
        qa[3:, -1], kv[3:, -1] = 32, -24
        tiles = rng.standard_normal((b*32, 1024), dtype='f')
        window = g.const(np.full((3*160, 512), np.nan, 'f'))
        q, out = g.empty(b*64, 512), g.bf16(b*8, 4096)
        prepare(g, g.const(merged), q, None, window, DRAFT, kv_norm=KV_NORM)
        output(g, g.const(tiles), out, DRAFT)
        execute(g)

        scale = np.sqrt(np.mean(qa.astype('d')**2, axis=-1, keepdims=True)+1.e-20)
        actual_q = q.cpu().to_numpy().view('f').reshape(b, 64, 512)
        cache = window.cpu().to_numpy().view('f')
        actual_out = tt.to_dtype(out.cpu(), tt.float32).to_numpy().reshape(b, 64, 512)
        untouched = np.ones(len(cache), bool)
        for r, (slot, pos) in enumerate(schedule):
            page = slot*160+pos%160
            untouched[page] = False
            query = rotary((qb[r]/scale[r]).reshape(64, 512), pos, False)
            value = rotary(rms(kv[r].astype('d'), weight(KV_NORM)), pos, False)
            np.testing.assert_allclose(actual_q[r], query, rtol=2.e-5, atol=2.e-5)
            np.testing.assert_allclose(cache[page], value, rtol=2.e-5, atol=2.e-5)
            pv = np.vstack([tile_rows(group, 32, 32) for group in tiles.reshape(b, 2, 16, 1024)[r]])
            expected = rotary(pv.astype('d'), pos, False, inverse=True)
            np.testing.assert_allclose(actual_out[r], expected, rtol=0.008, atol=1.e-5)
        self.assertTrue(np.isnan(cache[untouched]).all())
