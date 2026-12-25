import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_weights import CPU
from rapidtt.v41.weight_stream import host_u32
from rapidtt.v41.sfpu_products import vector


class VectorTests(unittest.TestCase):
    def test_all_rows_plan(self):
        """The matrix is on the card once, and the arguments are the same for all cores: each knows its strips by its own number."""
        from tests import test_v41_weight_stream
        from tests.test_v41_compressor_inputs import Plan

        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        data = {'qb': np.zeros((4096, 1280), 'f')}
        storage = Storage(SimpleNamespace(tt=tt, cards=[card], weight=data.__getitem__), 0, 1)
        for batch, together in (8, 3), (1, 4):          # strips whose sums have room in the registers
            g = Plan(storage, 0, batch, [])
            x, y = g.empty(batch, 1280), g.empty(batch, 4096)
            vector(g, x, 'qb', y, 4096, 1280)
            (_, (src, w, dst), desc), = g.ops
            self.assertIs(w, storage.fixed[0]['vector', 'qb'])
            self.assertEqual((w.words.shape, src, dst), ((5120, 1024), x, y))
            for k in desc.kernels:
                self.assertEqual(k.common_runtime_args, [1024, *(t.buffer_address() for t in (x, w, y))])
                defines = dict(k.defines)
                self.assertEqual({k: v for k, v in defines.items() if k.startswith('VECTOR_')},
                                 dict(VECTOR_CORES='110', VECTOR_ROWS=str(batch), VECTOR_BLOCKS='5', VECTOR_TOGETHER=str(together), VECTOR_RING=str(2*together),
                                      VECTOR_SORTED='1', VECTOR_PITCH=str(4*4096), VECTOR_FIRST='0'))
            self.assertEqual(desc.kernels[2].config.unpack_to_dest_mode[:4],
                             [tt.UnpackToDestMode.UnpackToDestFp32]*3+[tt.UnpackToDestMode.Default])
            cbs = {i: size for size, ((i, dtype, page),) in desc.cbs if page == 4096}
            self.assertEqual(cbs, {0: (1+(batch > 4))*5*4096, 1: 2*together*5*4096, 2: (1+(batch > 4))*5*4096, 16: 8192})
        tt.generic_op.assert_not_called()

    @unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
    def test_hc_and_router_replay(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        rng = np.random.default_rng(1017)
        for batch, stem, m, k in ((1, 'hc_attn_fn', 24, 20480), (32, 'hc_ffn_fn', 24, 20480),
                                  (7, 'ffn_gate_inp', 384, 5120), (1, 'ffn_gate_inp', 384, 5120),
                                  (1, 'indexer.attn_q_b', 4096, 1280)):
            with self.subTest(batch=batch, stem=stem):
                name = f'blk.7.{stem}.weight'
                raw = rng.standard_normal((m, k), dtype=np.float32)
                # Slide a cancellation across all eight lanes. With unit input
                # the first row yields 1 left-to-right and 0 in adjacent pairs.
                raw[:6] = 0
                # Same-lane additions across four K faces, then a tile boundary.
                raw[5, [0, 256, 512, 768, 1024]] = [2**25, 1, -2**25, 1, 1]
                for j in range(5):
                    raw[j, j:j+4] = [2**25, 1, -2**25, 1]
                if m == 384:
                    raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
                tensor = Tensor(name, raw.shape, 30 if raw.dtype == np.uint16 else 0)
                dev = CPU(SimpleNamespace(tensors={name: tensor}, read=lambda name, index=None: raw))
                dev.tt, dev.cards = tt, [card]
                storage = Storage(dev, 0, batch)
                self.addCleanup(storage.close)
                g = Graph(storage, 0, batch, [])
                self.addCleanup(g.close)
                src = g.const(np.zeros((batch, k), np.float32))
                padded = (m+15)//16*16
                dst = g.empty(batch, padded)
                g.linear(src, name, dst)
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                g.capture()
                poison = host_u32(tt, np.full((batch, padded), 0xffffffff, np.uint32))
                for sign in (1, -1):
                    x = rng.standard_normal((batch, k), dtype=np.float32)
                    x[0, :8] = x[0, [256, 512, 768, 1024]] = sign
                    tt.copy_host_to_device_tensor(host_u32(tt, x.view(np.uint32)), src)
                    tt.copy_host_to_device_tensor(poison, dst)
                    tt.execute_trace(card, g.trace, blocking=True)
                    words = dst.cpu().to_numpy()
                    np.testing.assert_array_equal(words[:, :m], dev.linear(name, x).view(np.uint32))
                    np.testing.assert_array_equal(words[:, m:], 0)
