import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import LEAF
from rapidtt.v41 import expert_shared, expert_products
from rapidtt.v41.bfp import compress
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_experts import names, swiglu
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.weight_stream import EXPERT, allocate_expert_mailbox, descriptor, pack, place
from tests import test_v41_weight_stream
from tests.v41_graph import execute


class GatePlanTests(unittest.TestCase):
    def test_native_gate_formats(self):
        tt, device, buf = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        tt.TileDescriptor.side_effect = lambda *args: args
        tt.ComputeConfigDescriptor.side_effect = NS
        for m in (1, 2, 4, 8, 16, 32):
            for bits, dtype in ((8, tt.bfloat8_b), (4, tt.bfloat4_b)):
                with self.subTest(m=m, bits=bits):
                    plan = descriptor(tt, device, EXPERT[0], buf, buf, buf, 1, buf, m, bits=bits)
                    cb = {i: (fmt, page, tile) for _, formats in plan.cbs
                          for i, fmt, page, tile in formats}
                    self.assertNotIn(5, cb)
                    self.assertEqual(cb[1][0], dtype)
                    self.assertEqual(cb[16], (tt.bfloat16, m*64, (m, 32, False) if m < 32 else None))
                    self.assertTrue(plan.kernels[-1].config.fp32_dest_acc_en)
                    self.assertEqual(plan.kernels[-1].config.math_fidelity, tt.MathFidelity.HiFi4)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class GateDeviceTests(unittest.TestCase):
    def test_the_shared_expert(self):
        """One to eight rows, as the engine runs them. Every output of a matrix is one of its inputs, so Down shows what the
        SwiGLU of Gate and Up has left in BF16."""
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        box, mid = allocate_expert_mailbox(tt, card), expert_products.allocate_mid(tt, card)
        for t in box, mid:
            self.addCleanup(tt.deallocate, t)
        n, k = EXPERT[0][:2]
        i, j = np.arange(n), np.arange(k)
        gate, up, down = (97*i+13) % k, (83*i+719) % k, (89*j+7) % n
        weights, pinned = [], {}
        for name, columns, inputs in zip(names(0, None), (gate, up, down), (k, k, n), strict=True):
            w = np.zeros((len(columns), inputs), 'H')
            w[np.arange(len(columns)), columns] = 0x3f80        # 1, exact in BFP4
            weights.append(place(tt, card, compress(pack(Tensor(name, w.shape, 30), w), 4)))
            pinned[name] = (LEAF, *w.shape, weights[-1].buffer_address())
        dev = NS(tt=tt, cards=[card, card], expert_mailboxes=[box, box], expert_set=NS(mid=[mid.buffer_address()]*2),
                 pinned=pinned, dense_bits={(LEAF, at): 4 for *_, at in pinned.values()})
        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        for rows in range(1, 9):
            with self.subTest(rows=rows):
                g = Graph(storage, LEAF, rows, [])
                self.addCleanup(g.close)
                src, out = g.bf16(rows, k), g.empty(rows, k)
                expert_shared.append(g, src, out)
                for replay in range(2):
                    x = rng.integers(-112, 113, (rows, k)).astype('f') / 8
                    tt.copy_host_to_device_tensor(tt.Tensor(x, tt.bfloat16), src)
                    execute(g)
                    np.testing.assert_allclose(out.cpu().to_numpy().view('f'), swiglu(x[:, gate], x[:, up])[:, down],
                                               rtol=1/128, err_msg=f'replay {replay}')


if __name__ == '__main__':
    unittest.main()
