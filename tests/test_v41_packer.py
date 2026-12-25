import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.v41 import parallel
from rapidtt.v41.bfp import compress
from rapidtt.v41.graph import Graph, Storage, expert_mailbox
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.weight_stream import EXPERT, LINEAR, OA_SLICE, OUTPUT, QKV, allocate_expert_mailbox, descriptor, host_u32, midtile_shape, pack, place, tile_m
from tests import test_v41_weight_stream
from tests.v41_graph import execute, tile_rows


class PackerPlanTests(unittest.TestCase):
    def setUp(self):
        self.tt, self.device, self.buf = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        self.tt.CBFormatDescriptor.side_effect = lambda *args: args
        self.tt.TileDescriptor.side_effect = lambda *args: args
        self.tt.ComputeConfigDescriptor.side_effect = NS

    def plan(self, dims, m, bits):
        buf = self.buf
        return descriptor(self.tt, self.device, dims, buf, buf, buf, 1, buf, m, bits=bits)

    def test_native_intermediate_buffers_and_stripes(self):
        tt = self.tt
        for dims, output in ((QKV[0], 17), (OUTPUT[0], 16)):
            for m in (1, 2, 4, 8, 16, 32):
                for bits, dtype in ((8, tt.bfloat8_b), (4, tt.bfloat4_b)):
                    with self.subTest(mode=dims[-1], m=m, bits=bits):
                        plan = self.plan(dims, m, bits)
                        cb = {i: (size, fmt, page, shape) for size, formats in plan.cbs
                              for i, fmt, page, shape in formats}
                        tile = (m, 32, False) if m < 32 else None
                        self.assertNotIn(5, cb)
                        self.assertEqual(cb[output][1:], (tt.bfloat16, m*64, tile))
                        self.assertEqual(cb[1][1], dtype)
                        if dims == QKV[0]:
                            self.assertEqual(cb[16], (m*256, tt.float32, m*128, tile))
                            self.assertLessEqual(cb[17][0], 2048)
                        else:
                            self.assertNotIn(17, cb)
                        for kernel in plan.kernels:
                            self.assertEqual(int(dict(kernel.defines)['RAPIDTT_BF16_CB']), output)
                        _, writer, compute = plan.kernels
                        self.assertTrue(compute.config.fp32_dest_acc_en)
                        self.assertEqual(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                        for x, column in writer.runtime_args.items():
                            for y, args in column.items():
                                first, length = args[3:5]
                                expected = [1, length, first] if dims == QKV[0] else [1, length]
                                self.assertEqual(compute.runtime_args[x][y], expected)

    def test_the_last_program_of_a_pair_has_fp32_only(self):
        for dims in (QKV[1], OUTPUT[1], EXPERT[1], (128, 512, 1, LINEAR)):
            cb = {i: fmt for _, formats in self.plan(dims, 16, 8).cbs for i, fmt, _, _ in formats}
            self.assertEqual(cb[16], self.tt.float32)
            self.assertNotIn(17, cb)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class PackerDeviceTests(unittest.TestCase):
    def test_the_first_programs_of_the_pairs(self):
        """Q_a with the keys and values, and O_a, of one to eight rows, as the engine runs them, in both formats that they can
        have. They leave BF16 for the next program, a row or tiles. Q_a also writes FP32, for the joined rows."""
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        box = allocate_expert_mailbox(tt, card)
        self.addCleanup(tt.deallocate, box)
        dev = NS(tt=tt, cards=[card], expert_mailboxes=[box], pinned={}, dense_bits={})
        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        for dims, run in (QKV[0], self.query), (OA_SLICE, self.output):
            n, k, groups, _ = dims
            # Two exact powers of two in distinct BFP blocks. The sum has
            # meaningful low FP32 bits, so joining a widened BF16 tile fails.
            i = np.arange(n)
            a, b = (97*i+13) % k, (97*i+13+k//2) % k
            group = i // (n//groups)
            w = np.zeros((n, k), 'H')
            w[i, a], w[i, b] = 0x3f80, 0xbd00  # 1, -1/32
            pages = pack(Tensor('test', w.shape, 30), w)
            for bits in (4, 8):
                weight = place(tt, card, compress(pages, bits))
                dev.dense_bits[0, weight.buffer_address()] = bits
                for rows in (1, 2, 3, 6, 8):
                    with self.subTest(run.__name__, bits=bits, rows=rows):
                        g = Graph(storage, 0, rows, [])
                        self.addCleanup(g.close)
                        x = rng.integers(-128, 128, (rows, groups, k)).astype('f')
                        run(tt, g, weight.buffer_address(), x, x[:, group, a] - x[:, group, b]/32)

    def project(self, tt, g, dims, ptr, src, width, page, expected, joined=None, **options):
        m = tile_m(g.batch)
        out = g.bf16(*(midtile_shape(dims, m, page) if m > 1 else (1, width)))
        parallel._project(g, dims, src, parallel._jobs(g, (ptr, 0, 0)), out, ptr, expert_mailbox(g), page, joined, **options)
        execute(g)
        got = tt.to_dtype(out.cpu(), tt.float32).to_numpy()
        np.testing.assert_allclose(tile_rows(got, m)[:g.batch] if m > 1 else got, expected[:, :width], rtol=1/128)

    def query(self, tt, g, ptr, x, expected):
        rows, _, k = x.shape
        src, joined = g.bf16(rows, k), g.empty(rows, 34560)
        tt.copy_host_to_device_tensor(tt.Tensor(x.reshape(rows, k), tt.bfloat16), src)
        tt.copy_host_to_device_tensor(host_u32(tt, np.full((rows, 34560), -1017., 'f').view('I')), joined)
        self.project(tt, g, QKV[0], ptr, src, 1280, None if rows < 3 else parallel.PITCH, expected, joined)
        merged = joined.cpu().to_numpy().view('f')
        np.testing.assert_array_equal(merged[:, :32768], -1017.)
        np.testing.assert_array_equal(merged[:, 32768:], expected)

    def output(self, tt, g, ptr, x, expected):
        rows, groups, k = x.shape
        # The heads are tiles of m rows in the L1 slab: plane 27, 4 KiB on each core (v41_attention_slab.hpp).
        image = np.zeros((tile_m(rows), groups, k), 'f')
        image[:rows] = x
        tiles = image.reshape(len(image), groups, -1, 2, 16).transpose(1, 2, 3, 0, 4)
        words = (np.ascontiguousarray(tiles).view('I') >> 16).astype('H').reshape(-1, 2048).view('I')
        planes = np.zeros((110, 48, 1024), 'I')
        planes[:len(words), 27] = words
        slab = parallel._slab(g)
        tt.copy_host_to_device_tensor(host_u32(tt, planes.reshape(-1, 1024)), slab)
        self.project(tt, g, OA_SLICE, ptr, g.bf16(rows*groups, k), OA_SLICE[0], parallel.PITCH, expected, l1=slab.buffer_address())


if __name__ == '__main__':
    unittest.main()
