"""The grids and the buffers of the dense matrices of a step, and two of its programs on a card: the choice of the experts, and O_b."""
import os
import unittest
from types import MappingProxyType, SimpleNamespace as NS

import numpy as np

from tests.v41_graph import activations, execute, weights


class _MockCoreCoord:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _MockCoreRange:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi


class _MockCoreRangeSet:
    def __init__(self, ranges):
        self.ranges = list(ranges)


class _MockRuntimeArgs(dict):
    def __getitem__(self, k):
        if k not in self:
            super().__setitem__(k, {})
        return super().__getitem__(k)


class _MockBuf:
    def __init__(self, addr, shape, dtype, page):
        self._addr, self.shape, self.dtype, self._page = addr, shape, dtype, page

    def buffer_address(self):
        return self._addr

    def buffer_page_size(self):
        return self._page


class _MockTT:
    bfloat16 = 'bf16'
    bfloat8_b = 'bfp8'
    bfloat4_b = 'bfp4'
    float32 = 'fp32'
    uint32 = 'u32'

    class DataMovementProcessor:
        RISCV_0 = 'riscv0'
        RISCV_1 = 'riscv1'

    class NOC:
        NOC_0 = 'noc0'
        NOC_1 = 'noc1'

    class MathFidelity:
        HiFi2 = 'hifi2'
        HiFi4 = 'hifi4'

    CoreCoord = _MockCoreCoord
    CoreRange = _MockCoreRange
    CoreRangeSet = _MockCoreRangeSet
    RuntimeArgs = _MockRuntimeArgs

    class TileDescriptor:
        def __init__(self, h, w, t):
            self.h, self.w, self.t = h, w, t

    class CBFormatDescriptor:
        def __init__(self, i, dt, page, tile=None):
            self.buffer_index, self.dtype, self.page, self.tile = i, dt, page, tile

    class CBDescriptor:
        def __init__(self, total, cores, fmts):
            self.total, self.cores, self.format_descriptors = total, cores, fmts

    class DataMovementConfigDescriptor:
        def __init__(self, proc, noc):
            self.proc, self.noc = proc, noc

    class ComputeConfigDescriptor:
        def __init__(self, **kw):
            self.kw = kw

    class KernelDescriptor:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class ProgramDescriptor:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class TensorAccessorArgs:
        def __init__(self, b):
            self.b = b

        def get_compile_time_args(self):
            return [0, 0]

    @staticmethod
    def ReaderConfigDescriptor():
        return ('reader',)

    @staticmethod
    def WriterConfigDescriptor():
        return ('writer',)


class _MockDev:
    def compute_with_storage_grid_size(self):
        return _MockCoreCoord(11, 10)


class Descriptors(unittest.TestCase):
    def _cb_ids(self, desc):
        return {f.buffer_index for c in desc.cbs for f in c.format_descriptors}

    def _defs(self, desc, idx=0):
        return dict(desc.kernels[idx].defines)

    def _rect(self, desc):
        r = desc.kernels[0].core_ranges.ranges[0]
        return (r.lo.x, r.lo.y, r.hi.x - r.lo.x + 1, r.hi.y - r.lo.y + 1)

    def test_balanced_grids_and_dual_root(self):
        from rapidtt.v41 import weight_stream

        tt, dev = _MockTT(), _MockDev()
        jobs = _MockBuf(0x1000, (1, weight_stream.WORDS), tt.uint32, weight_stream.WORDS * 4)

        # Q_a with its result in L1: 6x10 cores from x=3 on, with a root without stripes in each of the ten rows. One burst in flight fills
        # the six slots without a queue at the DRAM.
        qa_x = _MockBuf(0x2000, (6, 5120), tt.bfloat16, 10240)
        qa_out = _MockBuf(0x3000, (10, 1024), tt.bfloat16, 2048)
        qa_j = _MockBuf(0x4000, (6, 34560), tt.float32, 34560 * 4)
        d_qa = weight_stream.descriptor(
            tt, dev, weight_stream.QKV[0], qa_x, qa_out, jobs, 1, qa_j, 8,
            bits=8, midtile=True, mid_page=2048,
            mailbox=0x8000, tp_dense=True, qa_l1=0x9000,
        )
        self.assertEqual(self._rect(d_qa), (3, 0, 6, 10))
        defs_qa = self._defs(d_qa)
        self.assertEqual(defs_qa['RAPIDTT_CAST_DUAL_ROOT'], '1')
        self.assertEqual(defs_qa['RAPIDTT_PROJ_DEPTH'], '1')
        self.assertEqual(defs_qa['RAPIDTT_PROJ_SLOTS'], '6')
        self.assertEqual(defs_qa['RAPIDTT_CAST_AHEAD'], '5')
        self.assertIn(3, self._cb_ids(d_qa))

        # Q_a with its result in DRAM (layers 0 and 20): 8x7 cores from x=2 on
        d_qa_dram = weight_stream.descriptor(
            tt, dev, weight_stream.QKV[0], qa_x, qa_out, jobs, 1, qa_j, 8,
            bits=8, midtile=True, mid_page=2048,
            mailbox=0x8000, tp_dense=True,
        )
        self.assertEqual(self._rect(d_qa_dram), (2, 0, 8, 7))
        self.assertEqual(self._defs(d_qa_dram)['RAPIDTT_PROJ_SLOTS'], '4')

        # O_a, which reads the heads from L1: 8x8 cores from x=2 on, two groups of 8x4 (test_v41_parallel.py)
        oa_x = _MockBuf(0x2000, (12, 4096), tt.bfloat16, 8192)
        oa_out = _MockBuf(0x3000, (16, 1024), tt.bfloat16, 2048)
        d_oa = weight_stream.descriptor(
            tt, dev, weight_stream.OA_SLICE, oa_x, oa_out, jobs, 1, oa_out, 8,
            bits=4, midtile=True, mid_page=2048,
            mailbox=0x8000, tp_dense=True, tp_l1=0xa000,
        )
        self.assertEqual(self._rect(d_oa), (2, 0, 8, 8))
        self.assertEqual(self._defs(d_oa)['RAPIDTT_CAST_DUAL_ROOT'], '1')
        self.assertIn(3, self._cb_ids(d_oa))

        # O_b: 5x8 cores from x=3 on, one stripe for each
        ob_in = _MockBuf(0x2000, (64, 1024), tt.bfloat16, 2048)
        ob_out = _MockBuf(0x4000, (6, 5120), tt.float32, 20480)
        d_ob = weight_stream.descriptor(
            tt, dev, weight_stream.OB_CARD, ob_in, ob_out, jobs, 1, ob_out, 8,
            bits=4, midtile=True, mid_page=2048, mailbox=0x8000,
            tp_dense=True, among=(40, 160),
        )
        self.assertEqual(self._rect(d_ob), (3, 0, 5, 8))
        defs_ob = self._defs(d_ob)
        self.assertEqual(defs_ob['RAPIDTT_PROJ_DEPTH'], '1')
        self.assertEqual(defs_ob['RAPIDTT_PROJ_SLOTS'], '6')
        self.assertEqual(defs_ob['RAPIDTT_CAST_AHEAD'], '5')
        self.assertEqual(defs_ob['RAPIDTT_CAST_DUAL_ROOT'], '1')
        self.assertEqual(defs_ob['RAPIDTT_OUT_STRIPE'], '40')
        self.assertIn(3, self._cb_ids(d_ob))

        # Q_b: 9x10 cores from x=1 on, with at most 3 stripes for each; or the rectangle that the caller asks for
        qb_out = _MockBuf(0x4000, (6, 34560), tt.float32, 34560 * 4)
        d_qb = weight_stream.descriptor(
            tt, dev, (8192, 1280, 1, weight_stream.SECOND), qa_out, qb_out, jobs, 1, qb_out, 8,
            bits=4, midtile=True, mid_page=2048, mailbox=0x8000, tp_l1=0xb000, tp_dense=True,
        )
        self.assertEqual(self._rect(d_qb), (1, 0, 9, 10))
        self.assertEqual(self._defs(d_qb)['RAPIDTT_CAST_DUAL_ROOT'], '1')

        d_qb88 = weight_stream.descriptor(
            tt, dev, (8192, 1280, 1, weight_stream.SECOND), qa_out, qb_out, jobs, 1, qb_out, 8,
            bits=4, midtile=True, mid_page=2048, mailbox=0x8000, tp_l1=0xb000, tp_dense=True, qb_rect=(11, 8),
        )
        self.assertEqual(self._rect(d_qb88), (0, 0, 11, 8))
        self.assertEqual(self._defs(d_qb88)['RAPIDTT_CAST_DUAL_ROOT'], '1')

    def test_vec_mfpu_pages_bank_rotation(self):
        from rapidtt.v41 import fpu_products

        rng = np.random.default_rng(123)
        w_route = rng.standard_normal((384, 5120), dtype=np.float32) * np.float32(0.05)
        pages = fpu_products._pages(w_route)
        self.assertEqual(pages.shape, (60 * 8, 2048))
        u = w_route.view(np.uint32)
        hi = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        a = hi.reshape(12, 2, 16, 160, 2, 16).transpose(0, 3, 1, 4, 2, 5).copy().view(np.uint32).reshape(60, 8, 2048)
        rot = pages.reshape(60, 8, 2048)
        for t in range(60):
            for logical in range(8):
                dram_slot = (logical + t) % 8
                np.testing.assert_array_equal(rot[t, dram_slot], a[t, logical])


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'device only')
class OnCard(unittest.TestCase):
    def test_route_select_top_edge_cases(self):
        """The choice for the target (6 of 384) and for the draft model (3 of 128): the IDs of the CPU, and its weights to the last bits.
        Rows with ties, -0, -inf and NaN."""
        import ttnn as tt
        from rapidtt.v41 import expert_router
        from rapidtt.v41.reference_experts import route as cpu_route
        from rapidtt.v41.graph import Graph, Storage

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=16 << 20)
        try:
            rng = np.random.default_rng(4242)
            for draft in (False, True):
                experts = 128 if draft else 384
                top = 3 if draft else 6
                bias = rng.standard_normal((1, experts), dtype=np.float32) * np.float32(0.05)
                logits = rng.standard_normal((6, experts), dtype=np.float32) * np.float32(0.5)
                logits[1, :] = np.float32(-1.25)
                logits[2, :] = np.float32(-10.0)
                logits[2, [17, 3, 120, 64, 65, 99, 100, 101]] = np.float32(-2.0)
                logits[3, :] = np.float32(-0.0)
                logits[4, experts - 1] = np.float32(-np.inf)
                logits[5, 7] = np.float32(np.nan)
                for b_vec in (np.zeros((1, experts), dtype=np.float32), bias):
                    dev = NS(tt=tt, cards=[card])
                    st = Storage(dev, 0, 1)
                    g = Graph(st, 0, 6, [])
                    x_t = g.const(logits)
                    b_t = g.const(b_vec)
                    out_t = g.empty(6, 32)
                    expert_router.select(g, x_t, b_t, out_t, draft=draft)
                    for fn, ts, ds in g.ops:
                        fn(ts, ds)
                    tt.synchronize_device(card)
                    got = out_t.cpu().to_numpy().view(np.uint32).reshape(6, 32)
                    valid = np.isfinite(logits).all(axis=1) & np.isfinite(b_vec).all()
                    np.testing.assert_array_equal(got[:, 2 * top], ~valid, err_msg=f'bad flag mismatch draft={draft}')
                    np.testing.assert_array_equal(got[~valid, :2 * top], 0)
                    np.testing.assert_array_equal(got[:, 2 * top + 1:], 0)
                    if not draft:
                        ref_ids, ref_w = cpu_route(logits[valid], b_vec)
                        np.testing.assert_array_equal(got[valid, :top], ref_ids)
                        np.testing.assert_allclose(got[valid, top:2 * top].view('f'), ref_w, rtol=4e-6, atol=1e-7)
                    else:
                        for r in np.nonzero(valid)[0]:
                            x = logits[r].astype(np.float64)
                            score = np.sqrt(np.logaddexp(0.0, x)).astype(np.float32)
                            ranked = (score + b_vec[0]).astype(np.float32)
                            ranked[ranked == 0] = 0.0
                            order = np.argsort(-ranked, kind='stable')[:top]
                            ids = np.sort(order).astype(np.uint32)
                            w = (1.5 * score[ids] / (score[ids].sum() + 1e-20)).astype(np.float32)
                            np.testing.assert_array_equal(got[r, :top], ids)
                            np.testing.assert_allclose(got[r, top:2 * top].view('f'), w, rtol=4e-6, atol=1e-7)
                    g.close(); st.close()
        finally:
            tt.close_mesh_device(card)

    def test_ob_matches_the_host(self):
        """O_b of a card, in its columns of the rows of the owner and alone: the products that the host computes."""
        import ttnn as tt
        from rapidtt.v41 import weight_stream, parallel
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import OB_CARD, place

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        box = weight_stream.allocate_expert_mailbox(tt, card)
        self.addCleanup(tt.deallocate, box)
        rng = np.random.default_rng(9191)
        pages, w = weights(rng, OB_CARD)
        w_ob = place(tt, card, pages)
        ptr = w_ob.buffer_address()
        dev = NS(tt=tt, cards=[card], expert_mailboxes=[box], pinned={}, dense_bits=MappingProxyType({(0, ptr): 4}))
        st = Storage(dev, 0, 1)
        self.addCleanup(st.close)
        g = Graph(st, 0, 6, [])
        self.addCleanup(g.close)
        full, some = g.buffer('full', 64, 1024, tt.bfloat16), OB_CARD[0]//32
        rows, alone = g.empty(6, 5120), g.empty(6, OB_CARD[0])
        for out, among in *((rows, (first, 160)) for first in range(0, 160, some)), (alone, None):
            parallel._project(g, OB_CARD, full, parallel._jobs(g, (0, ptr, 0)), out, ptr, box.buffer_address(), parallel.PITCH, among=among)
        for replay in range(2):
            x, tiles = activations(rng, 8192)
            tt.copy_host_to_device_tensor(tt.Tensor(tiles.reshape(64, 1024), tt.bfloat16), full)
            execute(g)
            want = x[:6] @ w.T
            np.testing.assert_array_equal(rows.cpu().to_numpy().view('f'), np.tile(want, 160//some), err_msg=f'columns, replay {replay}')
            np.testing.assert_array_equal(alone.cpu().to_numpy().view('f'), want, err_msg=f'alone, replay {replay}')


if __name__ == '__main__':
    unittest.main()
