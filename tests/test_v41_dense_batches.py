"""The dense programs of a step with as many cores as they can use: their descriptors, and what they compute on a card.

- the gates of the hyper-connections, whose 20 helpers pass their sums of squares on
- the norms of the streams, several rows for each core and both NoCs for the results
- the products by Q_a (6x10 cores), Q_b (9x10) and O_a (8x8), where one core reads the input for all
- the shared expert, whose input the core with the least work reads"""
from collections import defaultdict
from functools import partial
import os
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from tests.v41_graph import activations, tile_rows, weights


def _read_np(tt, t):
    if t.dtype == tt.bfloat16:
        return np.asarray(tt.to_dtype(t.cpu(), tt.float32).to_numpy()).copy()
    return np.asarray(t.cpu().to_numpy()).copy()


def _bf16_f32(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).view(np.float32)


def _bfp_pages(rng, count, bits, distinct=64):
    from rapidtt.v41 import bfp
    x = rng.standard_normal((distinct, 8192), dtype=np.float32) * np.float32(0.05)
    raw = ((x.view(np.uint32) + 0x8000) >> 16).astype(np.uint16).view(np.uint32).reshape(distinct, 4096)
    comp = bfp.compress(np.ascontiguousarray(raw), bits)
    return np.ascontiguousarray(comp[np.arange(count) % distinct])


def _mock_tt():
    tt = MagicMock()
    tt.bfloat16 = 'bf16'
    tt.bfloat8_b = 'bfp8'
    tt.bfloat4_b = 'bfp4'
    tt.float32 = 'fp32'
    tt.uint32 = 'u32'
    tt.CoreCoord.side_effect = lambda x, y: NS(x=x, y=y)
    tt.CoreRange.side_effect = lambda lo, hi: NS(lo=lo, hi=hi)
    tt.CoreRangeSet.side_effect = lambda rs: NS(ranges=list(rs))
    tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    tt.TileDescriptor.side_effect = lambda h, w, t: NS(h=h, w=w, t=t)
    tt.CBFormatDescriptor.side_effect = lambda i, dt, page, tile=None: NS(buffer_index=i, dtype=dt, page=page, tile=tile)
    tt.CBDescriptor.side_effect = lambda total, cores, fmts: NS(total=total, cores=cores, format_descriptors=list(fmts))
    tt.DataMovementConfigDescriptor.side_effect = lambda proc, noc: NS(proc=proc, noc=noc)
    tt.ComputeConfigDescriptor.side_effect = lambda **kw: NS(**kw)
    tt.KernelDescriptor.side_effect = lambda **kw: NS(**kw)
    tt.ProgramDescriptor.side_effect = lambda **kw: NS(**kw)
    tt.TensorAccessorArgs.side_effect = lambda b: NS(get_compile_time_args=lambda: [0, 0])

    def _empty(shape, dtype, **kw):
        mul = 2 if dtype == tt.bfloat16 else 4
        b = NS(shape=tuple(shape), dtype=dtype, buffer_page_size=lambda: shape[1] * mul)
        b.buffer_address = lambda: id(b)
        return b

    tt.empty.side_effect = _empty
    return tt


class Descriptors(unittest.TestCase):
    def test_hc_sq_fwd_cb_aliases_and_tail_shrink(self):
        from rapidtt.v41 import fpu_products
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        weights = {
            'blk.0.hc_attn_fn.weight': np.zeros((24, 20480), np.float32),
            'blk.0.ffn_gate_inp.weight': np.zeros((384, 5120), np.float32),
        }
        store = NS(tensors={k: NS(shape=v.shape) for k, v in weights.items()})
        dev = NS(tt=tt, cards=[card], store=store, weight=weights.__getitem__)
        st = Storage(dev, 0, 1)
        g = Graph(st, 0, 6, [])
        # Pre-populate mock scratch so _scratch doesn't invoke real host_u32
        scratch = g.empty(110, 2096)
        g.weights['fpu.scratch'] = scratch
        g.weights[('vec_mfpu', 'blk.0.hc_attn_fn.weight')] = g.empty(24, 384)
        g.weights[('vec_mfpu', 'blk.0.ffn_gate_inp.weight')] = g.empty(480, 2048)

        # HC with tail -> HC_SQ_FWD=1, CB19 aliases CB0, CB10 aliases CB1/4, tail CBs = (0,1),(1,2),(16,1)
        h_in, dst, scale, base = g.empty(6, 20480), g.empty(6, 32), g.empty(1, 16), g.empty(1, 32)
        fpu_products.project(g, h_in, 'blk.0.hc_attn_fn.weight', dst, 24, 20480, tail=(scale, base))
        _, _, desc = g.ops[-1]
        for k in desc.kernels:
            self.assertEqual(dict(k.defines).get('HC_SQ_FWD'), '1')
        cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in desc.cbs]
        self.assertIn((0, 19), cb_groups)
        self.assertIn((1, 4, 10), cb_groups)
        # Compute kernel unpack_to_dest_mode has CB10 FP32
        self.assertIs(desc.kernels[2].config.unpack_to_dest_mode[10], tt.UnpackToDestMode.UnpackToDestFp32)
        # Tail CBs shrunk to 3 descriptors: (0,1), (1,2), (16,1) = 4 pages total (16 KiB vs 88 KiB)
        tail_cbs = desc.cbs[-3:]
        self.assertEqual([(c.format_descriptors[0].buffer_index, c.total // 4096) for c in tail_cbs],
                         [(0, 1), (1, 2), (16, 1)])

        # Router with tail -> HC_SQ_FWD NOT set
        x_in, r_dst, bias = g.empty(6, 5120), g.empty(6, 32), g.empty(1, 384)
        fpu_products.project(g, x_in, 'blk.0.ffn_gate_inp.weight', r_dst, 384, 5120, tail=(bias,))
        _, _, r_desc = g.ops[-1]
        self.assertNotIn('HC_SQ_FWD', dict(r_desc.kernels[0].defines))

    def test_hw_state_normalize_dual_drain_and_aliases(self):
        from rapidtt.v41 import hyper_streams
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card], weight=lambda n: np.ones(5120, 'f'))
        st = Storage(dev, 0, 32)
        g = Graph(st, 0, 6, [])
        g.weights['blk.0.ffn_norm.weight'] = g.empty(1, 5120)
        dst, parts, act = g.empty(6, 5120), g.empty(6, 1280), g.bf16(6, 5120)
        hyper_streams._program(g, 'Normalize', dst, g.weights['blk.0.ffn_norm.weight'], parts, activation=act)
        _, _, d_act = g.ops[-1]
        defs = dict(d_act.kernels[0].defines)
        self.assertEqual(defs['RAPIDTT_DUAL_NOC'], '1')
        self.assertEqual(defs['RAPIDTT_DUAL_DRAIN'], '1')
        cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in d_act.cbs]
        self.assertIn((0, 1), cb_groups)
        self.assertIn((16, 18), cb_groups)
        self.assertIn((17, 19), cb_groups)

        # Without activation -> RAPIDTT_DUAL_DRAIN not set
        hyper_streams._program(g, 'Normalize', dst, g.weights['blk.0.ffn_norm.weight'], parts, activation=None)
        _, _, d_no = g.ops[-1]
        self.assertNotIn('RAPIDTT_DUAL_DRAIN', dict(d_no.kernels[0].defines))

    def test_stream_zero_stripe_root_and_cast_plan_contract(self):
        from rapidtt.v41 import weight_stream

        # Strict default: cast_plan(..., allow_empty=False) MUST return None on zero-length spans
        self.assertIsNone(
            weight_stream.cast_plan(6, 10, 1, [(0, 0, 0)] + [(i, 1, 0) for i in range(59)], 20, 8, weight_stream.QUERY, 81920)
        )
        # Explicit allow_empty=True succeeds and places root at (x0, 0)
        res = weight_stream.cast_plan(
            6, 10, 1, [(0, 0, 0)] + [(i, 1, 0) for i in range(59)], 20, 8, weight_stream.QUERY, 81920,
            x0=3, allow_empty=True,
        )
        self.assertIsNotNone(res)
        w, h, entries = res
        self.assertEqual((w, h), (6, 10))
        self.assertEqual(entries[0], (3, 0, 0))

        # Verify exact worker stripe coverage on QKV.a turbo (6x10), O_a (7x10), and Q_b (9x10)
        tt = _mock_tt()
        dev = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        jobs = NS(shape=(1, weight_stream.WORDS), dtype=tt.uint32, buffer_address=lambda: 0x1000, buffer_page_size=lambda: weight_stream.WORDS * 4)

        def collect_spans(desc):
            rt = desc.kernels[0].runtime_args
            r = desc.kernels[0].core_ranges.ranges[0]
            out = []
            for y in range(r.lo.y, r.hi.y + 1):
                for x in range(r.lo.x, r.hi.x + 1):
                    args = rt[x][y]
                    out.append((x, y, args[3], args[4], args[5]))  # x, y, first, length, group
            return out

        qa_x = NS(shape=(6, 5120), dtype=tt.bfloat16, buffer_address=lambda: 0x2000, buffer_page_size=lambda: 10240)
        qa_out = NS(shape=(10, 1024), dtype=tt.bfloat16, buffer_address=lambda: 0x3000, buffer_page_size=lambda: 2048)
        qa_j = NS(shape=(6, 34560), dtype=tt.float32, buffer_address=lambda: 0x4000, buffer_page_size=lambda: 34560 * 4)
        d_qa = weight_stream.descriptor(
            tt, dev, weight_stream.QKV[0], qa_x, qa_out, jobs, 1, qa_j, 8,
            bits=8, midtile=True, mid_page=2048,
            mailbox=0x8000, tp_dense=True, qa_l1=0x9000,
        )
        qa_sp = collect_spans(d_qa)
        self.assertEqual(len(qa_sp), 60)
        self.assertEqual(qa_sp[0][3], 0)  # root (3,0) has length=0
        self.assertEqual(sorted(s for _, _, s, ln, _ in qa_sp if ln > 0), list(range(56)))
        self.assertEqual(sum(ln for _, _, _, ln, _ in qa_sp), 56)

        oa_x = NS(shape=(12, 4096), dtype=tt.bfloat16, buffer_address=lambda: 0x2000, buffer_page_size=lambda: 8192)
        oa_out = NS(shape=(16, 1024), dtype=tt.bfloat16, buffer_address=lambda: 0x3000, buffer_page_size=lambda: 2048)
        d_oa = weight_stream.descriptor(
            tt, dev, weight_stream.OA_SLICE, oa_x, oa_out, jobs, 1, oa_out, 8,
            bits=4, midtile=True, mid_page=2048,
            mailbox=0x8000, tp_dense=True, tp_l1=0xa000,
        )
        oa_sp = collect_spans(d_oa)
        self.assertEqual(len(oa_sp), 64)
        self.assertEqual(sorted(s for _, _, s, ln, _ in oa_sp if ln > 0), list(range(64)))

        qb_out = NS(shape=(6, 34560), dtype=tt.float32, buffer_address=lambda: 0x4000, buffer_page_size=lambda: 34560 * 4)
        d_qb = weight_stream.descriptor(
            tt, dev, (8192, 1280, 1, weight_stream.SECOND), qa_out, qb_out, jobs, 1, qb_out, 8,
            bits=4, midtile=True, mid_page=2048, mailbox=0x8000, tp_l1=0xb000, tp_dense=True,
        )
        qb_sp = collect_spans(d_qb)
        self.assertEqual(len(qb_sp), 90)
        covered = [k for _, _, f, ln, _ in qb_sp for k in range(f, f + ln)]
        self.assertEqual(covered, list(range(256)))
        self.assertEqual(max(ln for _, _, _, ln, _ in qb_sp), 3)
        self.assertEqual(min(ln for _, _, _, ln, _ in qb_sp), 2)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'device only')
class OnCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        from rapidtt.v41 import weight_stream
        cls.tt = tt
        cls.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        cls.box = weight_stream.allocate_expert_mailbox(tt, cls.card)

    @classmethod
    def tearDownClass(cls):
        if cls.box is not None:
            cls.tt.deallocate(cls.box)
            cls.box = None
        cls.tt.close_mesh_device(cls.card)

    def test_hw_state_multitask(self):
        """Normalize of 32 rows, four or five tasks for each core, writes the same rows with the activation and without."""
        from rapidtt.v41 import hyper_streams
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import host_u32

        tt, card = self.tt, self.card
        rng = np.random.default_rng(3303)
        norm = rng.standard_normal(5120, dtype=np.float32) * np.float32(0.3) + np.float32(1.0)
        st = Storage(NS(tt=tt, cards=[card, card], weight=lambda name: norm), 0, 32)
        self.addCleanup(st.close)
        g_np = np.zeros((1, 32), dtype=np.float32)
        g_np[:, :8] = 0.25
        g_np[:, 8:24] = np.eye(4, dtype=np.float32).ravel()
        g32 = Graph(st, 0, 32, [])
        self.addCleanup(g32.close)
        h32 = g32.empty(32, 20480)
        g32_t = g32.const(np.tile(g_np[0], (32, 1)))
        x32 = g32.empty(32, 5120)
        act32 = g32.bf16(32, 5120)
        x32_ref = g32.empty(32, 5120)
        hyper_streams.collapse(g32, h32, g32_t, 'blk.0.attn_norm.weight', x32, activation=act32)
        hyper_streams.collapse(g32, h32, g32_t, 'blk.0.attn_norm.weight', x32_ref, activation=None)
        for fn, ts, ds in g32.ops:
            fn(ts, ds)
        g32.capture()
        for replay in range(2):
            arr = rng.standard_normal((32, 20480), dtype=np.float32) * np.float32(0.2 + 0.1 * replay)
            tt.copy_host_to_device_tensor(host_u32(tt, arr.view('I')), h32)
            tt.execute_trace(card, g32.trace, blocking=True)
            np.testing.assert_array_equal(x32.cpu().to_numpy(), x32_ref.cpu().to_numpy(),
                                          err_msg=f'Normalize B32 multi-task mismatch replay={replay}')

    def test_grids_of_oa_and_qb(self):
        """O_a on 8x8 cores, and Q_b on 9x10 and on the two rectangles beside another program, give the products that
        the host computes. O_a reads the L1 slab of the heads, Q_b writes to it."""
        from rapidtt.v41 import parallel, l1_slab
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import OA_SLICE, QB_SLICE, QKV, host_u32, midtile_shape, place

        tt, card = self.tt, self.card
        rng = np.random.default_rng(3404)
        (oa_pages, oa), (qb_pages, qb) = weights(rng, OA_SLICE), weights(rng, QB_SLICE)
        w_oa, w_qb = place(tt, card, oa_pages), place(tt, card, qb_pages)
        a, b = w_oa.buffer_address(), w_qb.buffer_address()
        dev = NS(tt=tt, cards=[card], expert_mailboxes=[self.box], pinned={},
                 dense_bits=MappingProxyType({(0, a): 4, (0, b): 4}))
        st = Storage(dev, 0, 1)
        self.addCleanup(st.close)
        g = Graph(st, 0, 6, [])
        self.addCleanup(g.close)
        slab, box = parallel._slab(g), self.box.buffer_address()
        l1 = slab.buffer_address()

        heads = g.buffer('w3_heads', 12, 4096, tt.bfloat16)
        part = g.buffer('w3_oa', *midtile_shape(OA_SLICE, 8, parallel.PITCH), tt.bfloat16)
        parallel._project(g, OA_SLICE, heads, parallel._jobs(g, (a, 0, 0)), part, a, box, parallel.PITCH, l1=l1)
        mid = g.buffer('w3_qa', *midtile_shape(QKV[0], 8, parallel.PITCH), tt.bfloat16)
        q_b = partial(parallel._project, g, QB_SLICE, mid, parallel._jobs(g, (0, b, 0)), g.temp('w3_qb', 6, 34560), b)
        q_b(box, parallel.PITCH, l1=l1)
        run_oa, run_qb = (op[1:] for op in g.ops)
        grids = {'9x10': run_qb, '7x10': q_b(l1_slab.slab(g)+l1_slab.QB, parallel.PITCH, l1=l1, rect=(7, 10)),
                 '11x8': q_b(l1_slab.slab(g)+l1_slab.TREE, parallel.PITCH, l1=l1, rect=(11, 8))}

        nan = np.full((110, 48, 1024), 0x7fc07fc0, 'I')             # the slab: 48 pages of 4 KiB on each core (v41_attention_slab.hpp)
        for replay in range(2):
            # Each group of eight heads has an input of its own, on 16 cores, and half of the columns.
            x, tiles = zip(*(activations(rng, 4096) for _ in range(2)))
            data = nan.copy()
            data[:32, 27] = (np.stack(tiles).view('I') >> 16).astype('H').reshape(32, 2048).view('I')
            tt.copy_host_to_device_tensor(host_u32(tt, data.reshape(-1, 1024)), slab)
            tt.generic_op(*run_oa)
            tt.synchronize_device(card)
            want = np.concatenate([rows @ half.T for rows, half in zip(x, np.split(oa, 2))], 1)
            want[6:] = 0                                            # the tiles have eight rows, the graph six
            np.testing.assert_allclose(tile_rows(_read_np(tt, part)), want, rtol=2**-8, atol=0,     # BF16: eight bits
                                       err_msg=f'O_a, replay {replay}')

            # The columns of a row go to 16 cores, 512 to each. The rest of the slab stays as it is.
            x, tiles = activations(rng, 1280)
            tt.copy_host_to_device_tensor(tt.Tensor(tiles.reshape(-1, 1024), tt.bfloat16), mid)
            want = nan.copy().view('f')
            want[:96, 28, :512] = (x[:6] @ qb.T).reshape(96, 512)
            for grid, op in grids.items():
                tt.copy_host_to_device_tensor(host_u32(tt, nan.reshape(-1, 1024)), slab)
                tt.generic_op(*op)
                tt.synchronize_device(card)
                np.testing.assert_array_equal(slab.cpu().to_numpy().reshape(nan.shape).view('f'), want,
                                              err_msg=f'Q_b on {grid}, replay {replay}')

    def test_shared_expert(self):
        """The shared expert in its own programs gives the bits of the general product (weight_stream.py), in every replay."""
        from rapidtt.v41 import expert_shared, expert_products
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import place

        tt, card = self.tt, self.card
        mid_buf = expert_products.allocate_mid(tt, card)
        self.addCleanup(tt.deallocate, mid_buf)
        rng = np.random.default_rng(3606)
        w_g = place(tt, card, _bfp_pages(rng, (2304 // 32) * (5120 // 256 | 1), 4))
        w_u = place(tt, card, _bfp_pages(rng, (2304 // 32) * (5120 // 256 | 1), 4))
        w_d = place(tt, card, _bfp_pages(rng, (5120 // 32) * (2304 // 256 | 1), 4))
        pinned = {
            'blk.0.ffn_gate_shexp.weight': (1, 2304, 5120, w_g.buffer_address()),
            'blk.0.ffn_up_shexp.weight': (1, 2304, 5120, w_u.buffer_address()),
            'blk.0.ffn_down_shexp.weight': (1, 5120, 2304, w_d.buffer_address()),
        }
        dbits = {
            (1, w_g.buffer_address()): 4,
            (1, w_u.buffer_address()): 4,
            (1, w_d.buffer_address()): 4,
        }
        dev = NS(
            tt=tt, cards=[card, card], expert_mailboxes=[self.box, self.box], pinned=pinned,
            expert_set=NS(mid=[mid_buf.buffer_address(), mid_buf.buffer_address()]),
            dense_bits=MappingProxyType(dbits),
        )
        st = Storage(dev, 0, 1)
        self.addCleanup(st.close)
        g_ep = Graph(st, 0, 6, []); g_ep.card = 1; g_ep.layer = 0
        self.addCleanup(g_ep.close)
        x_sh = g_ep.bf16(6, 5120)
        y_ep = g_ep.empty(6, 5120)
        expert_shared.append(g_ep, x_sh, y_ep)
        for fn, ts, ds in g_ep.ops:
            fn(ts, ds)
        g_ep.capture()

        g_ref = Graph(st, 0, 6, []); g_ref.card = 1; g_ref.layer = 0
        self.addCleanup(g_ref.close)
        y_ref = g_ref.empty(6, 5120)
        with patch('rapidtt.v41.expert_shared.choose', return_value='multicast'):
            expert_shared.append(g_ref, x_sh, y_ref)
        for fn, ts, ds in g_ref.ops:
            fn(ts, ds)
        g_ref.capture()

        for replay in range(2):
            arr = _bf16_f32(rng.standard_normal((6, 5120)) * (0.2 + 0.1 * replay))
            tt.copy_host_to_device_tensor(tt.Tensor(arr, tt.bfloat16), x_sh)
            tt.execute_trace(card, g_ep.trace, blocking=True)
            tt.execute_trace(card, g_ref.trace, blocking=True)
            np.testing.assert_array_equal(_read_np(tt, y_ep), _read_np(tt, y_ref),
                                          err_msg=f'expert_shared xcast mismatch replay={replay}')


if __name__ == '__main__':
    unittest.main()
