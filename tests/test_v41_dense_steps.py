"""The programs of a step that do several things in one launch: their descriptors, and on a card the bits of the general programs.

- hyper_streams: the residual with the collapse, with both NoCs for the results; and with the fold of the experts' results
- the router with the choice of the experts on its spare cores, for the target (6 of 384) and the choice for the draft model (3 of 128)
- the gates of the hyper-connections on the spare cores of their product
- the shared expert for steps of six to eight rows"""
from collections import defaultdict
import gc
import os
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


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
    def test_residual_and_collapse(self):
        from rapidtt.v41 import hyper_streams
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card], weight=lambda n: np.ones(5120, 'f'))
        st = Storage(dev, 0, 32)
        g = Graph(st, 0, 6, [])
        h, gates, y, dst, parts = (g.empty(6, 20480), g.empty(6, 32), g.empty(6, 5120),
                                   g.empty(6, 5120), g.empty(6, 1280))
        hyper_streams._program(g, 'ResidualCollapse', h, gates, y, dst, parts)
        _, _, d_rc = g.ops[-1]
        defs = dict(d_rc.kernels[0].defines)
        self.assertEqual(defs.get('RAPIDTT_DUAL_NOC'), '1')
        self.assertEqual(defs.get('RAPIDTT_DUAL_DRAIN'), '1')
        cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in d_rc.cbs]
        self.assertIn((0, 1), cb_groups)
        self.assertIn((16, 18), cb_groups)
        # So does the one before the vocabulary head.
        hyper_streams._program(g, 'ResidualHead', h, gates, dst, parts)
        _, _, d_rh = g.ops[-1]
        self.assertEqual(dict(d_rh.kernels[0].defines).get('RAPIDTT_DUAL_DRAIN'), '1')
        # Without an activation there is only one result.
        hyper_streams._program(g, 'Normalize', dst, g.empty(1, 5120), parts, activation=None)
        _, _, d_no = g.ops[-1]
        self.assertNotIn('RAPIDTT_DUAL_DRAIN', dict(d_no.kernels[0].defines))

    def test_fold_of_the_experts(self):
        from rapidtt.v41 import hyper_streams
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        st = Storage(NS(tt=tt, cards=[card, card], weight=lambda n: np.ones(5120, 'f')), 0, 6)
        g = Graph(st, 0, 6, [])
        g.weights['blk.0.attn_norm.weight'] = g.empty(1, 5120)
        hyper_streams.combine_collapse(
            g, g.empty(6, 20480), g.empty(6, 32), g.empty(6, 32), g.empty(6, 16),
            g.empty(1 + 70 * 6, 512), g.empty(36, 5120), g.empty(60, 512),
            'blk.0.attn_norm.weight', g.empty(6, 5120), g.bf16(6, 5120),
        )
        _, _, desc = g.ops[-2]
        defs = dict(desc.kernels[0].defines)
        self.assertEqual(defs.get('EP_FOLD'), '1')
        self.assertNotIn('RAPIDTT_DUAL_DRAIN', defs)

    def test_pages_of_the_gates_and_buffers_of_the_shared_expert(self):
        from rapidtt.v41 import expert_shared, fpu_products

        rng = np.random.default_rng(4001)
        hc_pages = fpu_products._pages(rng.standard_normal((24, 20480), dtype=np.float32) * np.float32(0.01))
        self.assertEqual(hc_pages.shape, (640, 384))
        self.assertEqual(hc_pages.dtype, np.uint32)

        tt = _mock_tt()
        dev = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        jobs = tt.empty((1, 80), tt.uint32)
        for gate in (True, False):
            src = tt.empty((6, 5120) if gate else (8, 2304), tt.bfloat16)
            dst = tt.empty((8, 2304) if gate else (6, 5120), tt.bfloat16 if gate else tt.float32)
            desc = expert_shared.shared_program(tt, dev, src, dst, jobs, 6, (0x1000, 0x2000, 0x3000),
                                            0x4000, 0x5000, gate)
            defs = dict(desc.kernels[0].defines)
            self.assertEqual(defs['POOL_GU'], str(int(gate)))
            self.assertEqual(defs['RAPIDTT_WORKERS'], '110')
            cb_map = {tuple(f.buffer_index for f in c.format_descriptors): c.total for c in desc.cbs}
            self.assertEqual(cb_map[(1, 4)], (28 if gate else 14) * 8 * 576)
            self.assertEqual(cb_map[(10,)], 320)
            self.assertEqual(cb_map[(17,)], 2048)
            self.assertEqual(cb_map[(2,)], 4096)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'device only')
class OnCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        from rapidtt.v41 import weight_stream, expert_products
        cls.tt = tt
        cls.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        cls.box = weight_stream.allocate_expert_mailbox(tt, cls.card)
        cls.mid_buf = expert_products.allocate_mid(tt, cls.card)

    @classmethod
    def tearDownClass(cls):
        if cls.mid_buf is not None:
            cls.tt.deallocate(cls.mid_buf)
            cls.mid_buf = None
        if cls.box is not None:
            cls.tt.deallocate(cls.box)
            cls.box = None
        cls.tt.close_mesh_device(cls.card)

    def test_streams_of_six_rows(self):
        """The programs for six rows (what the next one needs stays in L1, the fold of the experts, the norm on two halves of the cores) give the bits of the general ones."""
        from rapidtt.v41 import l1_gammas, expert_fold, expert_router, hyper_streams, parallel
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import QKV, host_u32, midtile_shape, place

        tt, card = self.tt, self.card
        rng = np.random.default_rng(4101)
        w_qa = place(tt, card, _bfp_pages(rng, (1792 // 32) * (5120 // 256 | 1), 8))
        weights = {
            'blk.0.attn_norm.weight': rng.standard_normal(5120, dtype=np.float32) * np.float32(0.3) + np.float32(1.0),
            'blk.0.ffn_norm.weight': rng.standard_normal(5120, dtype=np.float32) * np.float32(0.3) + np.float32(1.0),
            'blk.0.ffn_gate_inp.weight': rng.standard_normal((384, 5120), dtype=np.float32) * np.float32(0.02),
            'blk.0.exp_probs_b.bias': rng.standard_normal(384, dtype=np.float32) * np.float32(0.05),
        }

        def get_weight(name):
            if name in weights:
                return weights[name]
            if name.endswith(('attn_norm.weight', 'ffn_norm.weight', 'output_norm.weight')):
                return np.ones(5120, dtype=np.float32)
            if name.endswith('attn_q_a_norm.weight'):
                return np.ones(1280, dtype=np.float32)
            if name.endswith(('attn_kv_a_norm.weight', 'attn_compressor_norm.weight')):
                return np.ones(512, dtype=np.float32)
            if name.endswith('indexer.k_norm.weight'):
                return np.ones(128, dtype=np.float32)
            raise KeyError(name)

        store = NS(tensors={k: NS(shape=v.shape) for k, v in weights.items()})
        dev = NS(
            tt=tt, cards=[card, card], chunked=False, expert_set=NS(mid=[self.mid_buf.buffer_address()]*2),
            expert_mailboxes=[self.box, self.box], pinned={},
            dense_bits=MappingProxyType({(0, w_qa.buffer_address()): 8}),
            store=store, weight=get_weight,
        )
        gc.collect()
        st = Storage(dev, 0, 32)
        self.addCleanup(st.close)
        l1_gammas.install(st)

        h_np = rng.standard_normal((6, 20480), dtype=np.float32) * np.float32(0.25)
        h_np[1] = 0.0
        h_np[2] *= np.float32(2.0 ** -30)
        g_np = np.zeros((6, 32), dtype=np.float32)
        g_np[:, :4] = 0.25
        g_np[:, 4:8] = 0.25
        g_np[:, 8:24] = np.tile(np.eye(4, dtype=np.float32).ravel(), (6, 1))
        y_np = rng.standard_normal((6, 5120), dtype=np.float32) * np.float32(0.1)

        # 1) ResidualCollapse + Normalize through DRAM, and with the parts in L1 (TURBO_TILE_ROUTER)
        g_ref = Graph(st, 0, 6, [])
        self.addCleanup(g_ref.close)
        g_ref.layer = 0
        h_ref, gates_ref, y_ref = g_ref.const(h_np), g_ref.const(g_np), g_ref.const(y_np)
        x_ref, act_ref, req_ref = g_ref.empty(6, 5120), g_ref.bf16(6, 5120), g_ref.empty(30, 512)
        g_ref.micro_request = req_ref
        g_ref.emit_request = True
        with patch('rapidtt.v41.hyper_streams.choose', return_value='any'):
            hyper_streams.residual_collapse(g_ref, h_ref, gates_ref, y_ref, 'blk.0.ffn_norm.weight', x_ref, act_ref)
        g_ref.emit_request = False
        route_ref = g_ref.empty(6, 32)
        expert_router.route(g_ref, x_ref, route_ref, 'tail')
        for fn, ts, ds in g_ref.ops:
            fn(ts, ds)
        tt.synchronize_device(card)
        ref_h = h_ref.cpu().to_numpy().copy()
        ref_act = _read_np(tt, act_ref)
        ref_req = req_ref.cpu().to_numpy().copy()
        ref_route = route_ref.cpu().to_numpy().copy()

        g_tb = Graph(st, 0, 6, [])
        self.addCleanup(g_tb.close)
        g_tb.layer = 0
        h_tb, gates_tb, y_tb = g_tb.const(h_np), g_tb.const(g_np), g_tb.const(y_np)
        x_tb, act_tb, req_tb = g_tb.empty(6, 5120), g_tb.bf16(6, 5120), g_tb.empty(30, 512)
        g_tb.micro_request = req_tb
        g_tb.emit_request = True
        hyper_streams.residual_collapse(g_tb, h_tb, gates_tb, y_tb, 'blk.0.ffn_norm.weight', x_tb, act_tb)
        g_tb.emit_request = False
        route_tb = g_tb.empty(6, 32)
        self.assertTrue(g_tb.next_router)
        expert_router.route(g_tb, x_tb, route_tb, 'tail')
        for fn, ts, ds in g_tb.ops:
            fn(ts, ds)
        tt.synchronize_device(card)
        np.testing.assert_array_equal(h_tb.cpu().to_numpy(), ref_h, err_msg='ResidualCollapse Dual-Drain H mismatch')
        np.testing.assert_array_equal(_read_np(tt, act_tb), ref_act, err_msg='Norm TURBO_TILE_ROUTER act mismatch')
        np.testing.assert_array_equal(req_tb.cpu().to_numpy(), ref_req, err_msg='Norm TURBO_TILE_ROUTER req mismatch')
        np.testing.assert_array_equal(route_tb.cpu().to_numpy(), ref_route, err_msg='Norm TURBO_TILE_ROUTER L1 mismatch')

        # 2) The norm before the attention leaves its result in L1 for Q_a: the same product as from DRAM. With six rows its parts are there, too.
        for rows in (6, 8, 7, 5):
            more = np.arange(rows) % 6
            g_qa = Graph(st, 0, rows, [])
            self.addCleanup(g_qa.close)
            g_qa.layer = 0
            h_a, g_a, y_a = (g_qa.const(a[more]*np.float32(1+.25*(np.arange(rows)//6))[:, None]) for a in (h_np, g_np, y_np))
            x_a, act_a = g_qa.empty(rows, 5120), g_qa.bf16(rows, 5120)
            parts_a = g_qa.temp('gather_parts_a', rows * hyper_streams._split(g_qa), hyper_streams._BANDS * 16 // hyper_streams._split(g_qa))
            hyper_streams._program(g_qa, 'ResidualCollapse', h_a, g_a, y_a, x_a, parts_a, local=rows == 6)
            hyper_streams._program(g_qa, 'Normalize', x_a, hyper_streams.gamma(g_qa, 'blk.0.attn_norm.weight'), parts_a,
                              activation=act_a, local=rows == 6, attention=True)
            qa_l1_addr = g_qa.next_a
            self.assertNotEqual(qa_l1_addr, 0)
            qa_joined = g_qa.temp('gather_qa_j', rows, 34560)
            qa_dram_out = g_qa.buffer('gather_qa_d', *midtile_shape(QKV[0], 8, parallel.PITCH), tt.bfloat16)
            qa_l1_out = g_qa.buffer('gather_qa_l', *midtile_shape(QKV[0], 8, parallel.PITCH), tt.bfloat16)
            parallel._project(g_qa, QKV[0], act_a, parallel._jobs(g_qa, (w_qa.buffer_address(), 0, 0)), qa_dram_out,
                        w_qa.buffer_address(), self.box.buffer_address(), parallel.PITCH, qa_joined)
            parallel._project(g_qa, QKV[0], act_a, parallel._jobs(g_qa, (w_qa.buffer_address(), 0, 0)), qa_l1_out,
                        w_qa.buffer_address(), self.box.buffer_address(), parallel.PITCH, qa_joined, qa=qa_l1_addr)
            for fn, ts, ds in g_qa.ops:
                fn(ts, ds)
            tt.synchronize_device(card)
            # tiles of eight rows: what is behind the rows of the step nobody reads
            got, want = (_read_np(tt, t).reshape(-1, 8, 16)[:, :rows] for t in (qa_l1_out, qa_dram_out))
            self.assertTrue(np.abs(want).max(-1).max(0).all())
            np.testing.assert_array_equal(got, want, err_msg=f'Norm TURBO_TILE_A 8/12 BRISC activation mismatch, {rows} rows')

        # 3) The fold of the experts with the residual and the collapse, against these programs one after the other. With eight rows some cores have two tasks.
        for b in 6, 8, 7:
            g_ep = Graph(st, 0, b, [])
            self.addCleanup(g_ep.close)
            g_ep.layer = 0
            r_np = np.zeros((b, 32), np.uint32)
            m0_np = np.full((b, 16), 0xFFFFFFFF, np.uint32)
            m1_np = np.full((b, 16), 0xFFFFFFFF, np.uint32)
            y0_np, y1_np, sh_np, rm_np = (rng.standard_normal((n*b, 5120), dtype=np.float32) * np.float32(0.05) for n in (6, 6, 1, 1))
            pkt_np = np.zeros((1 + 70 * b, 512), np.uint32)
            for row in range(b):
                for s in range(6):
                    on_r0 = (s + row) % 2 == 0
                    r_np[row, s] = 2 * s + (0 if on_r0 else 1)
                    if on_r0:
                        pg = row * 6 + s
                        if (s // 2) % 2 == 0:
                            m0_np[row, s] = pg
                        else:
                            m1_np[row, s] = pg
                            off = 1 + (row * 7 + s) * 10
                            pkt_np[off:off + 10] = y1_np[pg].view(np.uint32).reshape(10, 512)
                pkt_np[0, row * 16:(row + 1) * 16] = m1_np[row]
                off_s = 1 + (row * 7 + 6) * 10
                pkt_np[off_s:off_s + 10] = sh_np[row].view(np.uint32).reshape(10, 512)

            c_route, c_map0, c_y0 = g_ep.const(r_np), g_ep.const(m0_np), g_ep.const(y0_np)
            c_pkt = g_ep.const(pkt_np)
            c_rem_paged = g_ep.const(rm_np.view(np.uint32).reshape(10 * b, 512))
            more = np.arange(b) % 6
            h_f, h_r = g_ep.const(h_np[more]), g_ep.const(h_np[more])
            gates_ep = g_ep.const(g_np[more])
            y_comb = g_ep.empty(b, 5120)
            expert_fold.combine_local(g_ep, c_route, c_map0, c_y0, c_pkt, y_comb, remote=c_rem_paged)
            x_r, act_r = g_ep.empty(b, 5120), g_ep.bf16(b, 5120)
            x_f, act_f = g_ep.empty(b, 5120), g_ep.bf16(b, 5120)
            hyper_streams.residual_collapse(g_ep, h_r, gates_ep, y_comb, 'blk.0.attn_norm.weight', x_r, act_r)
            hyper_streams.combine_collapse(g_ep, h_f, gates_ep, c_route, c_map0, c_pkt, c_y0, c_rem_paged,
                                      'blk.0.attn_norm.weight', x_f, act_f)
            self.assertEqual('RAPIDTT_STATE_AHEAD' in dict(g_ep.ops[-2][2].kernels[0].defines), b > 6)
            for fn, ts, ds in g_ep.ops:
                fn(ts, ds)
            tt.synchronize_device(card)
            np.testing.assert_array_equal(h_f.cpu().to_numpy(), h_r.cpu().to_numpy(), err_msg=f'EP_FOLD H mismatch, {b} rows')
            np.testing.assert_array_equal(_read_np(tt, act_f), _read_np(tt, act_r), err_msg=f'EP_FOLD act mismatch, {b} rows')

    def test_router(self):
        """The router with the choice on its spare cores equals the two programs one after the other, target (384->6); the draft's choice (128->3) equals the CPU."""
        from rapidtt.v41 import expert_router
        from rapidtt.v41.reference_experts import route as cpu_route
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import host_u32

        tt, card = self.tt, self.card
        rng = np.random.default_rng(4303)
        weights = {
            'blk.0.ffn_gate_inp.weight': rng.standard_normal((384, 5120), dtype=np.float32) * np.float32(0.02),
            'blk.0.exp_probs_b.bias': rng.standard_normal(384, dtype=np.float32) * np.float32(0.1),
        }
        store = NS(tensors={k: NS(shape=v.shape) for k, v in weights.items()})
        dev = NS(tt=tt, cards=[card], store=store, weight=weights.__getitem__)
        st = Storage(dev, 0, 8)
        self.addCleanup(st.close)

        # 1) Batches 1, 6, 8 with nonfinite rows
        for batch in (1, 6, 8):
            g_ref = Graph(st, 0, batch, [])
            g_fast = Graph(st, 0, batch, [])
            self.addCleanup(g_ref.close)
            self.addCleanup(g_fast.close)
            g_ref.layer = g_fast.layer = 0
            x_t = g_fast.empty(batch, 5120)
            dst_ref = g_ref.empty(batch, 32)
            dst_fast = g_fast.empty(batch, 32)
            expert_router.route(g_ref, x_t, dst_ref, 'slices')
            expert_router.route(g_fast, x_t, dst_fast, 'tail')
            for g_cur in (g_ref, g_fast):
                for fn, ts, ds in g_cur.ops:
                    fn(ts, ds)
                g_cur.capture()
            for replay in range(2):
                x = rng.standard_normal((batch, 5120), dtype=np.float32) * np.float32(0.3)
                if batch > 1:
                    x[1] = 0.0
                if batch >= 6:
                    x[2] *= np.float32(50.0)
                    x[3, 511] = np.float32(np.inf if replay == 0 else np.nan)
                    x[4] = np.float32(-0.0)
                tt.copy_host_to_device_tensor(host_u32(tt, x.view('I')), x_t)
                tt.execute_trace(card, g_ref.trace, blocking=True)
                tt.execute_trace(card, g_fast.trace, blocking=True)
                np.testing.assert_array_equal(dst_fast.cpu().to_numpy(), dst_ref.cpu().to_numpy(),
                                              err_msg=f'router mismatch batch={batch} replay={replay}')

        # 2) Draft router (128->3, RAPIDTT_ROUTE_DRAFT=1) ties, subnormals (<-88), extreme logits, poison
        g_dr = Graph(st, 0, 6, [])
        self.addCleanup(g_dr.close)
        logits_d = g_dr.empty(6, 128)
        bias_d = g_dr.empty(1, 128)
        dst_d = g_dr.empty(6, 32)
        expert_router.select(g_dr, logits_d, bias_d, dst_d, draft=True)
        for fn, ts, ds in g_dr.ops:
            fn(ts, ds)
        g_dr.capture()
        lg_np = rng.standard_normal((6, 128), dtype=np.float32) * np.float32(5.0)
        lg_np[1, :] = 0.0
        lg_np[1, [7, 19, 63, 127]] = 3.0  # exact ties
        lg_np[2, :] = np.float32(-90.0)   # subnormal underflow
        lg_np[3, [0, 31, 64, 127]] = np.array([-1000.0, -50.0, 50.0, 1000.0], np.float32)
        lg_np[4, 77] = np.float32(np.nan)
        lg_np[5, 12] = np.float32(-np.inf)
        b_np = rng.standard_normal((1, 128), dtype=np.float32) * np.float32(0.2)
        tt.copy_host_to_device_tensor(host_u32(tt, lg_np.view('I')), logits_d)
        tt.copy_host_to_device_tensor(host_u32(tt, b_np.view('I')), bias_d)
        tt.execute_trace(card, g_dr.trace, blocking=True)
        got_d = dst_d.cpu().to_numpy()
        valid = np.isfinite(lg_np).all(axis=1)
        # For RAPIDTT_ROUTE_DRAFT (top=3): ids=[0..2] (sorted asc), weights=[3..5], bad=[6], zeros=[7..31].
        np.testing.assert_array_equal(got_d[:, 6], ~valid)
        np.testing.assert_array_equal(got_d[~valid, :6], 0)
        np.testing.assert_array_equal(got_d[:, 7:], 0)
        for r in np.where(valid)[0]:
            z = lg_np[r].astype(np.float64)
            sp = np.where(z > 0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z))).astype(np.float32)
            sc = np.sqrt(sp, dtype=np.float32)
            rk = (sc + b_np[0]).astype(np.float32)
            order = np.sort(np.lexsort((np.arange(128), -rk))[:3])
            np.testing.assert_array_equal(got_d[r, :3], order.astype(np.uint32))
            w_ref = (np.float32(1.5) * sc[order]) / (np.sum(sc[order], dtype=np.float32) + np.float32(1e-20))
            np.testing.assert_allclose(got_d[r, 3:6].view('f'), w_ref, rtol=4e-6, atol=1e-7)

    def test_gates(self):
        """The gates on the spare cores of their product equal the two programs one after the other, bit for bit."""
        from rapidtt.v41 import hyper_gates
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import host_u32

        tt, card = self.tt, self.card
        rng = np.random.default_rng(4404)
        weights = {
            'blk.0.hc_attn_fn.weight': rng.standard_normal((24, 20480), dtype=np.float32) * np.float32(0.01),
            'blk.0.hc_attn_scale.weight': np.array([1.25, 0.5, 0.25], np.float32),
            'blk.0.hc_attn_base.weight': rng.standard_normal(24, dtype=np.float32) * np.float32(0.15),
        }
        store = NS(tensors={k: NS(shape=v.shape) for k, v in weights.items()})
        dev = NS(tt=tt, cards=[card], store=store, weight=weights.__getitem__)
        st = Storage(dev, 0, 8)
        self.addCleanup(st.close)

        for batch in (1, 6, 8):
            g_ref = Graph(st, 0, batch, [])
            g_fast = Graph(st, 0, batch, [])
            self.addCleanup(g_ref.close)
            self.addCleanup(g_fast.close)
            h_t = g_fast.empty(batch, 20480)
            out_ref = g_ref.empty(batch, 32)
            out_fast = g_fast.empty(batch, 32)
            g_ref.target = g_fast.target = True
            with patch('rapidtt.v41.hyper_gates.choose', return_value='slices'):
                hyper_gates.mixes(g_ref, h_t, 'blk.0.hc_attn_', out_ref)
            hyper_gates.mixes(g_fast, h_t, 'blk.0.hc_attn_', out_fast)
            for g_cur in (g_ref, g_fast):
                for fn, ts, ds in g_cur.ops:
                    fn(ts, ds)
                g_cur.capture()
            for replay in range(2):
                x = rng.standard_normal((batch, 20480), dtype=np.float32) * np.float32(0.25)
                if batch > 1:
                    x[1] = 0.0
                if batch >= 6:
                    x[2] *= np.float32(2.0 ** -30)
                    x[3, 1234] = np.float32(np.inf if replay == 0 else np.nan)
                    x[4, :] = np.float32(-0.0)
                    x[5] *= np.float32(20.0)
                tt.copy_host_to_device_tensor(host_u32(tt, x.view('I')), h_t)
                tt.execute_trace(card, g_ref.trace, blocking=True)
                tt.execute_trace(card, g_fast.trace, blocking=True)
                np.testing.assert_array_equal(out_fast.cpu().to_numpy(), out_ref.cpu().to_numpy(),
                                              err_msg=f'hc_attn mismatch batch={batch} replay={replay}')

    def test_shared_expert(self):
        """The shared expert in its own programs gives the bits of the general product (weight_stream.py) for six to eight rows."""
        from rapidtt.v41 import expert_shared
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import place

        tt, card = self.tt, self.card
        mid_buf = self.mid_buf
        rng = np.random.default_rng(4606)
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
        st = Storage(dev, 0, 8)
        self.addCleanup(st.close)
        for batch in (6, 7, 8):
            g_ep = Graph(st, 0, batch, [])
            g_ep.card = 1
            g_ep.layer = 0
            self.addCleanup(g_ep.close)
            x_sh = g_ep.bf16(batch, 5120)
            y_ep = g_ep.empty(batch, 5120)
            expert_shared.append(g_ep, x_sh, y_ep)
            for fn, ts, ds in g_ep.ops:
                fn(ts, ds)
            g_ep.capture()

            g_ref = Graph(st, 0, batch, [])
            g_ref.card = 1
            g_ref.layer = 0
            self.addCleanup(g_ref.close)
            y_ref = g_ref.empty(batch, 5120)
            with patch('rapidtt.v41.expert_shared.choose', return_value='multicast'):
                expert_shared.append(g_ref, x_sh, y_ref)
            for fn, ts, ds in g_ref.ops:
                fn(ts, ds)
            g_ref.capture()

            for replay in range(2):
                x_np = _bf16_f32(rng.standard_normal((batch, 5120)) * (0.2 + 0.05 * replay))
                tt.copy_host_to_device_tensor(tt.Tensor(x_np, tt.bfloat16), x_sh)
                tt.execute_trace(card, g_ep.trace, blocking=True)
                tt.execute_trace(card, g_ref.trace, blocking=True)
                np.testing.assert_array_equal(y_ep.cpu().to_numpy(), y_ref.cpu().to_numpy(),
                                              err_msg=f'expert_shared mismatch batch={batch} replay={replay}')


if __name__ == '__main__':
    unittest.main()
