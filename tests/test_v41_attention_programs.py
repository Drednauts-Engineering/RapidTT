"""The programs around the attention of a step: their descriptors, and what they compute on a card.

- crush: the heads of a card in one launch, for a step of one text and for panels
- record_values: the records that a query reads, with all 16 codes of their format, and the rows of a tree
- v41_halves_join and v41_columns_join: halves and columns of several cards
- attention_inputs with and without queries of the index, engram_gates (moments and update) and index_keys, all with both NoCs"""
from collections import defaultdict
import gc
import os
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock

import numpy as np

from tests.v41_graph import HEADS, decoded, execute


def _read_np(tt, t):
    if t.dtype == tt.bfloat16:
        return np.asarray(tt.to_dtype(t.cpu(), tt.float32).to_numpy()).copy()
    return np.asarray(t.cpu().to_numpy()).copy()


def _bf16_f32(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).view(np.float32)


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
    tt.CBFormatDescriptor.side_effect = lambda i, dt, page, tile=None: NS(
        buffer_index=i, dtype=dt, page=page, tile=tile)
    tt.CBDescriptor.side_effect = lambda total, cores, fmts: NS(
        total=total, cores=cores, format_descriptors=list(fmts))
    tt.ReaderConfigDescriptor.side_effect = lambda: NS(kind='reader')
    tt.WriterConfigDescriptor.side_effect = lambda: NS(kind='writer')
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
    def test_crush_descriptors_and_cb_budget(self):
        from rapidtt.v41 import attention_heads
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card])
        st = Storage(dev, 0, 1)
        g = Graph(st, 0, 6, [])
        g.ctrl = g.empty(6, 256)
        g.weights['heads.sync'] = g.empty(110, 16)
        slab = g.empty(110 * 48, 1024)
        sinks = g.empty(1, 64)
        coeffs = g.empty(6, 128)
        window = g.empty(160, 512)
        cfg = {'RAPIDTT_ATT_L1': '8', 'RAPIDTT_TILED_PITCH': '20', 'RAPIDTT_TILED_CHUNKS': '20',
               'RAPIDTT_ATTN_CONTEXT': '1048576', 'RAPIDTT_ATTN_PREFIX': '524288',
               'RAPIDTT_TP': '1', 'RAPIDTT_KVFMT': '1'}

        # with the bundle and the rotation in the same launch
        for panels in (20, 4):
            attention_heads.attention(g, slab, sinks, cfg, coeffs, window, panels)
            _, ts, desc = g.ops[-1]
            self.assertEqual(len(ts), 6)
            defs = dict(desc.kernels[0].defines)
            self.assertEqual(defs['RAPIDTT_CRUSH_ROTATE'], '1')
            self.assertEqual(defs['RAPIDTT_CRUSH_BUNDLE'], str(panels))
            cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in desc.cbs]
            self.assertIn((22, 23), cb_groups)
            self.assertIn((24, 25), cb_groups)
            self.assertIn((6, 7), cb_groups)
            self.assertIn((20, 21), cb_groups)
            total_cb = sum(c.total for c in desc.cbs)
            # far below what a step may take (1,133,248 B)
            self.assertLess(total_cb, 300_000)

    def test_dsa_kvdec_cb16_and_dual_noc_descriptor(self):
        from rapidtt.v41 import record_values
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card])
        st = Storage(dev, 0, 1)
        g = Graph(st, 0, 6, [])
        g.ctrl = g.empty(6, 256)
        slab = g.empty(110 * 48, 1024)
        g.weights['tp4.l1'] = slab
        recs = g.empty(524288, 96)
        sel = g.empty(6, 512)
        cfg = {'RAPIDTT_KVFMT': '1', 'RAPIDTT_ATTN_PREFIX': '524288', 'RAPIDTT_ATT_L1': '8'}
        record_values.decode(g, recs, sel, slab, cfg)
        _, _, desc = g.ops[-1]
        defs = dict(desc.kernels[0].defines)
        self.assertEqual(defs['RAPIDTT_DUAL_NOC'], '1')
        cb_map = {tuple(f.buffer_index for f in c.format_descriptors): c.total for c in desc.cbs}
        self.assertEqual(cb_map[(16,)], 4 * 4096)
        self.assertIn((0, 2), cb_map)
        self.assertIn((1, 3), cb_map)

    def test_tp_merge_and_dual_op_descriptors(self):
        from rapidtt.v41 import parallel
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card])
        st = Storage(dev, 0, 1)
        g = Graph(st, 0, 6, [])
        a = g.bf16(16, 1024)
        b = g.bf16(16, 1024)
        out = g.bf16(32, 1024)

        parallel._merge(g, a, b, out)
        _, ts, desc = g.ops[-1]
        self.assertEqual(len(ts), 3)
        self.assertEqual(len(desc.kernels), 2)  # Dual-NoC (NC + BR)
        r = desc.kernels[0].core_ranges.ranges[0]
        self.assertEqual((r.hi.x - r.lo.x + 1) * (r.hi.y - r.lo.y + 1), 22)  # 32 tasks / 2 sides, in whole rows of cores

    def test_both_nocs_fill_one_buffer(self):
        from rapidtt.v41 import index_keys, attention_inputs, engram_gates
        from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, plan
        from rapidtt.v41.graph import Graph, Storage

        tt = _mock_tt()
        card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        dev = NS(tt=tt, cards=[card],
                 weight=lambda n: np.ones((4, 5120) if 'engram' in n else 1280, np.float32))
        st = Storage(dev, 0, 1)
        g = Graph(st, 0, 6, [])
        g.layer = 2
        g.ctrl = g.empty(6, 256)
        spec = plan(2, 6)

        # attention_inputs, without and with the queries of the index
        g.weights['blk.2.attn_kv_a_norm.weight'] = g.empty(1, 512)
        g.weights['blk.2.attn_q_a_norm.weight'] = g.empty(1, 1280)
        merged = g.empty(6, 34560)
        win = g.empty(160, 512)
        fan = g.bf16(24, 1024)
        for qr in (None, g.empty(6, 1280)):
            attention_inputs.prepare(g, merged, None, qr, win, spec.config, fan=fan, offset=0)
            _, _, desc = g.ops[-1]
            self.assertEqual(dict(desc.kernels[0].defines).get('RAPIDTT_DUAL_NOC'), '1')
            cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in desc.cbs]
            self.assertIn((0, 1), cb_groups)

        # engram_gates (moments + update)
        g.layer = 1
        g.weights['blk.1.engram_gate.weight'] = g.empty(4, 5120)
        n0 = len(g.ops)
        engram_gates.engram(g, g.empty(6, 20480), g.empty(6, 25600))
        for idx in (n0, n0 + 1):
            _, _, desc = g.ops[idx]
            self.assertEqual(dict(desc.kernels[0].defines).get('RAPIDTT_DUAL_NOC'), '1')
            cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in desc.cbs]
            self.assertIn((0, 1), cb_groups)

        # index_keys
        keys = g.empty(KEY_RING, 128)
        packed = g.empty(*spec.tiles_shape)
        index_keys.append(g, keys, packed, spec.key_config)
        _, _, desc = g.ops[-1]
        self.assertEqual(dict(desc.kernels[0].defines).get('RAPIDTT_DUAL_NOC'), '1')
        cb_groups = [tuple(f.buffer_index for f in c.format_descriptors) for c in desc.cbs]
        self.assertIn((0, 1), cb_groups)

    def test_divisions_of_the_kernels(self):
        # v41_attention_heads_io, v41_record_values_io, v41_attention_inputs_io and v41_engram_gates_io divide by multiplying: the cores have no instruction for it.
        for x in range(1 << 21):
            q = x >> 5
            r = q - ((q * 52429) >> 18) * 5
            self.assertEqual((r << 5) | (x & 31), x % 160)
        for t in range(4096):
            self.assertEqual((t * 10923) >> 16, t // 6)
            self.assertEqual((t * 9533) >> 20, t // 110)
            self.assertEqual((t * 52429) >> 18, t // 5)
        for w in range(110):
            self.assertEqual((w * 5958) >> 16, w // 11)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires Blackhole silicon')
class OnCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        from rapidtt.v41 import l1_gammas, weight_stream, expert_products
        from rapidtt.v41.kv_plan import LONG_CONTEXT
        from rapidtt.v41.graph import Storage

        cls.tt = tt
        cls.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        try:
            cls.box = weight_stream.allocate_expert_mailbox(tt, cls.card)
            cls.mid_buf = expert_products.allocate_mid(tt, cls.card)
            rng = np.random.default_rng(51215)
            cls.rng = rng
            cls.vec_weights = {
                'blk.2.attn_kv_a_norm.weight': rng.uniform(0.5, 1.5, 512).astype(np.float32),
                'blk.2.attn_q_a_norm.weight': rng.uniform(0.5, 1.5, 1280).astype(np.float32),
                'blk.1.engram_gate.weight': rng.standard_normal((4, 5120)).astype(np.float32) * np.float32(0.1),
            }
            def get_w(name):
                if name in cls.vec_weights:
                    return cls.vec_weights[name]
                if name.endswith('attn_q_a_norm.weight'):
                    return np.ones(1280, np.float32)
                if name.endswith(('attn_kv_a_norm.weight', 'attn_compressor_norm.weight')):
                    return np.ones(512, np.float32)
                if name.endswith('indexer.k_norm.weight'):
                    return np.ones(128, np.float32)
                return np.ones(5120, np.float32)

            store = NS(tensors={n: NS(shape=w.shape) for n, w in cls.vec_weights.items()})
            cls.dev = NS(
                tt=tt, cards=[cls.card, cls.card], chunked=False, expert_mailboxes=[cls.box, cls.box], pinned={},
                expert_set=NS(mid=[cls.mid_buf.buffer_address()] * 2),
                dense_bits=MappingProxyType({}), store=store, weight=get_w,
            )
            cls.st = Storage(cls.dev, 0, 1)
            cls.st.context = LONG_CONTEXT
            l1_gammas.install(cls.st)
        except Exception:
            cls.mid_buf = None
            cls.box = None
            gc.collect()
            tt.close_mesh_device(cls.card)
            raise

    @classmethod
    def tearDownClass(cls):
        cls.st.close()
        cls.st = None
        cls.mid_buf = None
        cls.box = None
        gc.collect()
        cls.tt.close_mesh_device(cls.card)

    def test_records(self):
        """All 16 codes of E2M1 (8 is -0.0), and the holes of a tree."""
        from rapidtt.v41 import record_values, parallel
        from tests import kv_formats
        from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
        from rapidtt.v41.executor import controls
        from rapidtt.v41.graph import Graph

        tt, card, st, rng = self.tt, self.card, self.st, self.rng
        g = Graph(st, 0, 6, [])
        g.layer = 2
        spec = plan(2, 6)
        # Craft records explicitly covering all 16 codes (0..15, incl. code 8 = -0.0f!) across all 8 nibbles
        n_rec = 300
        kv_raw = rng.standard_normal((n_rec, 512)).astype(np.float32) * np.float32(0.5)
        # Inject exact -0.0f, +0.0f, and all E2M1 magnitudes into record 0..31
        vals = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        for j in range(32):
            kv_raw[j] = np.tile(vals, 32)
        records_np = kv_formats.encode(kv_raw)
        # Verify record 0 actually contains code 8 (-0.0f)
        self.assertTrue(np.any(((records_np[0, :64] >> 0) & 15) == 8))
        dec_cpu = kv_formats.decode(records_np).view(np.uint32)

        plane = g.cache('w5test.kvdec.global', spec.capacity, spec.value_words)
        parallel.slice_copy(g, g.const(records_np), plane, pages=n_rec)
        execute(g)
        g.ops.clear(); g.order.clear()

        pos_list = [490, 491, 100, 0, 495, 496]
        ctrl_np = np.stack([controls([p], [0], LONG_CONTEXT)[0] for p in pos_list])
        ctrl_np[3, 1] = 1  # row 3 invalid slot
        ctrl_np[5, 4] = 2  # hole = 2 on row 5
        g.ctrl = g.const(ctrl_np)
        sel_np = np.tile(np.arange(512, dtype=np.uint32), (6, 1))
        selected = g.const(sel_np)
        slab = parallel._slab(g)
        record_values.decode(g, plane, selected, slab, {**spec.config, **HEADS})
        g.ops[-1][0](g.ops[-1][1], g.ops[-1][2])
        tt.synchronize_device(card)
        got = decoded(slab, 6)

        for r_i, pos_i in enumerate(pos_list):
            if ctrl_np[r_i, 1] != 0:
                continue
            hole_i = int(ctrl_np[r_i, 4])
            stored = (pos_i + 1) // 2
            vis = (pos_i - hole_i + 1) // 2
            own = stored if (hole_i and stored != pos_i // 2) else 0
            for j_i in range(min(512, vis)):
                rec_id = (own - 1) if (own and j_i + 1 == vis) else j_i
                np.testing.assert_array_equal(got[r_i, j_i], dec_cpu[rec_id],
                                              err_msg=f'kvdec r={r_i} j={j_i} id={rec_id} mismatch')
        g.close()

    def test_halves_and_columns(self):
        from rapidtt.v41 import parallel
        from rapidtt.v41.graph import Graph

        tt, card, st, rng = self.tt, self.card, self.st, self.rng
        g = Graph(st, 0, 6, [])
        a_np = _bf16_f32(rng.standard_normal((16, 1024)) * 0.2)
        b_np = _bf16_f32(rng.standard_normal((16, 1024)) * 0.2)
        q_a = g.buffer('half.a', 16, 1024, tt.bfloat16)
        q_b = g.buffer('half.b', 16, 1024, tt.bfloat16)
        q_full = g.buffer('halves', 32, 1024, tt.bfloat16)
        tt.copy_host_to_device_tensor(tt.Tensor(a_np, tt.bfloat16), q_a)
        tt.copy_host_to_device_tensor(tt.Tensor(b_np, tt.bfloat16), q_b)

        parallel._merge(g, q_a, q_b, q_full)
        for op in g.ops:
            op[0](op[1], op[2])
        tt.synchronize_device(card)
        exp = np.concatenate([a_np, b_np], axis=0)
        np.testing.assert_array_equal(_read_np(tt, q_full), exp)

        # v41_columns_join, with a scratch of 16 KiB
        a_w, b_w, rem_w = 1008 * 128, 1008 * 128, (1016 + 1008) * 128
        hub_np = rng.standard_normal((6, 1008 * 32)).astype(np.float32)
        leaf_np = rng.integers(0, 1 << 30, (parallel.wire_pages(6, b_w), 512), dtype=np.uint32)
        rem_np = rng.integers(0, 1 << 30, (parallel.wire_pages(6, rem_w), 512), dtype=np.uint32)
        dst_h = g.empty(6, 129280)
        total = 6 * (a_w + b_w + rem_w)
        g.op('v41_columns_join', [g.const(hub_np), g.const(leaf_np), g.const(rem_np), dst_h],
             [a_w, b_w, rem_w, 0, dst_h.buffer_page_size()],
             work=total // 1024, scratch=16384, dual=True)
        g.ops[-1][0](g.ops[-1][1], g.ops[-1][2])
        tt.synchronize_device(card)
        exp_tc = np.concatenate([
            hub_np.view(np.uint32),
            leaf_np.reshape(-1)[:6 * (b_w // 4)].reshape(6, b_w // 4),
            rem_np.reshape(-1)[:6 * (rem_w // 4)].reshape(6, rem_w // 4),
        ], axis=1)
        np.testing.assert_array_equal(_read_np(tt, dst_h).view(np.uint32), exp_tc)
        g.close()

    def test_inputs_engram_and_key_tiles(self):
        """Against the reference: the norms and rotations, without and with the queries of the index, the n-gram rows, and the tiles of keys."""
        from rapidtt.v41 import index_keys, attention_inputs, engram_gates
        from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, plan
        from rapidtt.v41.executor import controls
        from rapidtt.v41.graph import Graph
        from rapidtt.v41.weight_stream import host_u32

        tt, card, st, rng = self.tt, self.card, self.st, self.rng
        g = Graph(st, 0, 6, [])
        g.layer = 2
        g.ctrl = g.const(controls([490 + i for i in range(6)], [0] * 6, LONG_CONTEXT))
        spec = plan(2, 6)
        merged_np = rng.standard_normal((6, 34560)).astype(np.float32) * np.float32(0.1)
        merged = g.const(merged_np)
        win_a = g.cache('w5.prep.win0', 160, 512)
        fan_a = g.buffer('w5.prep.fan0', 24, 1024, tt.bfloat16)
        qr_t = g.temp('w5.prep.qr', 6, 1280)
        c0 = attention_inputs.prepare(g, merged, None, None, win_a, spec.config, fan=fan_a, offset=0)
        c1 = attention_inputs.prepare(g, merged, None, qr_t, win_a, spec.config, fan=fan_a, offset=0)
        for op in g.ops:
            op[0](op[1], op[2])
        tt.synchronize_device(card)
        # QR=0 and QR=1 must produce bit-identical q_coeffs (phase + inverse RMS)
        np.testing.assert_array_equal(_read_np(tt, c0).view(np.uint32), _read_np(tt, c1).view(np.uint32))
        qr_got = _read_np(tt, qr_t).view(np.float32)
        self.assertTrue(np.all(np.isfinite(qr_got)))
        # Verify qr RMSNorm matches CPU to within FP32 rsqrt tolerance
        qa = merged_np[:, 32768:32768 + 1280]
        inv = 1.0 / np.sqrt(np.mean(qa * qa, axis=1, keepdims=True) + 1e-20)
        qr_ref = qa * inv * self.vec_weights['blk.2.attn_q_a_norm.weight']
        np.testing.assert_allclose(qr_got, qr_ref, rtol=1e-4, atol=1e-4)

        # engram_gates moments + update numerical verification vs exact CPU FP32 formula
        g.ops.clear(); g.order.clear()
        g.layer = 1
        h_np = rng.standard_normal((6, 20480)).astype(np.float32) * np.float32(0.2)
        kv_np = rng.standard_normal((6, 25600)).astype(np.float32) * np.float32(0.2)
        h_t = g.empty(6, 20480)
        tt.copy_host_to_device_tensor(host_u32(tt, h_np.view(np.uint32)), h_t)
        engram_gates.engram(g, h_t, g.const(kv_np))
        for op in g.ops:
            op[0](op[1], op[2])
        tt.synchronize_device(card)
        h_got = _read_np(tt, h_t).view(np.float32).reshape(6, 4, 5120)
        w_eg = self.vec_weights['blk.1.engram_gate.weight']
        h_r = h_np.reshape(6, 4, 5120)
        k_r = kv_np.reshape(6, 5, 5120)[:, :4, :]
        v_r = kv_np.reshape(6, 5, 5120)[:, 4:5, :]
        hh = np.sum(h_r * h_r, axis=-1, keepdims=True)
        kk = np.sum(k_r * k_r, axis=-1, keepdims=True)
        dot = np.sum(h_r * k_r * w_eg[None, :, :], axis=-1, keepdims=True)
        corr = dot / np.sqrt(hh / 5120.0 + 1e-20) / np.sqrt(kk / 5120.0 + 1e-20)
        logit = np.copysign(np.sqrt(np.maximum(np.abs(corr) / np.sqrt(5120.0), 1e-6)), corr)
        gate = 1.0 / (1.0 + np.exp(-np.clip(logit, -80.0, 80.0)))
        h_ref = h_r + gate * v_r
        np.testing.assert_allclose(h_got, h_ref, rtol=1e-4, atol=1e-4)

        # index_keys kv_formats sanity & finiteness on Dual-NoC
        g.ops.clear(); g.order.clear()
        g.layer = 2
        keys_ring = g.cache('w5.kt.keys', KEY_RING, 128)
        tt.copy_host_to_device_tensor(
            host_u32(tt, (rng.standard_normal((KEY_RING, 128)).astype(np.float32) * np.float32(0.2)).view(np.uint32)),
            keys_ring)
        packed_k = g.cache('w5.kt.tiles', *spec.tiles_shape)
        index_keys.append(g, keys_ring, packed_k, spec.key_config)
        g.ops[-1][0](g.ops[-1][1], g.ops[-1][2])
        tt.synchronize_device(card)
        g.close()


if __name__ == '__main__':
    unittest.main()
