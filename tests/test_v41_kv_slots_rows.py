"""A row of a step gives the same bits in every slot, alone and beside rows of other slots.

Without a card: with one slot of 1M positions no program has a define of the slots; with eight of them the programs do have them, and only a
step for one slot has the scans of one text. The reserves of several layouts, and that a position behind the end of a slot is refused.
On one card, against slot 0 of a single slot of 1M positions: the heads (crush), the scores of the index (index_score), the records and the
tiles of keys (record_values, index_keys), and the new keys and values of a step (v41_kv_delta, v41_index_blocks_keys), for steps of 1 to 16 rows, with the
holes of a tree and rows without a token."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import kv_plan
from rapidtt.v41.kv_plan import BFP8_TILE, KEY_RING, LONG_CONTEXT, RECORD_BYTES, configure, plan, replica_bytes, reserve_bytes
from tests.v41_graph import HEADS, decoded, execute


class Layout:
    def __init__(self, n, s):
        self.n, self.s = n, s

    def __enter__(self):
        self.prev = (kv_plan.SLOTS, kv_plan.SLOT_CONTEXT)
        configure(self.n, self.s)

    def __exit__(self, *exc):
        configure(*self.prev)


class Programs(unittest.TestCase):
    def test_one_slot(self):
        from rapidtt.v41.executor import Step
        from tests.v41_graph import Census, engine
        self.assertFalse(kv_plan.multi())
        self.assertEqual(kv_plan.slot_defines(), {})
        for rank in (0, 1):
            e = engine(rank)
            with patch('rapidtt.v41.executor.Graph', Census):
                step = Step(e, 6, 8, True)
                for q in step.queues:
                    for op, _, desc in q.ops:
                        if op is not e.storage.dev.tt.generic_op:
                            continue
                        for k in desc.kernels:
                            d = {kk: str(vv) for kk, vv in k.defines}
                            for forbidden in ('RAPIDTT_SLOTS', 'RAPIDTT_SLOT_CONTEXT', 'RAPIDTT_SOLO_SLOT'):
                                self.assertNotIn(forbidden, d, (Path(k.kernel_source).stem, d))
                step.close()

    def test_eight_slots(self):
        from rapidtt.v41 import parallel
        from rapidtt.v41.executor import Step
        from tests.v41_graph import Census, engine
        with Layout(8, 131072):
            e = engine(0)
            e.storage.slots = 8
            for solo in (False, True):
                with patch('rapidtt.v41.executor.Graph', Census):
                    # solo: all rows are of one slot
                    orig_qdsao = parallel.qdsao
                    def wrapped(group, prefix):
                        group.solo_slot = solo
                        return orig_qdsao(group, prefix)
                    with patch.object(parallel, 'qdsao', wrapped):
                        step = Step(e, 6, 8, solo)
                    stems = {}
                    for q in step.queues:
                        for op, _, desc in q.ops:
                            if op is not e.storage.dev.tt.generic_op:
                                continue
                            k = desc.kernels[0]
                            st = Path(k.kernel_source).stem
                            stems.setdefault(st, []).append({kk: str(vv) for kk, vv in k.defines})
                    step.close()
                self.assertIn('v41_attention_heads_io', stems, f'v41_attention_heads_io missing for solo={solo}')
                for d in stems['v41_attention_heads_io']:
                    self.assertEqual((d['RAPIDTT_SLOTS'], d['RAPIDTT_SLOT_CONTEXT']), ('8', '131072'))
                    self.assertEqual(d.get('RAPIDTT_CRUSH_ROTATE'), '1')
                    self.assertIn('RAPIDTT_CRUSH_BUNDLE', d)
                self.assertIn('v41_index_keys_io', stems)
                for d in stems['v41_index_keys_io']:
                    self.assertEqual((d['RAPIDTT_SLOTS'], d['RAPIDTT_SLOT_CONTEXT'], d['RAPIDTT_DUAL_NOC']),
                                     ('8', '131072', '1'))
                self.assertIn('v41_record_values_io', stems)
                for d in stems['v41_record_values_io']:
                    self.assertEqual((d['RAPIDTT_SLOTS'], d['RAPIDTT_SLOT_CONTEXT'], d['RAPIDTT_DUAL_NOC']),
                                     ('8', '131072', '1'))
                self.assertIn('v41_index_score_io', stems)
                full_scores = [d for d in stems['v41_index_score_io'] if d.get('RAPIDTT_SCORE_SUBSET') == '0']
                self.assertTrue(full_scores)
                for d in full_scores:
                    self.assertEqual((d['RAPIDTT_SLOTS'], d['RAPIDTT_SLOT_CONTEXT']), ('8', '131072'))
                    if solo:
                        self.assertEqual(d.get('RAPIDTT_SOLO_SLOT'), '1')
                        self.assertEqual(d.get('RAPIDTT_SCORE_MCAST'), '1')
                        self.assertEqual(d.get('RAPIDTT_SCORE_ROWS'), '6')
                    else:
                        self.assertNotIn('RAPIDTT_SOLO_SLOT', d)
                        self.assertNotIn('RAPIDTT_SCORE_MCAST', d)
                        self.assertEqual(d.get('RAPIDTT_SCORE_ROWS'), '1')
                # With several slots every row sends its records by itself: 28 pages.
                kind, pages = parallel.delta_layout(plan(2, 6))
                self.assertEqual((kind, pages), (3, 28))

    def test_reserves_and_positions(self):
        single = (reserve_bytes(0, LONG_CONTEXT, direct=True, width=8, kvfmt=True),
                  reserve_bytes(1, LONG_CONTEXT, direct=True, width=8, kvfmt=True))
        with Layout(8, 131072):
            self.assertEqual(
                (reserve_bytes(0, LONG_CONTEXT, direct=True, width=8, kvfmt=True),
                 reserve_bytes(1, LONG_CONTEXT, direct=True, width=8, kvfmt=True)),
                single)
        with Layout(8, 65536):
            r0 = reserve_bytes(0, LONG_CONTEXT, direct=True, width=8, kvfmt=True)
            r1 = reserve_bytes(1, LONG_CONTEXT, direct=True, width=8, kvfmt=True)
            self.assertLess(r0, single[0])
            self.assertLess(r1, single[1])
            spec = plan(2, 6)
            ctrl = np.zeros((6, 256), np.uint32)
            for i in range(6):
                ctrl[i, 0] = 65530 + i
                ctrl[i, 1] = 7
                if i:
                    ctrl[i, 2] = i
                    ctrl[i - 1, 3] = i + 1
            rows = spec.rows(ctrl)
            self.assertEqual(rows[0].window, 7 * 160 + 65530 % 160)
            self.assertEqual(rows[1].append, 7 * (65536 // 2) + 65531 // 2)
            ctrl_bad = ctrl.copy()
            ctrl_bad[5, 0] = 65536
            with self.assertRaises(ValueError):
                spec.rows(ctrl_bad)
            ctrl_bad2 = ctrl.copy()
            ctrl_bad2[0, 1] = 8
            with self.assertRaises(ValueError):
                spec.rows(ctrl_bad2)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires a free Blackhole device')
class OnCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        cls.tt = tt
        cls.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        try:
            def get_w(name):
                if name.endswith('k_norm.weight'):
                    return np.ones(128, dtype=np.float32)
                return np.ones(5120, dtype=np.float32)
            cls.st = SimpleNamespace(tt=tt, cards=[cls.card, cls.card], weight=get_w)
            cls.rng = np.random.default_rng(20261219)
        except Exception:
            tt.close_mesh_device(cls.card)
            raise

    @classmethod
    def tearDownClass(cls):
        cls.st = None
        cls.tt.close_mesh_device(cls.card)

    def _storage(self, slots):
        from rapidtt.v41.graph import Storage
        st = Storage(self.st, 0, slots)
        st.context = LONG_CONTEXT
        return st

    def _controls(self, pos_list, slot_list, hole_list=None):
        """Build controls supporting mixed slots and tree holes without altering executor.py."""
        from rapidtt.v41.reference_attention import phases
        b = len(pos_list)
        hole_list = [0] * b if hole_list is None else hole_list
        data = np.zeros((b, 256), np.uint32)
        seen = set()
        for i, (pos, slot, hole) in enumerate(zip(pos_list, slot_list, hole_list)):
            if slot in seen and slot == slot_list[i - 1] and pos == pos_list[i - 1] + 1:
                data[i, 2] = i
                data[i - 1, 3] = i + 1
            seen.add(slot)
            data[i, 0] = pos
            data[i, 1] = slot
            data[i, 4] = hole
            lpos = pos - hole
            data[i, 16:208].view('f')[:] = np.concatenate((
                *phases(lpos, False, False),
                *phases(lpos, True, False),
                *phases(max(0, lpos - 1), True, False),
            ))
        return data

    def _make_slab(self, g):
        from rapidtt.v41.weight_stream import host_u32
        tt = self.tt
        data = np.zeros((110 * 48, 1024), np.uint32)
        cfg = tt.create_sharded_memory_config(
            data.shape, tt.CoreGrid(y=10, x=11), tt.ShardStrategy.HEIGHT,
            orientation=tt.ShardOrientation.ROW_MAJOR)
        t = host_u32(tt, data).to(self.card, cfg)
        g.weights['tp4.l1'] = t
        return t

    def test_heads(self):
        """Six rows of one slot (0, 3 and 7; with the holes of a tree and from position 0 on), and six rows of several slots, against a
        single slot."""
        import gc
        from rapidtt.v41 import attention_heads, record_values
        from tests import kv_formats
        from rapidtt.v41.graph import Graph
        from rapidtt.v41.weight_stream import host_u32

        N, S = 8, 32768
        tt, rng = self.tt, self.rng
        layer = 2
        n_rec = 600
        # Distinct random records + windows for EVERY slot 0..7
        rec_by_slot = [kv_formats.encode(rng.standard_normal((n_rec, 512)).astype(np.float32) * np.float32(0.25))
                       for _ in range(N)]
        win_by_slot = [kv_formats.official_fp8(rng.standard_normal((160, 512)).astype(np.float32) * np.float32(0.25))
                       for _ in range(N)]
        sel_np = np.stack([np.sort(rng.choice(n_rec, 512, replace=False)).astype(np.uint32) for _ in range(6)])
        coeffs_np = rng.uniform(-0.5, 0.5, (6, 128)).astype(np.float32)
        sinks_np = rng.standard_normal((1, 64)).astype(np.float32) * np.float32(0.1)
        slab_init = (rng.standard_normal((110 * 48, 1024)).astype(np.float32) * np.float32(0.1)).view(np.uint32)
        slab_init.reshape(110, 48, 1024)[:32, 27, :] = 0xDEAD0013

        cases = [
            ('solo_k0_short', [490, 491, 492, 493, 494, 495], [0] * 6, [0] * 6),
            ('solo_k3_short_hole', [490, 491, 492, 493, 494, 495], [3] * 6, [0, 0, 0, 0, 2, 1]),
            ('solo_k7_pos0', [0, 1, 2, 3, 4, 5], [7] * 6, [0] * 6),
            ('solo_k7_end', [S - 6 + i for i in range(6)], [7] * 6, [0] * 6),
            ('mixed_slots_with_invalid', [0, 35, 127, 492, 494, S - 1], [0, 2, 8, 5, 3, 7], [0, 0, 0, 0, 2, 0]),
        ]

        # Build N=8 persistent buffers once; reuse ONE L1 slab across all runs to avoid L1 stacking.
        with Layout(N, S):
            st_m = self._storage(N)
            g_m0 = Graph(st_m, 0, 6, [])
            slab_m = None
            try:
                g_m0.layer = layer
                spec_m = plan(layer, 6)
                plane_m = g_m0.cache(f'attn.global.{layer}', N * spec_m.slot_capacity, spec_m.value_words)
                win_m = g_m0.cache(f'attn.window.{layer}', N * 160, 512)
                # Populate every slot's records & windows
                rec_full = np.zeros((N * spec_m.slot_capacity, spec_m.value_words), dtype=np.uint32)
                win_full = np.zeros((N * 160, 512), dtype=np.uint32)
                for s in range(N):
                    rec_full[s * spec_m.slot_capacity:s * spec_m.slot_capacity + n_rec] = rec_by_slot[s]
                    win_full[s * 160:(s + 1) * 160] = win_by_slot[s].view(np.uint32)
                tt.copy_host_to_device_tensor(host_u32(tt, rec_full), plane_m)
                tt.copy_host_to_device_tensor(host_u32(tt, win_full), win_m)
                tt.synchronize_device(self.card)
                slab_m = self._make_slab(g_m0)

                for label, pos_list, slot_list, hole_list in cases:
                    with self.subTest(case=label):
                        # 1) Multi-slot 3-in-1 (panels=20 & reuse=4)
                        g_m = Graph(st_m, 0, 6, [])
                        try:
                            g_m.layer = layer
                            g_m.ctrl = g_m.const(self._controls(pos_list, slot_list, hole_list))
                            sel_m = g_m.const(sel_np)
                            cf_m = g_m.const(coeffs_np)
                            sk_m = g_m.const(sinks_np)
                            cfg_m = {**spec_m.config, **HEADS}
                            tt.copy_host_to_device_tensor(host_u32(tt, slab_init), slab_m)
                            record_values.decode(g_m, plane_m, sel_m, slab_m, cfg_m)
                            attention_heads.attention(g_m, slab_m, sk_m, cfg_m, cf_m, win_m, 20)
                            for fn, ts, ds in g_m.ops:
                                fn(ts, ds)
                            tt.synchronize_device(self.card)
                            got = slab_m.cpu().to_numpy().reshape(110, 48, 1024).copy()

                            # Test reuse=4 keeping panels 4..19
                            r_slab = got.copy()
                            r_slab[:96, 24, :512] = 0xDEAD0014
                            r_slab[:32, 27, :] = 0xDEAD0015
                            tt.copy_host_to_device_tensor(host_u32(tt, r_slab.reshape(110 * 48, 1024)), slab_m)
                            attention_heads.attention(g_m, slab_m, sk_m, cfg_m, cf_m, win_m, 4)
                            op_r = g_m.ops[-1]
                            op_r[0](op_r[1], op_r[2])
                            tt.synchronize_device(self.card)
                            got_r = slab_m.cpu().to_numpy().reshape(110, 48, 1024).copy()
                        finally:
                            g_m.close()

                        # 2) Frozen N=1 slot-0 oracle per unique valid slot (reusing slab_m!)
                        for u_slot in sorted({s for s in slot_list if s < N}):
                            with Layout(1, LONG_CONTEXT):
                                st_f = self._storage(1)
                                g_f = Graph(st_f, 0, 6, [])
                                try:
                                    g_f.layer = layer
                                    spec_f = plan(layer, 6)
                                    plane_f = g_f.cache(f'attn.global.{layer}', spec_f.capacity, spec_f.value_words)
                                    win_f = g_f.cache(f'attn.window.{layer}', 160, 512)
                                    rec_f_np = np.zeros((spec_f.capacity, spec_f.value_words), dtype=np.uint32)
                                    rec_f_np[:n_rec] = rec_by_slot[u_slot]
                                    tt.copy_host_to_device_tensor(host_u32(tt, rec_f_np), plane_f)
                                    tt.copy_host_to_device_tensor(host_u32(tt, win_by_slot[u_slot].view(np.uint32)), win_f)
                                    tt.synchronize_device(self.card)
                                    g_f.weights['tp4.l1'] = slab_m
                                    f_slots = [0 if s == u_slot else 1 for s in slot_list]
                                    g_f.ctrl = g_f.const(self._controls(pos_list, f_slots, hole_list))
                                    cfg_f = {**spec_f.config, **HEADS}
                                    tt.copy_host_to_device_tensor(host_u32(tt, slab_init), slab_m)
                                    record_values.decode(g_f, plane_f, g_f.const(sel_np), slab_m, cfg_f)
                                    attention_heads.attention(g_f, slab_m, g_f.const(sinks_np), cfg_f, g_f.const(coeffs_np), win_f, 20)
                                    for fn, ts, ds in g_f.ops:
                                        fn(ts, ds)
                                    tt.synchronize_device(self.card)
                                    ref = slab_m.cpu().to_numpy().reshape(110, 48, 1024).copy()
                                finally:
                                    g_f.weights.pop('tp4.l1', None)
                                    g_f.close()
                                    st_f.close()

                            for r_i, s_i in enumerate(slot_list):
                                if s_i != u_slot:
                                    continue
                                np.testing.assert_array_equal(
                                    got[r_i * 16:(r_i + 1) * 16, 24, :512],
                                    ref[r_i * 16:(r_i + 1) * 16, 24, :512],
                                    err_msg=f'{label} row={r_i} slot={u_slot} q')
                                np.testing.assert_array_equal(
                                    got_r[r_i * 16:(r_i + 1) * 16, 24, :512],
                                    ref[r_i * 16:(r_i + 1) * 16, 24, :512],
                                    err_msg=f'{label} row={r_i} slot={u_slot} reuse q')
                                np.testing.assert_array_equal(
                                    got[:32, 27, :].reshape(32, 16, 8, 8)[:, :, r_i, :],
                                    ref[:32, 27, :].reshape(32, 16, 8, 8)[:, :, r_i, :],
                                    err_msg=f'{label} row={r_i} slot={u_slot} middle')
                                np.testing.assert_array_equal(
                                    got_r[:32, 27, :].reshape(32, 16, 8, 8)[:, :, r_i, :],
                                    ref[:32, 27, :].reshape(32, 16, 8, 8)[:, :, r_i, :],
                                    err_msg=f'{label} row={r_i} slot={u_slot} reuse middle')
                        for r_i, s_i in enumerate(slot_list):
                            if s_i >= N:
                                self.assertTrue(np.all(got[:32, 27, :].reshape(32, 16, 8, 8)[:, :, r_i, :] == 0xDEAD0013))
            finally:
                g_m0.weights.pop('tp4.l1', None)
                if slab_m is not None:
                    slab_m.deallocate(True)
                    del slab_m
                g_m0.close()
                st_m.close()
                gc.collect()

    def test_scores(self):
        """Six rows of one slot (0, 3 and 7), and 1 to 16 rows of several slots, against one row in a single slot."""
        from rapidtt.v41 import index_score
        from tests import kv_formats
        from rapidtt.v41.graph import Graph
        from rapidtt.v41.weight_stream import host_u32

        N, S = 8, 32768
        tt, rng = self.tt, self.rng
        layer = 2
        spec_1 = plan(layer, 1)
        per = S // 2
        tiles_per = per // 8
        # Random BFP8-like valid tiles (bounded exp bytes) across slots 0..7
        all_tiles = np.zeros((N * tiles_per, BFP8_TILE // 4), dtype=np.uint32)
        for s in range(N):
            raw = rng.integers(0, 0x7f7f7f7f, (tiles_per, BFP8_TILE // 4), dtype=np.uint32)
            # Keep exponents in moderate range 120..129 for clean finite FP32 products
            raw_b = raw.view(np.uint8)
            raw_b[:, :64] = rng.integers(120, 129, (tiles_per, 64), dtype=np.uint8)
            all_tiles[s * tiles_per:(s + 1) * tiles_per] = raw

        def run_score(st, n_slots, s_ctx, rows, q_np, w_np, tiles_t, solo=False, hole_list=None):
            b = len(rows)
            with Layout(n_slots, s_ctx):
                g = Graph(st, 0, b, [])
                g.layer = layer
                g.solo_slot = solo
                spec = plan(layer, b)
                g.ctrl = g.const(self._controls([p for p, _ in rows], [s for _, s in rows], hole_list))
                pages = spec.capacity // 2048
                scores = g.temp('s.out', b * pages, 2048)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((b * pages, 2048), np.uint32)), scores)
                index_score.score(g, g.const(q_np), g.const(w_np), tiles_t, scores, spec.config, 'full')
                for fn, ts, ds in g.ops:
                    fn(ts, ds)
                tt.synchronize_device(self.card)
                out = scores.cpu().to_numpy().reshape(b, -1).copy()
                g.close()
                return out

        with Layout(N, S):
            st_m = self._storage(N)
            g_m0 = Graph(st_m, 0, 1, [])
            g_m0.layer = layer
            tiles_m = g_m0.cache(f'attn.tiles.{layer}', N * tiles_per, BFP8_TILE // 4)
            tt.copy_host_to_device_tensor(host_u32(tt, all_tiles), tiles_m)
            tt.synchronize_device(self.card)

            # Solo B=6 mcast in slots k=0, 3, 7 (official MXFP4 Q -> 0.0 ULP exact with B=1 HiFi4!)
            for k in (0, 3, 7):
                rows = [(32700 + i, k) for i in range(6)]
                q_np = kv_formats.official_mxfp4(rng.standard_normal((6 * 32, 128)).astype(np.float32) * np.float32(0.2))
                w_np = rng.standard_normal((6, 32)).astype(np.float32) * np.float32(0.2)
                got = run_score(st_m, N, S, rows, q_np, w_np, tiles_m, solo=True)
                with Layout(1, LONG_CONTEXT):
                    st_f = self._storage(1)
                    g_f0 = Graph(st_f, 0, 1, [])
                    tiles_f = g_f0.cache(f'attn.tiles.{layer}', spec_1.tiles_shape[0], BFP8_TILE // 4)
                    # Copy slot k into slot 0
                    slot_pad = np.zeros(spec_1.tiles_shape, np.uint32)
                    slot_pad[:tiles_per] = all_tiles[k * tiles_per:(k + 1) * tiles_per]
                    tt.copy_host_to_device_tensor(host_u32(tt, slot_pad), tiles_f)
                    tt.synchronize_device(self.card)
                    for i, (pos, _) in enumerate(rows):
                        ref = run_score(st_f, 1, LONG_CONTEXT, [(pos, 0)],
                                        q_np[i * 32:(i + 1) * 32], w_np[[i]], tiles_f, solo=True)
                        vis = (pos + 1) // 2
                        np.testing.assert_array_equal(
                            got[i, :vis], ref[0, :vis],
                            err_msg=f'solo mcast slot={k} row={i} pos={pos} vis={vis}')
                    g_f0.close()
                    st_f.close()

            # Mixed batch invariance across B = 1, 2, 4, 6, 8, 12, 16
            st_f = self._storage(1)
            with Layout(1, LONG_CONTEXT):
                g_f0 = Graph(st_f, 0, 1, [])
                tiles_f_by_slot = {}
                for b in (1, 2, 4, 6, 8, 12, 16):
                    rows = [(1200 + 2000 * (i % 7) + (i // 7) * 5, i % N) for i in range(b)]
                    q_np = rng.standard_normal((b * 32, 128)).astype(np.float32) * np.float32(0.2)
                    w_np = rng.standard_normal((b, 32)).astype(np.float32) * np.float32(0.2)
                    got = run_score(st_m, N, S, rows, q_np, w_np, tiles_m, solo=False)
                    # Check one row per slot (up to all rows for b<=8)
                    for i, (pos, s) in enumerate(rows):
                        if s not in tiles_f_by_slot:
                            pad = np.zeros(spec_1.tiles_shape, np.uint32)
                            pad[:tiles_per] = all_tiles[s * tiles_per:(s + 1) * tiles_per]
                            tf = g_f0.cache(f'tf.{s}', spec_1.tiles_shape[0], BFP8_TILE // 4)
                            tt.copy_host_to_device_tensor(host_u32(tt, pad), tf)
                            tiles_f_by_slot[s] = tf
                        ref = run_score(st_f, 1, LONG_CONTEXT, [(pos, 0)],
                                        q_np[i * 32:(i + 1) * 32], w_np[[i]], tiles_f_by_slot[s], solo=True)
                        vis = (pos + 1) // 2
                        np.testing.assert_array_equal(
                            got[i, :vis], ref[0, :vis],
                            err_msg=f'mixed B={b} row={i} slot={s} pos={pos}')
                g_f0.close()
            st_f.close()
            g_m0.close()
            st_m.close()

    def test_records_and_key_tiles(self):
        """Rows of the slots 0 to 7, against a single slot."""
        from rapidtt.v41 import index_keys, record_values
        from tests import kv_formats
        from rapidtt.v41.parallel import _slab, slice_copy
        from rapidtt.v41.graph import Graph
        from rapidtt.v41.weight_stream import host_u32

        N, S = 8, 32768
        tt, rng = self.tt, self.rng
        layer = 2
        per = S // 2
        tiles_per = per // 8
        keys_ring_np = rng.standard_normal((N * KEY_RING, 128)).astype(np.float32) * np.float32(0.5)
        n_rec = 1024
        rec_by_slot = [kv_formats.encode(rng.standard_normal((n_rec, 512)).astype(np.float32) * np.float32(0.25))
                       for _ in range(N)]

        with Layout(N, S):
            st_m = self._storage(N)
            g_m = Graph(st_m, 0, 8, [])
            g_m.layer = layer
            spec_m = plan(layer, 8)
            ring_m = g_m.cache(f'attn.keys.{layer}', N * KEY_RING, 128)
            tiles_m = g_m.cache(f'attn.tiles.{layer}', N * tiles_per, BFP8_TILE // 4)
            rec_m = g_m.cache(f'attn.global.{layer}', N * per, RECORD_BYTES // 4)
            tt.copy_host_to_device_tensor(host_u32(tt, keys_ring_np.view(np.uint32)), ring_m)
            tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((N * tiles_per, BFP8_TILE // 4), np.uint32)), tiles_m)
            rec_full = np.zeros((N * per, RECORD_BYTES // 4), dtype=np.uint32)
            for s in range(N):
                rec_full[s * per:s * per + n_rec] = rec_by_slot[s]
            tt.copy_host_to_device_tensor(host_u32(tt, rec_full), rec_m)
            tt.synchronize_device(self.card)

            # 8 distinct slots, odd positions so N=1 batch=1 publishes the same key & panel as slot k
            rows = [(41, 0), (131, 1), (495, 2), (1051, 3), (1201, 4), (1601, 5), (1801, 6), (2041, 7)]
            g_m.ctrl = g_m.const(self._controls([p for p, _ in rows], [s for _, s in rows]))
            sel_np = np.stack([np.sort(rng.choice(n_rec, 512, replace=False)).astype(np.uint32) for _ in range(8)])
            slab = _slab(g_m)
            index_keys.append(g_m, ring_m, tiles_m, spec_m.key_config)
            record_values.decode(g_m, rec_m, g_m.const(sel_np), slab, {**spec_m.config, **HEADS})
            execute(g_m)
            got_tiles = tiles_m.cpu().to_numpy().copy()
            got_dec = decoded(slab, 8)
            g_m.close()
            st_m.close()

        # Verify each slot against N=1 slot 0
        with Layout(1, LONG_CONTEXT):
            st_f = self._storage(1)
            for i, (pos, s) in enumerate(rows):
                g_f = Graph(st_f, 0, 1, [])
                g_f.layer = layer
                spec_f = plan(layer, 1)
                ring_f = g_f.cache(f'rk.{s}', KEY_RING, 128)
                tiles_f = g_f.cache(f'tf.{s}', spec_f.tiles_shape[0], BFP8_TILE // 4)
                rec_f = g_f.cache(f'rc.{s}', spec_f.capacity, RECORD_BYTES // 4)
                tt.copy_host_to_device_tensor(
                    host_u32(tt, keys_ring_np[s * KEY_RING:(s + 1) * KEY_RING].view(np.uint32)), ring_f)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros(spec_f.tiles_shape, np.uint32)), tiles_f)
                slice_copy(g_f, g_f.const(rec_by_slot[s]), rec_f, pages=n_rec)
                execute(g_f)
                g_f.ops.clear()
                g_f.ctrl = g_f.const(self._controls([pos], [0]))
                slab = _slab(g_f)
                index_keys.append(g_f, ring_f, tiles_f, spec_f.key_config)
                record_values.decode(g_f, rec_f, g_f.const(sel_np[[i]]), slab, {**spec_f.config, **HEADS})
                execute(g_f)
                ref_tiles = tiles_f.cpu().to_numpy().copy()
                ref_dec = decoded(slab, 1)[0]
                vis = (pos + 1) // 2
                n = min(512, vis)
                np.testing.assert_array_equal(got_dec[i, :n], ref_dec[:n], err_msg=f'kvdec slot={s} pos={pos}')
                first = pos // 2
                for p_id in range(first // 32, (vis + 31) // 32):
                    np.testing.assert_array_equal(
                        got_tiles[s * tiles_per + p_id * 4:s * tiles_per + (p_id + 1) * 4],
                        ref_tiles[p_id * 4:(p_id + 1) * 4],
                        err_msg=f'key_tiles slot={s} panel={p_id}')
                g_f.close()
            st_f.close()

    def test_new_keys_and_values(self):
        """What a card sends and what it receives for rows of the slots 0 to 7, against a single slot."""
        from rapidtt.v41 import parallel
        from rapidtt.v41.graph import Graph
        from rapidtt.v41.weight_stream import host_u32

        N, S = 8, 32768
        tt, rng = self.tt, self.rng
        layer = 2
        per = S // 2
        rows = [(11, 0), (12, 2), (1030, 5), (1031, 5), (1900, 7), (1901, 3)]
        b = len(rows)
        win_src = rng.integers(0, 1 << 30, (N * 160, 512), dtype=np.uint32)
        coeff_src = rng.integers(0, 1 << 30, (b, 128), dtype=np.uint32)
        sel_src = rng.integers(0, 1 << 30, (b, 512), dtype=np.uint32)
        rec_src = rng.integers(0, 1 << 30, (b, 96), dtype=np.uint32)
        carry_src = rng.integers(0, 1 << 30, (b, 1024), dtype=np.uint32)

        def run_pair(n_slots, s_ctx, rlist):
            with Layout(n_slots, s_ctx):
                st = self._storage(n_slots)
                g_tx = Graph(st, 0, len(rlist), [])
                g_tx.layer, g_tx.card, g_tx.rank = layer, 0, 0
                spec = plan(layer, len(rlist))
                kind, pages = parallel.delta_layout(spec)
                ctrl_np = self._controls([p for p, _ in rlist], [s for _, s in rlist])
                g_tx.ctrl = g_tx.const(ctrl_np)
                pkt = g_tx.temp('pkt', pages, 512)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((pages, 512), np.uint32)), pkt)
                win_t = g_tx.cache(f'attn.window.{layer}', n_slots * 160, 512)
                rec_t = g_tx.cache(f'attn.global.{layer}', n_slots * spec.slot_capacity, 96)
                car_t = g_tx.cache(f'attn.partial.{layer}', n_slots * 17, 1024)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((n_slots * spec.slot_capacity, 96), np.uint32)), rec_t)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((n_slots * 17, 1024), np.uint32)), car_t)
                # Seed sender planes at each row's target offset
                w_buf = np.zeros((n_slots * 160, 512), np.uint32)
                r_buf = np.zeros((n_slots * spec.slot_capacity, 96), np.uint32)
                c_buf = np.zeros((n_slots * 17, 1024), np.uint32)
                for i, (pos, sl) in enumerate(rlist):
                    w_buf[sl * 160 + pos % 160] = win_src[sl * 160 + pos % 160]
                    if pos & 1:
                        r_buf[sl * spec.slot_capacity + pos // 2] = rec_src[i]
                    else:
                        c_buf[sl * 17 + (pos // 2) % 17] = carry_src[i]
                tt.copy_host_to_device_tensor(host_u32(tt, w_buf), win_t)
                tt.copy_host_to_device_tensor(host_u32(tt, r_buf), rec_t)
                tt.copy_host_to_device_tensor(host_u32(tt, c_buf), car_t)
                cf_tx = g_tx.const(coeff_src[:len(rlist)])
                sl_tx = g_tx.const(sel_src[:len(rlist)])
                parallel._delta(g_tx, pkt, win_t, cf_tx, [rec_t, sl_tx], kind, 0)
                for fn, ts, ds in g_tx.ops:
                    fn(ts, ds)
                tt.synchronize_device(self.card)
                pkt_np = pkt.cpu().to_numpy().copy()
                # Also seed window & coeff lanes on pkt (since tx kind=3 writes lanes 2..5 only)
                pkt_np[:len(rlist)] = w_buf[[sl * 160 + pos % 160 for pos, sl in rlist]]
                for i in range(len(rlist)):
                    pkt_np[len(rlist) + i // 4, (i % 4) * 128:(i % 4 + 1) * 128] = coeff_src[i]

                g_rx = Graph(st, 1, len(rlist), [])
                g_rx.layer, g_rx.card, g_rx.rank = layer, 1, 0
                g_rx.ctrl = g_rx.const(ctrl_np)
                pkt_r = g_rx.const(pkt_np)
                w_rx = g_rx.temp('w_rx', n_slots * 160, 512)
                c_rx = g_rx.temp('c_rx', len(rlist), 128)
                s_rx = g_rx.temp('s_rx', len(rlist), 512)
                r_rx = g_rx.temp('r_rx', n_slots * spec.slot_capacity, 96)
                car_rx = g_rx.cache(f'attn.partial.{layer}', n_slots * 17, 1024)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((n_slots * 160, 512), np.uint32)), w_rx)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((len(rlist), 128), np.uint32)), c_rx)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((len(rlist), 512), np.uint32)), s_rx)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((n_slots * spec.slot_capacity, 96), np.uint32)), r_rx)
                tt.copy_host_to_device_tensor(host_u32(tt, np.zeros((n_slots * 17, 1024), np.uint32)), car_rx)
                parallel._delta(g_rx, pkt_r, w_rx, c_rx, [r_rx, s_rx], kind, 0)
                for fn, ts, ds in g_rx.ops:
                    fn(ts, ds)
                tt.synchronize_device(self.card)
                out = (w_rx.cpu().to_numpy().copy(), c_rx.cpu().to_numpy().copy(),
                       s_rx.cpu().to_numpy().copy(), r_rx.cpu().to_numpy().copy(),
                       car_rx.cpu().to_numpy().copy())
                g_rx.close(); g_tx.close(); st.close()
                return out

        w_got, c_got, s_got, r_got, car_got = run_pair(N, S, rows)
        for i, (pos, sl) in enumerate(rows):
            np.testing.assert_array_equal(w_got[sl * 160 + pos % 160], win_src[sl * 160 + pos % 160],
                                          err_msg=f'v41_kv_delta window row={i} slot={sl}')
            np.testing.assert_array_equal(c_got[i], coeff_src[i], err_msg=f'v41_kv_delta coeff row={i}')
            if pos >= 1025:
                np.testing.assert_array_equal(s_got[i], sel_src[i], err_msg=f'v41_kv_delta sel row={i}')
            if pos & 1:
                np.testing.assert_array_equal(r_got[sl * per + pos // 2], rec_src[i],
                                              err_msg=f'v41_kv_delta rec row={i} slot={sl}')
            else:
                np.testing.assert_array_equal(car_got[sl * 17 + (pos // 2) % 17], carry_src[i],
                                              err_msg=f'v41_kv_delta carry row={i} slot={sl}')


if __name__ == '__main__':
    unittest.main()
