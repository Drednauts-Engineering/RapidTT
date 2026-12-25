"""The scores of the index for the rows of several slots (index_score), on one card: groups of three and four rows that share the keys of
their slot, and mixed rows, against one row in a single slot."""
import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT, configure, plan
from tests.test_v41_compressor import weight


def controls_ms(positions, slots, holes=None):
    """The controls of rows in several slots."""
    n = len(positions)
    arr = np.zeros((n, 256), np.uint32)
    holes = [0] * n if holes is None else list(holes)
    for r, (pos, slot, hole) in enumerate(zip(positions, slots, holes)):
        arr[r, 0] = pos
        arr[r, 1] = slot
        arr[r, 4] = hole
        inv = np.float32(10000.0) ** (-np.arange(0, 64, 2, dtype=np.float32) / np.float32(64.0))
        ang = np.float32(pos) * inv
        arr[r, 64:96] = np.cos(ang).astype(np.float32).view(np.uint32)
        arr[r, 96:128] = np.sin(ang).astype(np.float32).view(np.uint32)
    return arr


def mxfp4_bfp8_query(rng, batch):
    """Queries that MXFP4 and BF16 hold exactly, so that two phases of the FPU give the product of four."""
    vals = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    q = rng.choice(vals, size=(batch * 32, 128)).astype(np.float32)
    return q


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires a free Blackhole device')
class Scores(unittest.TestCase):
    def setUp(self):
        import ttnn as tt
        from rapidtt.v41.weight_stream import host_u32
        self.tt, self.host_u32 = tt, host_u32
        self.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        self.addCleanup(tt.close_mesh_device, self.card)
        self.addCleanup(configure, 1)

    def storage(self, slots):
        st = Storage(SimpleNamespace(tt=self.tt, cards=[self.card], weight=weight), 0, slots)
        st.context = LONG_CONTEXT
        self.addCleanup(st.close)
        return st

    def _run_score_case(self, n_slots, s_ctx, batch, positions, slots, *, holes=None,
                        solo=False, slot_group=0, mxfp4_q=False, seed=700):
        from rapidtt.v41.index_score import score
        tt = self.tt
        rng = np.random.default_rng(seed)
        spec = plan(20, batch)
        cap = spec.capacity
        configure(n_slots, s_ctx)
        spec = plan(20, batch)
        st = self.storage(n_slots)
        q = mxfp4_bfp8_query(rng, batch) if mxfp4_q else rng.standard_normal((batch * 32, 128), dtype='f')
        w = rng.standard_normal((batch, 32), dtype='f')
        tiles_np = rng.integers(0, 0x7f7f7f7f, spec.tiles_shape, dtype=np.uint32)
        # Exponents near one, so that no product overflows.
        tiles_np[:, :16] = rng.integers(120, 129, (spec.tiles_shape[0], 16), dtype=np.uint32) | (
            rng.integers(120, 129, (spec.tiles_shape[0], 16), dtype=np.uint32) << 8) | (
            rng.integers(120, 129, (spec.tiles_shape[0], 16), dtype=np.uint32) << 16) | (
            rng.integers(120, 129, (spec.tiles_shape[0], 16), dtype=np.uint32) << 24)
        tiles_t = self.host_u32(tt, tiles_np).to(self.card, tt.DRAM_MEMORY_CONFIG)
        g = Graph(st, 0, batch, [])
        g.layer = 20
        if solo:
            g.solo_slot = True
        if slot_group:
            g.slot_group = slot_group
        g.ctrl = g.const(controls_ms(positions, slots, holes))
        scores_t = g.temp('attn.scores', batch * (cap // 2048), 2048)
        score(g, g.const(q), g.const(w), tiles_t, scores_t, spec.config, 'full')
        for fn, tensors, desc in g.ops:
            fn(tensors, desc)
        tt.synchronize_device(self.card)
        got = scores_t.cpu().to_numpy().reshape(batch, -1).view(np.uint32)
        g.close()

        # Every row that has a token and more than 512 keys, against one row in slot 0. A slot is uploaded once.
        per_tiles = spec.slot_capacity // 8
        configure(1)
        spec1 = plan(20, 1)
        st1 = self.storage(1)
        holes_l = [0] * batch if holes is None else list(holes)
        ref_cache = {}
        for r in range(batch):
            pos, sl, hole = positions[r], slots[r], holes_l[r]
            if pos >= s_ctx or sl >= n_slots:
                continue
            vis = (pos + 1) * cap // LONG_CONTEXT
            if vis <= 512:
                continue
            if sl not in ref_cache:
                ref_tiles = np.zeros(spec1.tiles_shape, np.uint32)
                copy_n = min(per_tiles, spec1.tiles_shape[0])
                ref_tiles[:copy_n] = tiles_np[sl * per_tiles:sl * per_tiles + copy_n]
                ref_cache[sl] = self.host_u32(tt, ref_tiles).to(self.card, tt.DRAM_MEMORY_CONFIG)
            rt = ref_cache[sl]
            g1 = Graph(st1, 0, 1, [])
            g1.layer = 20
            g1.ctrl = g1.const(controls_ms([pos], [0], [hole]))
            sc1 = g1.temp('attn.scores', cap // 2048, 2048)
            score(g1, g1.const(q[r * 32:(r + 1) * 32]), g1.const(w[[r]]), rt, sc1, spec1.config, 'full')
            for fn, tensors, desc in g1.ops:
                fn(tensors, desc)
            tt.synchronize_device(self.card)
            ref = sc1.cpu().to_numpy().reshape(-1).view(np.uint32)
            g1.close()
            np.testing.assert_array_equal(
                got[r, :vis], ref[:vis],
                err_msg=f'mismatch batch={batch} sg={slot_group} solo={solo} r={r} pos={pos} slot={sl} hole={hole} vis={vis}'
            )
        self.assertEqual(kv_plan.SLOTS, 1)

    def test_groups(self):
        self._run_score_case(8, 131072, 6, [128000 + i for i in range(6)], [1] * 3 + [6] * 3,
                             slot_group=3, mxfp4_q=True, seed=701)
        self._run_score_case(8, 131072, 8, [128000 + i for i in range(8)], [1] * 4 + [6] * 4,
                             slot_group=4, mxfp4_q=True, seed=702)
        self._run_score_case(8, 131072, 12, [128000 + i for i in range(12)],
                             [0] * 3 + [2] * 3 + [5] * 3 + [7] * 3,
                             slot_group=3, mxfp4_q=True, seed=703)
        self._run_score_case(8, 131072, 16, [128000 + i for i in range(16)],
                             [0] * 4 + [2] * 4 + [5] * 4 + [7] * 4,
                             slot_group=4, mxfp4_q=True, seed=704)

    def test_short_texts_and_holes(self):
        # Rows with at most 512 keys beside long ones, a group of such rows only, holes, and a position behind the end.
        self._run_score_case(
            8, 131072, 6,
            [128000, 1000, 127999, 500, 600, 131072],
            [2, 2, 2, 7, 7, 7],
            holes=[0, 2, 1, 0, 0, 0],
            slot_group=3, mxfp4_q=True, seed=705,
        )
        self._run_score_case(
            8, 131072, 8,
            [128000, 128001, 100, 128003, 2000, 127000, 65536, 131071],
            [3, 3, 3, 3, 5, 5, 5, 5],
            holes=[3, 0, 0, 1, 2, 0, 0, 4],
            slot_group=4, mxfp4_q=True, seed=706,
        )
        # all rows of slot 7
        for rows in 6, 5:
            self._run_score_case(
                8, 131072, rows,
                [128000 + i for i in range(rows)], [7] * rows,
                holes=[0, 1, 2, 0, 3, 0][:rows],
                solo=True, mxfp4_q=True, seed=701 + rows,
            )

    def test_mixed_rows(self):
        for batch in (6, 8, 12, 16):
            with self.subTest(batch=batch):
                self._run_score_case(
                    8, 131072, batch,
                    [128000 + i for i in range(batch)],
                    [i % 8 for i in range(batch)],
                    mxfp4_q=True, seed=710 + batch,
                )


if __name__ == '__main__':
    unittest.main()
