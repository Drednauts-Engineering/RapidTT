"""Drafted blocks that are a tree: a chain, and a leaf at every second depth or so (draft_tree.py, draft_tree_commit.py). CPU only.

The readers of the attention (v41_rope_keys_io, v41_record_values_io, v41_index_score_io with the View of v41_attention_products.hpp), v41_fork and v41_index_keys_io
run on the host with their real sources (tests/tree_readers.cpp, tests/v41_tree.py) over the bytes of every plane, at short positions,
behind 2,048 and 16,384, and near the end of 1M:

- Every leaf of a random tree reads exactly what plain decoding of its path reads: the scores (with -inf over its hole), the chosen IDs (its
  own key under another number), the records, the panels of keys and the tiles of queries.
- Moving an accepted leaf (v41_fork, and index_keys for one row) leaves every plane as plain decoding leaves it, and the next block
  then reads the same bytes.
- The score of a key does not depend on its place in a tile (the reduction of v41_index_score_compute, on a model of the lanes).
- v41_index_gate.hpp: the rows of a tree get the same decision as plain decoding at the same positions. Below the thresholds no row reads
  the projections of the index that are skipped, from there on every core runs them in full, and controls that are not valid never take the
  short way.

The host's side, draft_tree.py and what uses it, has its own classes below."""
import unittest

import numpy as np

from tests import v41_tree as W

NATIVE = None


def native():
    global NATIVE
    if NATIVE is None:
        NATIVE = W.Native()
    return NATIVE


def comb_for(p, seed, block8=False):
    """A random parity comb of five chain tokens: chain length k, leaves at free rows with the depth parity, some of them the chain's own."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        k = int(rng.integers(0, 5))
        chain = [1000+seed*10+i for i in range(k+1)]       # row 0 = seed token, rows 1..k chain
        leaves, used = {}, set()
        for r in range(k+1, 6):
            opts = [d for d in range(1, k+2) if (r-d) % 2 == 0 and d not in used
                    and (not block8 or (p+d)//8 == (p+r)//8)]
            if opts and rng.random() < 0.85:
                d = int(rng.choice(opts))
                used.add(d)
                leaves[r] = (d, 50000+seed*10+r)
            elif (d := k-(r-k) % 2) > 0 and (not block8 or (p+d)//8 == (p+r)//8):
                leaves[r] = (d, chain[d])
        if leaves:
            return chain, leaves
    raise AssertionError('no comb')


class Readers(unittest.TestCase):
    """What a leaf reads, with the real sources of the readers."""

    @classmethod
    def setUpClass(cls):
        cls.n = native()
        cls.cand = W.Pipeline(cls.n)

    # positions: all direct / short sparse / full scans / beyond 16,384 (block rule) / 1M boundary
    STARTS = (300, 1500, 3000, 20000, (1 << 20)-8)

    def world(self, p):
        return W.World(p, tiles=p < (1 << 18) or 'tail')

    def test_leaf_rows_equal_the_linear_decode_of_their_path(self):
        for p in self.STARTS:
            for seed in range(8 if p < (1 << 18) else 3):
                block8 = p >= 16384
                chain, leaves = comb_for(p, seed, block8)
                rows = W.comb_rows(p, chain, leaves)
                tree = W.run_block(self.cand, self.world(p), rows)
                for kind, res in tree.items():
                    if res.get('scores') is not None:       # the writer reads the words of the reader again, not its cache
                        self.assertGreater(res['invalidates'], 0, (p, kind))
                # chain rows 0..k against the plain chain block of the same tokens
                lin = W.chain_rows(p, chain, 6)
                ref = W.run_block(self.cand, self.world(p), lin)
                for r in range(len(chain)):
                    with self.subTest(p=p, seed=seed, chain_row=r):
                        self.assertEqual(W.compare_rows(tree, ref, r, r, rows, lin), [])
                for r, (d, t) in leaves.items():
                    lin = W.chain_rows(p, list(chain[:d])+[t], 6)
                    ref = W.run_block(self.cand, self.world(p), lin)
                    with self.subTest(p=p, seed=seed, leaf=r, depth=d):
                        self.assertEqual(rows[r].hole, r-d)
                        self.assertEqual(W.compare_rows(tree, ref, r, d, rows, lin), [])

    # v41_index_gate.hpp's thresholds: the ratio-1 programs (L20 and its rerankers) skip the index projections while
    # the block's last storage position is below 512, the paired (ratio-2) sources below 1,025.
    FIRST = {1: 512, 2: 1025}

    def test_below_the_thresholds_comb_rows_never_read_the_skipped_projections(self):
        # Under the fast path the index query / weights of the replay are stale. For every kind whose gate skips
        # them, each comb row must still get exactly the outputs of the straight-line decode of its path.
        # Non-vacuity: past both thresholds the replaced inputs do reach (and change) every score program.
        chain, leaves = comb_for(1500, 0)
        rows = W.comb_rows(1500, chain, leaves)
        fresh = W.run_block(self.cand, self.world(1500), rows)
        self.cand.stale = {1: 1, 2: 1}
        try:
            changed = W.run_block(self.cand, self.world(1500), rows)
        finally:
            self.cand.stale = {}
        for kind in ('w2', 'w20', 'w24', 'w28'):
            self.assertFalse(np.array_equal(fresh[kind]['scores'], changed[kind]['scores']), kind)
        checked = 0
        for p in (1, 100, 300, 506, 600, 1000, 1019):
            stale = {ratio for ratio, first in self.FIRST.items() if p+5 < first}
            kinds = tuple(kind for kind, ratio in W.KINDS if ratio in stale)
            for seed in range(6):
                chain, leaves = comb_for(p, seed)
                rows = W.comb_rows(p, chain, leaves)
                fresh = W.run_block(self.cand, self.world(p), rows)
                self.cand.stale = {ratio: 1000*p+seed+1 for ratio in stale}
                try:
                    tree = W.run_block(self.cand, self.world(p), rows)
                finally:
                    self.cand.stale = {}
                for kind in kinds:
                    # below its threshold no row of a kind gets a score written, fresh or stale: the skipped
                    # projections have no consumer, and nothing any row reads changes
                    self.assertFalse(fresh[kind]['scores'].any() or tree[kind]['scores'].any(), (p, kind))
                    for r in range(6):
                        self.assertEqual(W.compare_rows(tree, fresh, r, r, rows, rows, (kind,)), [],
                                         (p, seed, kind, r))
                lin = W.chain_rows(p, chain, 6)
                ref = W.run_block(self.cand, self.world(p), lin)
                for r in range(len(chain)):
                    self.assertEqual(W.compare_rows(tree, ref, r, r, rows, lin, kinds), [], (p, seed, r))
                for r, (d, t) in leaves.items():
                    lin = W.chain_rows(p, list(chain[:d])+[t], 6)
                    ref = W.run_block(self.cand, self.world(p), lin)
                    with self.subTest(p=p, seed=seed, leaf=r, depth=d):
                        self.assertEqual(W.compare_rows(tree, ref, r, d, rows, lin, kinds), [])
                    checked += 1
        self.assertGreater(checked, 30)

    def test_at_and_past_the_thresholds_leaf_rows_equal_the_linear_decode(self):
        # Blocks whose last row reaches 512 / 1,025 and blocks starting at 512, 513, 1,024, 1,025, 2,048, 20,000 and
        # at the 1M end, all kinds with fresh index projections (IndexGate: the gate runs them there). Production
        # keeps chains in the 504-519 / 1,008-1,039 bands and from 262,144 on; these combs are synthetic.
        for p in (507, 508, 512, 513, 1020, 1021, 1024, 1025, 2048, 20000, (1 << 20)-8):
            for seed in range(3):
                chain, leaves = comb_for(p, seed, p >= 16384)
                rows = W.comb_rows(p, chain, leaves)
                tree = W.run_block(self.cand, self.world(p), rows)
                lin = W.chain_rows(p, chain, 6)
                ref = W.run_block(self.cand, self.world(p), lin)
                for r in range(len(chain)):
                    with self.subTest(p=p, seed=seed, chain_row=r):
                        self.assertEqual(W.compare_rows(tree, ref, r, r, rows, lin), [])
                for r, (d, t) in leaves.items():
                    lin = W.chain_rows(p, list(chain[:d])+[t], 6)
                    ref = W.run_block(self.cand, self.world(p), lin)
                    with self.subTest(p=p, seed=seed, leaf=r, depth=d):
                        self.assertEqual(W.compare_rows(tree, ref, r, d, rows, lin), [])

    def test_the_gate_sees_a_leaf_mixed_with_its_hole(self):
        # Sensitivity: without the hole word the readers give a leaf its storage prefix, never its path's.
        def blind(rows, controls=W.controls):
            ctrl = controls(rows)
            ctrl[:, 4] = 0
            return ctrl
        for p in (300, 3000, 20000):
            chain, leaves = comb_for(p, 0, p >= 16384)
            rows = W.comb_rows(p, chain, leaves)
            with mock.patch.object(W, 'controls', blind):
                tree = W.run_block(self.cand, self.world(p), rows)
            for r, (d, t) in leaves.items():
                lin = W.chain_rows(p, list(chain[:d])+[t], 6)
                ref = W.run_block(self.cand, self.world(p), lin)
                self.assertNotEqual(W.compare_rows(tree, ref, r, d, rows, lin), [], (p, r, d))

    def next_rows(self, start, path, width=6):
        return [W.Row(start+i, start+i, tuple(path)+tuple(70000+j for j in range(i+1)), i) for i in range(width)]

    def test_relocated_leaf_state_and_the_next_block_equal_the_linear_chain(self):
        covered = set()
        for p in (300, 1501, 3000, 20001):
            for seed in range(6):
                chain, leaves = comb_for(p, seed, p >= 16384)
                for r, (d, t) in leaves.items():
                    if r == d:
                        continue        # a leaf at its own depth's row is already in place (no relocation)
                    covered.add(((p+d) % 2, r-d))
                    with self.subTest(p=p, seed=seed, leaf=r, depth=d):
                        rows = W.comb_rows(p, chain, leaves)
                        tw = self.world(p)
                        W.run_block(self.cand, tw, rows, kinds=())
                        W.relocate(self.cand, tw, p+r, p+d)
                        lin = W.chain_rows(p, list(chain[:d])+[t], 6)
                        lw = self.world(p)
                        W.run_block(self.cand, lw, lin, kinds=())
                        self.assertEqual(W.committed_equal(tw, lw, p+d), [])
                        nxt = self.next_rows(p+d+1, list(chain[:d])+[t])
                        a = W.run_block(self.cand, tw, nxt)
                        b = W.run_block(self.cand, lw, nxt)
                        for i in range(6):
                            self.assertEqual(W.compare_rows(a, b, i, i, nxt, nxt), [])
        # both logical parities (pair record / carry) and both holes of a B6 comb were relocated
        self.assertEqual(covered, {(0, 2), (0, 4), (1, 2), (1, 4)})

    def test_with_several_slots_one_row_of_a_tree_builds_the_panels_again(self):
        """Its panels have the keys of all rows, whoever is done last. A leaf of its own finds its key by them (v41_index_score_io)."""
        from rapidtt.v41 import draft_tree as T
        seen = 0
        for p in (601, 2365, 20001):
            for seed in range(6):
                chain, leaves = comb_for(p, seed, p >= 16384)
                tokens = [*chain[1:], *[0]*(6-len(chain))]
                for r, (_, t) in leaves.items():
                    tokens[r-1] = t
                k = len(chain)-1
                comb = T.Comb(k, tuple(chain[1:]), tuple((r, d, t) for r, (d, t) in sorted(leaves.items())), tuple(r for r in range(k+1, 6) if r not in leaves), tuple(tokens))
                ctrl = T.controls(p, comb, 0, W.CONTEXT)
                self.assertEqual(ctrl[:, 3].tolist(), [2, 3, 4, 5, 6, 0])
                old = ctrl.copy()                       # word 3 of a row that the text does not go on behind, as it was
                old[:-1, 3] *= ctrl[1:, 2] == np.arange(1, 6)
                seen += (old != ctrl).any()
                rows, tiles = W.comb_rows(p, chain, leaves), []
                for words, last_first in ((ctrl, False), (ctrl, True), (old, True)):
                    world = self.world(p)
                    for row in rows:
                        world.write_row(row)
                    for ratio in (1, 2):
                        self.cand.refresh_slots(world, ratio, words, last_first)
                    tiles.append(world.tiles)
                whole = self.world(p)
                for row in rows:
                    whole.write_row(row)
                for ratio in (1, 2):
                    self.cand.refresh(whole, ratio, ctrl, 6)
                    for some in tiles[:2]:
                        self.assertTrue(np.array_equal(some[ratio], whole.tiles[ratio]), (p, seed, ratio))
                if (old != ctrl).any():
                    self.assertFalse(np.array_equal(tiles[2][1], whole.tiles[1]), (p, seed))
        self.assertGreater(seen, 12)

    def test_the_gate_sees_a_missing_relocation(self):
        # Sensitivity: without the copies (or without the tile refresh) the committed planes differ.
        p = 3000
        chain, leaves = comb_for(p, 1)
        r, (d, t) = next((r, leaf) for r, leaf in leaves.items() if leaf[1] not in chain)
        rows = W.comb_rows(p, chain, leaves)
        tw, lw = self.world(p), self.world(p)
        W.run_block(self.cand, tw, rows, kinds=())
        W.run_block(self.cand, lw, W.chain_rows(p, list(chain[:d])+[t], 6), kinds=())
        bad = W.committed_equal(tw, lw, p+d)
        self.assertIn(('records', 1), bad)
        self.assertTrue(any(b[0] == 'window' for b in bad))


    def test_to_record_the_relocation_changes_nothing(self):
        # Relocator.warm() runs with the first step of six rows, and then a long text may be in slot 0.
        from rapidtt.v41.draft_tree_commit import Relocator
        rel, ran = Relocator(SimpleNamespace(pages=[{}, {}])), []
        graph = SimpleNamespace(tt=SimpleNamespace(), device=None)
        rel.forks = {}
        rel.tiles = {2: (graph, [(lambda *args: None, None, None)]), 20: (graph, [(lambda *args: None, None, None)])}
        rel._upload_tile = lambda source, pos, slot=0: ran.append((source, pos, slot))
        rel.warm()
        self.assertEqual([source for source, _, _ in ran], [2, 20])
        world = self.world(3000)
        tiles = {r: t.copy() for r, t in world.tiles.items()}
        ctrl = np.zeros((1, 256), np.uint32)
        for source, pos, slot in ran:
            ctrl[0, :2] = pos, slot
            self.cand.refresh(world, 1 if source == 20 else 2, ctrl, 1)
        for r in (1, 2):
            self.assertTrue(np.array_equal(world.tiles[r], tiles[r]), r)
        ctrl[0, :2] = 0                     # as it was before: the panel of the first keys lost them
        self.cand.refresh(world, 1, ctrl, 1)
        self.assertFalse(np.array_equal(world.tiles[1], tiles[1]))


class ScoreSlots(unittest.TestCase):
    """v41_index_score_compute's head reduction is per key: a key's score is the same bits in every tile slot."""

    def test_a_keys_score_does_not_depend_on_its_tile_slot(self):
        reduce = W.lanes(native())
        rng = np.random.default_rng(11)
        for trial in range(300):
            scale = 2.0**int(rng.integers(-20, 20))
            a = np.maximum(rng.standard_normal((32, 32)), 0).astype(np.float32)*np.float32(scale)  # after ReLU
            a[rng.random((32, 32)) < 0.2] = 0
            g = rng.standard_normal(32).astype(np.float32)
            base = reduce(a, g)
            self.assertTrue(np.isfinite(base).all())
            perm = rng.permutation(32)
            moved = np.empty_like(a)
            moved[perm] = a
            self.assertTrue(np.array_equal(reduce(moved, g)[perm].view(np.uint32), base.view(np.uint32)), trial)
            # no other key's bits reach this key's lanes
            k = int(rng.integers(32))
            other = np.maximum(rng.standard_normal((32, 32)), 0).astype(np.float32)
            other[k] = a[k]
            self.assertEqual(reduce(other, g)[k].view(np.uint32), base[k].view(np.uint32), trial)

    def test_the_lane_model_reduces_all_32_heads(self):
        # The model is not vacuous: the score is the gated sum over heads (to rounding) divided by 64.
        reduce = W.lanes(native())
        rng = np.random.default_rng(3)
        a = rng.random((32, 32)).astype(np.float32)
        g = rng.standard_normal(32).astype(np.float32)
        np.testing.assert_allclose(reduce(a, g), (a.astype(np.float64) @ g)/64, rtol=1e-5, atol=1e-6)


# ================================================================================================ host logic
import itertools
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rapidtt.v41 import draft_tree as T
from tests.fake_engine import Fake, bare, sequence

POLICY = Path(__file__).resolve().parent.parent/'config'/'draft_tree_policy.json'


def enabled_settings():
    model = json.loads(POLICY.read_text())['model']
    return T.Settings(True, model, 'test')


def worth(model, start, proposals, runners, margins, comb):
    """The tokens that a block says by the rates of its rows, less what these take. None if it breaks a rule."""
    said, rates = 1., [1.]
    for d, m in enumerate(margins, 1):
        rates.append(rates[-1]*T.rate(model, 0, d, None if math.isnan(m) else m))
    total = sum(rates[1:comb.k+1])-T.PRICE*(comb.k+len(comb.dead))
    for row, d, t in comb.leaves:
        if (row-d) % 2 or start >= T.BLOCK8 and (start+row)//8 != (start+d)//8:
            return None
        if d > comb.k or t != comb.chain[d-1]:
            if t != runners[d-1] or t < 0 or t == proposals[d-1] or math.isnan(margins[d-1]):
                return None
            total += rates[d-1]*T.rate(model, 1, d, -margins[d-1])-T.PRICE
    return total


def every_block(proposals, runners):
    """In every row behind the chain a second choice, one of the chain again, or nothing."""
    for k in range(1, 6):
        free = range(k+1, 6)
        for what in itertools.product(*([None, *((d, runners[d-1]) for d in range(1, min(k+1, 5)+1)), *((d, proposals[d-1]) for d in range(1, k+1))] for _ in free)):
            if len({x for x in what if x and x[1] == runners[x[0]-1]}) < sum(x is not None and x[1] == runners[x[0]-1] for x in what):
                continue
            leaves = tuple((row, *x) for row, x in zip(free, what) if x)
            yield T.Comb(k, tuple(proposals[:k]), leaves, tuple(row for row, x in zip(free, what) if not x), (0,)*5)


class Policy(unittest.TestCase):
    def test_off_without_the_switch_and_strict_with_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'draft_tree.json'
            self.assertIs(T.settings(path), T.OFF)
            raw = POLICY.read_bytes()
            (Path(tmp)/'draft_tree_policy.json').write_bytes(raw)
            import hashlib
            good = {'enabled': True, 'policy': 'draft_tree_policy.json', 'policy_sha256': hashlib.sha256(raw).hexdigest()}
            path.write_text(json.dumps(good))
            T._cache.clear()
            s = T.settings(path)
            self.assertTrue(s.enabled)
            self.assertEqual(sorted(s.model['margin']), ['0,1', '0,2', '0,3', '1,1', '1,2', '1,3', '2,1', '2,2', '2,3'])
            path.write_text(json.dumps({**good, 'policy_sha256': '0'*64}))
            T._cache.clear()
            with self.assertRaises(ValueError):
                T.settings(path)
            T._cache.clear()
        # Without the file nothing is drafted as a tree.
        switch = T.CONFIG.is_file() and json.loads(T.CONFIG.read_text())['enabled']
        self.assertEqual(T.settings().enabled, switch)

    def test_rates(self):
        model = enabled_settings().model
        for key, g in model['margin'].items():
            rank, depth = map(int, key.split(','))
            if rank > 1:
                continue
            edges, values = g['edges'], g['values']
            for i, e in enumerate(edges):
                self.assertEqual(T.rate(model, rank, depth, e), values[i])            # side='left'
                self.assertEqual(T.rate(model, rank, depth, e+1e-9), values[min(i+1, len(values)-1)])
            self.assertEqual(T.rate(model, rank, depth, -1e9), values[0])
            self.assertEqual(T.rate(model, rank, depth, 1e9), values[-1])
        self.assertEqual(T.rate(model, 0, 2, float('nan')), model['margin']['0,2']['mean'])
        self.assertEqual(T.rate(model, 1, 2, float('nan')), 0.0)

    def test_build_gives_the_best_tree(self):
        """No other block is worth more, by the rates of its rows and what these take."""
        model = enabled_settings().model
        rng = np.random.default_rng(1)
        seen = Counter()
        for trial in range(240):
            start = int(rng.choice([100, 3000, 9000, 20000, 200000, 300000, 510, 2045, 16380]))
            props = [int(x) for x in rng.integers(2, 129280, 5)]
            runners = [int(x) if rng.random() < 0.9 else -1 for x in rng.integers(2, 129280, 5)]
            margins = [float(x) if rng.random() < 0.95 else float('nan') for x in rng.exponential(2.0, 5)]
            comb = T.build(model, start, props, runners, margins)
            comb.check()
            self.assertEqual(comb.chain, tuple(props[:comb.k]))
            if not T.allowed(start):
                self.assertEqual(comb, T.chain(props))
                continue
            got = worth(model, start, props, runners, margins, comb)
            best = max(x for x in (worth(model, start, props, runners, margins, c) for c in every_block(props, runners)) if x is not None)
            # far into a text the leaves have to stay in blocks of eight positions, and the first row that can have one takes the best
            self.assertGreaterEqual(got, best-(1e-9 if start < T.BLOCK8 else .05))
            own = [x for x in comb.leaves if x[2] == runners[x[1]-1]]
            seen.update({'other choices': bool(own), 'again': len(own) < len(comb.leaves), 'chains': not comb.leaves})
        self.assertGreater(min(seen['other choices'], seen['again']), 5)
        self.assertGreater(seen['chains'], 0)

    def test_host_rules(self):
        self.assertTrue(T.allowed(3000))
        for start in (504, 519, 1008, 1039, 2040, 2047, 16376, 16391, T.SCAN4-5, T.SCAN4+100, 0):
            self.assertFalse(T.allowed(start), start)
        model = enabled_settings().model
        comb = T.build(model, 3000, [5, 6, 7, 8, 1], [9, 10, 11, 12, 13], [0.1]*5)     # EOS in the chain
        self.assertFalse(comb.is_tree)

    def test_layout_words_round_trip_and_checks(self):
        model = enabled_settings().model
        rng = np.random.default_rng(2)
        seen = 0
        for _ in range(500):
            comb = T.build(model, 4000, [int(x) for x in rng.integers(2, 99999, 5)],
                           [int(x) for x in rng.integers(2, 99999, 5)], [float(x) for x in rng.exponential(1.0, 5)])
            if not comb.is_tree:
                continue
            seen += 1
            self.assertEqual(T.Comb.from_words(comb.words()), comb)
        self.assertGreater(seen, 50)
        bad = T.Comb(2, (7, 8), ((3, 2, 9),), (4, 5), (7, 8, 9, 10, 11))       # row 3, depth 2: parity
        with self.assertRaises(ValueError):
            bad.check()
        with self.assertRaises(ValueError):
            T.Comb(2, (7, 8), ((3, 1, 9), (5, 1, 9)), (4,), (7, 8, 9, 0, 9)).check()        # the same leaf twice
        again = T.Comb(2, (7, 8), ((3, 1, 7), (4, 2, 8), (5, 1, 7)), (), (7, 8, 7, 8, 7))    # rows of the chain, once more
        again.check()
        self.assertEqual((again.layout(), T.Comb.from_words(again.words())), (((0, 0), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1)), again))
        rows = again.histories([1, 2, 3], 4)
        self.assertEqual((rows[3], rows[4], rows[5]), (rows[1], rows[2], rows[1]))
        for ids, want in (([7, 8, 30, 8, 30, 8], (3, (0, 1, 2), None)), ([7, 9, 0, 9, 0, 9], (2, (0, 1), None)), ([5, 0, 0, 0, 0, 0], (1, (0,), None))):
            self.assertEqual(again.accept(ids), want)       # nobody is ever sent to them

    def test_acceptance_along_the_path(self):
        comb = T.Comb(2, (10, 11), ((3, 3, 30), (4, 2, 21)), (5,), (10, 11, 30, 21, 99))
        # rows: 0 seed, 1 chain 10, 2 chain 11, 3 leaf depth 3 (after 10, 11), 4 leaf depth 2 (after 10), 5 dead
        ids = [10, 11, 30, 40, 50, 60]          # chain fully right, row 2 predicts 30 = leaf at depth 3
        self.assertEqual(comb.accept(ids), (4, (0, 1, 2, 3), (3, 3, 30)))
        ids = [10, 21, 0, 0, 77, 0]             # row 1 predicts 21 (not 11) = the depth-2 leaf in row 4
        self.assertEqual(comb.accept(ids), (3, (0, 1, 4), (4, 2, 21)))
        ids = [10, 12, 0, 0, 0, 0]              # a miss without a matching leaf
        self.assertEqual(comb.accept(ids), (2, (0, 1), None))
        ids = [1, 0, 0, 0, 0, 0]                # EOS first
        self.assertEqual(comb.accept(ids), (1, (0,), None))
        ids = [10, 1, 0, 0, 0, 0]               # EOS at depth 2: no leaf can be EOS
        self.assertEqual(comb.accept(ids), (2, (0, 1), None))

    def test_path_histories(self):
        comb = T.Comb(2, (10, 11), ((3, 3, 30), (4, 2, 21)), (5,), (10, 11, 30, 21, 99))
        h = comb.histories([1, 2, 3, 4, 5], 6)
        self.assertEqual(h[0], [3, 4, 5, 6])
        self.assertEqual(h[1], [4, 5, 6, 10])
        self.assertEqual(h[2], [5, 6, 10, 11])
        self.assertEqual(h[3], [6, 10, 11, 30])     # leaf at depth 3: seed, chain 10, 11, leaf
        self.assertEqual(h[4], [5, 6, 10, 21])      # leaf at depth 2: seed, chain 10, leaf
        self.assertEqual(len(h[5]), 4)

    def test_controls_are_the_linear_controls_of_every_path(self):
        from rapidtt.v41.executor import controls
        comb = T.Comb(2, (10, 11), ((3, 3, 30), (4, 2, 21)), (5,), (10, 11, 30, 21, 99))
        p = 4000
        ctrl = T.controls(p, comb, 0, 1 << 20)
        self.assertEqual(T.check_controls(ctrl, 1 << 20), [p, p+1, p+2, p+3, p+2, p+5])
        self.assertEqual(ctrl[:, 0].tolist(), list(range(p, p+6)))
        self.assertEqual(ctrl[:, 4].tolist(), [0, 0, 0, 0, 2, 0])
        self.assertEqual(ctrl[:, 2].tolist(), [0, 1, 2, 3, 2, 5])
        self.assertEqual(ctrl[:, 3].tolist(), [2, 3, 4, 5, 6, 0])       # only the last row of the slot has none behind it, whatever the tree is
        self.assertFalse(ctrl[:, 5:16].any())
        # every row's phases are those of its logical position in the linear controls
        lin = controls(range(p, p+6), [0]*6, 1 << 20)
        for row, lpos in enumerate([p, p+1, p+2, p+3, p+2, p+5]):
            np.testing.assert_array_equal(ctrl[row, 16:208], lin[lpos-p, 16:208])
        # chain rows are byte-identical to today's controls
        chain = T.chain((10, 11, 12, 13, 14))
        np.testing.assert_array_equal(T.controls(p, chain, 0, 1 << 20), lin)
        broken = ctrl.copy()
        broken[4, 2] = 4
        with self.assertRaises(ValueError):
            T.check_controls(broken, 1 << 20)
        broken = ctrl.copy()
        broken[3, 3] = 0        # two last rows
        with self.assertRaises(ValueError):
            T.check_controls(broken, 1 << 20)
        broken = ctrl.copy()
        broken[4, 4] = 1        # odd hole: the parity rule
        with self.assertRaises(ValueError):
            T.check_controls(broken, 1 << 20)

    def test_relocation_plan(self):
        self.assertEqual({group: len(names) for group, names in T.GROUPS.items()}, {
            'attn.window.0': 43, 'attn.global.20': 1, 'attn.keys.20': 1,        # windows and the draft's rings
            'attn.global.2': 3, 'attn.keys.2': 3, 'attn.partial.2': 3})
        groups, refresh = T.relocation(1005, 1003)          # odd l: pair record + key ring row
        self.assertEqual(groups, [
            (1005 % 160, 1003 % 160, 'attn.window.0'), (1005, 1003, 'attn.global.20'),
            (1005 % 256, 1003 % 256, 'attn.keys.20'), (502, 501, 'attn.global.2'),
            (502 % 256, 501 % 256, 'attn.keys.2')])
        self.assertEqual(refresh, [(20, 1003), (2, 1003), (8, 1003), (14, 1003)])
        groups, refresh = T.relocation(1006, 1002)          # even l: the carry
        self.assertEqual(groups[3:], [((1006//2) % 17, (1002//2) % 17, 'attn.partial.2')])
        self.assertEqual(refresh, [(20, 1002)])
        with self.assertRaises(ValueError):
            T.relocation(1005, 1004)        # odd hole

    def test_a_relocation_moves_the_rows_that_the_state_declares(self):
        from rapidtt.spec import STATE
        for s, l in ((3, 1), (4, 2), (1005, 1003), (1006, 1002), (70005, 70001), (1048575, 1048573)):
            groups, refresh = T.relocation(s, l)
            moved = {name: (src, dst) for src, dst, group in groups for name in T.GROUPS[group]}
            built = {f'attn.tiles.{layer}' for layer, _ in refresh}
            for p in STATE:
                if p.record(l) is None:
                    self.assertNotIn(p.name, moved.keys() | built)
                elif p.paneled:
                    self.assertIn(p.name, built)
                else:
                    self.assertEqual(moved[p.name], (p.row(s), p.row(l)), (p.name, s, l))


# ================================================================================================ host wiring
def oracle(path):
    """A deterministic 'target': the greedy next token after a token path (depends on its last three tokens)."""
    h = int.from_bytes(hashlib_bytes(tuple(path[-3:])), 'little')
    return 2+h % 200


def hashlib_bytes(x):
    import hashlib
    return hashlib.blake2b(repr(x).encode(), digest_size=8).digest()


class FakeModel(Fake):
    """graph_greedy's view of the executor: drafts with runner-ups and builds combs with the real policy; every
    verify row predicts oracle(its PATH) and returns a logits row that encodes that path."""
    def __init__(self, seed, model):
        super().__init__(draft_block=5, tree=True)
        self.rng = np.random.default_rng(seed)
        self.model = model
        self.relocated, self.combs = [], []

    def reserve(self, seqs):
        pass

    def draft_tree(self, pos, token, limit, slot=0):
        path = list(self.seq.tokens)+[token]
        props, runners, margins = [], [], []
        for d in range(5):
            true = oracle(path)
            good = self.rng.random() < 0.6
            t = true if good else int(self.rng.integers(2, 200))
            alt = true if (not good and self.rng.random() < 0.5) else int(self.rng.integers(2, 200))
            if alt == t:
                alt = 2+(alt+1) % 198
            props.append(t)
            runners.append(alt)
            margins.append(float(self.rng.exponential(1.5)))
            path.append(t)
        comb = T.build(self.model, pos, props, runners, margins)
        self.combs.append(comb)
        return props, comb

    def run(self, seqs, chunks, predict, full=False, tree=None):
        seq, chunk = seqs[0], chunks[0]
        start = len(seq.tokens)
        seq.tokens.extend(chunk)
        committed = seq.tokens[:start]
        paths = []
        for r in range(len(chunk)):
            if tree is None:
                paths.append(committed+chunk[:r+1])
            else:
                d = tree.depth(r)
                leaf = next((t for row, dd, t in tree.leaves if row == r), None)
                paths.append(committed+[chunk[0]]+(list(tree.chain[:d-1])+[leaf] if leaf is not None
                                                   else list(chunk[1:r+1])))
        self.last_ids = [oracle(p) for p in paths]
        if full:
            logits = np.zeros((len(chunk), 4), np.float64)
            for r, p in enumerate(paths):
                logits[r] = [len(p), int.from_bytes(hashlib_bytes(tuple(p)), 'little') % 1000003, r, 0]
            return logits

    def relocate(self, s, l, slot=0):
        self.relocated.append((s, l))


class Wiring(unittest.TestCase):
    def test_graph_greedy_with_combs_is_greedy_decoding(self):
        from rapidtt.lookup import graph_greedy
        model = enabled_settings().model
        leaves = trees = accepted_in_place = 0
        for seed in range(12):
            fake = FakeModel(seed, model)
            prompt = [5+seed, 7, 9]
            seq = sequence(prompt[:-1])
            fake.seq = seq
            updates = []
            metrics = SimpleNamespace(update=lambda *a, **k: updates.append(k))
            count = 300
            out = list(graph_greedy(fake, [seq], [prompt[-1]], count, 5, (), metrics, False))
            # the reference: plain greedy decoding of the oracle
            ref, path = [], list(prompt)
            for _ in range(len(out)):
                ref.append(oracle(path))
                path.append(ref[-1])
            got = [tokens[0] for _, tokens, _, _ in out]
            self.assertEqual(got, ref)
            self.assertEqual(seq.tokens, list(prompt)+ref[:-1])
            # every emitted logits row is the verify row of exactly the committed path before its token
            for i, (_, tokens, logits, _) in enumerate(out):
                p = list(prompt)+ref[:i]
                self.assertEqual(logits[0, 0], len(p))
                self.assertEqual(logits[0, 1], int.from_bytes(hashlib_bytes(tuple(p)), 'little') % 1000003)
            trees += sum(c.is_tree for c in fake.combs)
            for s, l in fake.relocated:
                self.assertTrue(0 < s-l <= 4 and (s-l) % 2 == 0)
                leaves += 1
            offset, moved, kept = None, 0, 0
            for u in updates:
                offset = u.get('block_offset', offset)
                if 'tree' in u and u['tree'][2] and offset == 0:
                    moved += u['tree'][3] > 0
                    kept += u['tree'][3] == 0
            self.assertEqual(moved, len(fake.relocated))
            accepted_in_place += kept
        self.assertGreater(trees, 50)
        self.assertGreater(leaves, 10)

    def test_run_stages_path_histories_and_tree_controls(self):
        from rapidtt.v41 import executor
        comb = T.Comb(2, (10, 11), ((3, 3, 30), (4, 2, 21)), (5,), (10, 11, 30, 21, 99))
        staged, sent = {}, []

        class Plan:
            groups, drafted = [SimpleNamespace(g=SimpleNamespace(tp_l1=1), peer=SimpleNamespace(tp_l1=1))], True

            def stage(self, engine, histories, positions, slots):
                staged.update(h=histories, p=positions, rows=engine.tree_rows)

            def execute(self, engine, full):
                return 'ran'
        link = SimpleNamespace(send=lambda *a: sent.append(a), recv=lambda *a: sent[-1][-1], step=0)
        ex = bare(link, SimpleNamespace(get=lambda *a: Plan()))
        class Seq:
            def __init__(self, tokens):
                self.tokens, self.failed = tokens, False
        seq = Seq([1, 2, 3, 4, 5])
        ex.slots[seq] = 0
        self.assertEqual(ex.run([seq], [[6, 10, 11, 30, 21, 99]], True, tree=comb), 'ran')
        self.assertEqual(staged['p'], [5, 6, 7, 8, 9, 10])
        self.assertEqual(staged['h'], comb.histories([1, 2, 3, 4, 5], 6))
        self.assertIs(staged['rows'], comb)
        self.assertIsNone(ex.tree_rows)
        Plan.groups = [SimpleNamespace(g=SimpleNamespace(tp_l1=0), peer=SimpleNamespace(tp_l1=1))]
        seq2 = Seq([1, 2, 3])
        ex.slots[seq2] = 0
        with self.assertRaises(ValueError):
            ex.run([seq2], [[6, 10, 11, 30, 21, 99]], True, tree=comb)

    def test_group_stage_uploads_tree_controls(self):
        from rapidtt.v41 import executor
        comb = T.Comb(2, (10, 11), ((3, 3, 30), (4, 2, 21)), (5,), (10, 11, 30, 21, 99))
        uploads = []
        tt = SimpleNamespace(copy_host_to_device_tensor=lambda host, t: uploads.append((host, t)))
        g = SimpleNamespace(tt=tt, rank=1, ctrl='ctrl')
        group = SimpleNamespace(g=g, embedding=None)            # the other rank has the tokens
        engine = SimpleNamespace(context=1 << 20, tree_rows=comb)
        keep = []
        with mock.patch.object(executor, 'host_u32', lambda tt, data: data):
            executor.Group.stage(group, engine, [[0]]*6, list(range(4000, 4006)), [0]*6, keep)
        np.testing.assert_array_equal(uploads[0][0], T.controls(4000, comb, 0, 1 << 20).view(np.uint32))
        engine.tree_rows = None
        uploads.clear()
        with mock.patch.object(executor, 'host_u32', lambda tt, data: data):
            executor.Group.stage(group, engine, [[0]]*6, list(range(4000, 4006)), [0]*6, keep)
        np.testing.assert_array_equal(uploads[0][0], executor.controls(range(4000, 4006), [0]*6, 1 << 20))


class Commit(unittest.TestCase):
    """draft_tree_commit.Relocator on recorded programs: which planes, rows and control words each card gets."""

    def test_descriptors_rows_and_refreshes(self):
        from rapidtt.v41 import draft_tree_commit
        uploads, ops = [], []

        class Buf:
            def __init__(self, name, page):
                self.name, self.page = name, page
                self.addr = 0x10000+hash(name) % 0xfff0*64

            def buffer_address(self):
                return self.addr

            def buffer_page_size(self):
                return self.page
        pages0 = {f'attn.window.{i}': Buf(f'w{i}', 2048) for i in range(40)}
        pages0.update({'attn.global.20': Buf('g20', 384), 'attn.keys.20': Buf('k20', 512),
                       'attn.tiles.20': Buf('t20', 1088), 'attn.global.2': Buf('g2', 384),
                       'attn.partial.2': Buf('p2', 4096)})
        pages1 = {f'attn.window.{i}': Buf(f'v{i}', 2048) for i in range(40)}
        pages1['attn.global.20'] = Buf('h20', 384)
        draft_pages = {'draft.kv.0': Buf('d0', 2048), 'draft.kv.1': Buf('d1', 2048), 'draft.kv.2': Buf('d2', 2048)}

        class G:
            def __init__(self, storage, card, batch, order):
                self.card, self.tt, self.ops, self.ctrl = card, tt, [], f'ctrl{card}'

            def empty(self, rows, words):
                return f'desc{self.card}.{rows}.{len(ops)}'

            def op(self, name, tensors, args=(), **kw):
                self.ops.append((lambda data, program: ops.append((self.card, name, data, program)),
                                 tensors, (name, tuple(args))))
        tt = SimpleNamespace(copy_host_to_device_tensor=lambda host, t: uploads.append((t, np.array(host))))
        ex = SimpleNamespace(storage=SimpleNamespace(pages=[pages0, pages1]),
                             draft=SimpleNamespace(storage=SimpleNamespace(pages=[draft_pages, {}])))

        def keytiles(g, keys, packed, config):
            g.ops.append((lambda data, program: ops.append((g.card, 'v41_index_keys', data, config)),
                          [keys, packed], 'tiles'))
        with mock.patch.object(draft_tree_commit, 'Graph', G), \
                mock.patch('rapidtt.v41.weight_stream.host_u32', lambda tt, data: data), \
                mock.patch('rapidtt.v41.index_keys.append', keytiles):
            rel = draft_tree_commit.Relocator(ex.storage, ex.draft.storage)
            rel(4005, 4003)                     # odd l
        planes = rel.planes()
        self.assertEqual(len(planes[0, 'attn.window.0']), 43)
        self.assertEqual(len(planes[1, 'attn.window.0']), 40)
        self.assertNotIn((1, 'attn.keys.20'), planes)
        # every v41_fork upload: slots row then the plane records of that card and group
        forks = [u for u in uploads if str(u[0]).startswith('desc')]
        groups, refresh = T.relocation(4005, 4003)
        expect = [(src, dst) for src, dst, group in groups for card in (0, 1) if (card, group) in planes]
        self.assertEqual([tuple(int(x) for x in w[0, :2]) for _, w in forks], expect)
        for _, w in forks:
            self.assertTrue((w[2:, 2:4] == 1).all())
        # the L20 refresh: a private batch-1 control row at the logical position; rank 0's sources absent here
        ctrls = [w for t, w in uploads if str(t).startswith('ctrl')]
        self.assertEqual([int(w[0, 0]) for w in ctrls], [4003])
        self.assertEqual([op[1] for op in ops].count('v41_index_keys'), 1)
        self.assertEqual([op[1] for op in ops].count('v41_fork'), len(expect))

    def test_a_leaf_that_straddles_two_pages(self):
        from rapidtt.v41 import draft_tree_commit
        from rapidtt.paged_kv import PagedKVAllocator
        pool, page = PagedKVAllocator(32, 8), 4096
        pool.adopt_slot(5, [18, 7])
        rel, moved = draft_tree_commit.Relocator(SimpleNamespace(slots=8, paged_kv=pool)), {}
        rel.forks, rel.tiles = {(0, group): None for group in T.GROUPS}, {}
        rel._fork_strides = {(0, group): 160 if group == 'attn.window.0' else 256 for group in T.GROUPS}
        rel._upload_fork = lambda key, src, dst: moved.update({key[1]: (src, dst)})
        rel._run_card_ops = rel._capture_card = lambda *args: None
        rel(page+1, page-1, slot=5)                 # the leaf is in logical page 1, its position in page 0
        self.assertEqual(moved, {
            'attn.window.0': (5*160 + (page+1) % 160, 5*160 + (page-1) % 160),
            'attn.global.20': (7*page + 1, 18*page + page-1), 'attn.keys.20': (5*256 + 1, 5*256 + 255),
            'attn.global.2': (7*(page//2), 18*(page//2) + page//2-1), 'attn.keys.2': (5*256, 5*256 + 255)})


class Messages(unittest.TestCase):
    def page(self, props, pairs):
        out = np.zeros((1+4*5)*32, np.uint32)
        out[:5] = props
        for j in range(5):
            for k, (score, ident) in enumerate(pairs[j]):
                f = np.array([score], np.float32).view(np.uint32)[0] if isinstance(score, float) else score
                out[32*(1+4*j+k):32*(1+4*j+k)+32:2] = f
                out[32*(1+4*j+k)+1:32*(1+4*j+k)+32:2] = ident
        return out

    def test_parse_pairs_merge_rules(self):
        props = [100, 200, 300, 400, 500]
        pairs = [[(3.0, 100), (1.0, 70000), (2.5, 7), (2.5, 70001)],      # runner on card 0 (tie -> lower ID)
                 [(1.0, 9), (4.0, 200), (0.5, 9), (3.5, 70002)],          # runner on card 1
                 [(2.0, 300), (2.0, 70003), (1.0, 4), (1.0, 70003)],      # both ties -> lower IDs (300, 4)
                 [(5.0, 400), (1.0, 70004), (0x7f800000, 5), (1.0, 6)],   # poison runner: no leaf
                 [(5.0, 501), (1.0, 70005), (4.0, 3), (1.0, 6)]]          # winner disagrees: no leaf
        p, runners, margins = T.parse_pairs(self.page(props, pairs))
        self.assertEqual(p, props)
        self.assertEqual(runners, [7, 70002, 4, -1, -1])
        self.assertEqual(margins[:3], [0.5, 0.5, 1.0])
        self.assertTrue(math.isnan(margins[3]) and math.isnan(margins[4]))

    def test_draft_tree_same_layout_from_local_pages(self):
        from rapidtt.v41 import executor
        from tests.fake_engine import bare
        props = [100, 200, 300, 400, 500]
        pairs = [[(3.0, 100), (1.0, 70000), (2.9, 7), (1.0, 70001)]]*1+[[(3.0, t), (1.0, 70000+t), (2.95, 7+t),
                                                                          (1.0, 70001+t)] for t in props[1:]]
        page = self.page(props, pairs)
        with mock.patch.object(T, 'settings', enabled_settings):
            r1, r0 = (bare(SimpleNamespace(rank=i), None, dspark=True) for i in (1, 0))
            r0.tree = r1.tree = True
            r1.draft = SimpleNamespace(propose=lambda pos, token: page.astype('<i4'))
            r0.draft_words = SimpleNamespace(read=lambda: page.astype('<i4').reshape(1, -1))
            ids1, comb1 = r1.draft_tree(3000, 9, 5)
            ids0, comb0 = r0.draft_tree(3000, 9, 5)
        self.assertEqual(ids1, props)
        self.assertEqual((ids0, comb0), (ids1, comb1))
        self.assertTrue(comb1.is_tree)        # margins 0.05..0.1: weak chain heads, runner-up leaves win
        # Without trees: five IDs.
        r = SimpleNamespace(tree=False, draft_proposal=lambda pos, token, limit: [1, 2, 3])
        self.assertEqual(executor.Executor.draft_tree(r, 3000, 9, 5), ([1, 2, 3], None))

    def test_deferred_verify_emits_the_leaf_row(self):
        from rapidtt import lookup
        model = enabled_settings().model

        class Ticket:
            def __init__(self, logits):
                self.logits = logits

        class Verify:
            def is_ticket(self, v):
                return isinstance(v, Ticket)

            def take(self, t):
                return t.logits
        fake = FakeModel(3, model)
        run = fake.run
        fake.run = lambda *a, **k: Ticket(run(*a, **k))
        fake.link = SimpleNamespace(rank=1, sent=0, received=0)
        fake.defer_logits = Verify
        prompt = [8, 7, 9]
        seq = sequence(prompt[:-1])
        fake.seq = seq
        out = list(lookup.graph_greedy(fake, [seq], [prompt[-1]], 200, 5, (), None, False))
        path = list(prompt)
        for _, tokens, logits, _ in out:
            self.assertEqual(logits[0, 0], len(path))
            self.assertEqual(logits[0, 1], int.from_bytes(hashlib_bytes(tuple(path)), 'little') % 1000003)
            self.assertEqual(tokens[0], oracle(path))
            path.append(tokens[0])
        self.assertTrue(fake.relocated)


# ================================================================================================ index gate
import shutil
import subprocess
import tempfile
from collections import Counter


def comb_layouts():
    """Every valid B6 parity comb (draft_tree.Comb.check accepts it), and the plain chain."""
    out = [T.chain((11, 12, 13, 14, 15))]
    for k in range(5):
        rows = list(range(k+1, 6))

        def assign(i, used, leaves, dead):
            if i == len(rows):
                if leaves:
                    yield tuple(leaves), tuple(dead)
                return
            r = rows[i]
            yield from assign(i+1, used, leaves, dead+[r])
            for d in range(1, k+2):
                if (r-d) % 2 == 0 and d not in used:
                    yield from assign(i+1, used | {d}, leaves+[(r, d, 60000+r)], dead)
        for leaves, dead in assign(0, frozenset(), [], []):
            tokens = [11+i for i in range(k)]+[0]*(5-k)
            for r in rows:
                tokens[r-1] = next((t for rr, _, t in leaves if rr == r), 70000+r)
            comb = T.Comb(k, tuple(11+i for i in range(k)), leaves, dead, tuple(tokens))
            comb.check()
            out.append(comb)
    return out


class IndexGate(unittest.TestCase):
    """v41_index_gate.hpp with the controls of the production graphs (tests/earlydsa.cpp runs the gate as the kernels of the
    two products do, and the reader, writer and compute of v41_index_query_io (rotation) with every worker's real runtime
    arguments; it asserts the decision each pushes and that a skipped program starts no work while a live one starts
    the full projection on every active worker). A validated comb tail gets exactly the
    linear chain's decision at the same storage positions: the fast path only skips work when every row, storage
    and logical, is below the threshold."""

    LAYERS = ((2, 1025), (20, 512), (24, 512))
    # block starts below, at and past both thresholds, the requested positions and the 1M end
    STARTS = (0, 1, 100, 300, 506, 507, 508, 512, 513, 600, 1000, 1019, 1020, 1021, 1024, 1025, 2043, 2048, 20000,
              262139, (1 << 20)-6)

    @classmethod
    def setUpClass(cls):
        from tests import test_v41_index_gate as E
        cls.source = Path(E.__file__).with_name('earlydsa.cpp')
        cls.tmp = Path(tempfile.mkdtemp(prefix='tree-gate-'))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        for header in ('api/dataflow/dataflow_api', 'api/compute/common', 'api/compute/compute_kernel_hw_startup',
                       'api/compute/tile_move_copy', 'api/compute/eltwise_binary_sfpu',
                       'api/compute/reconfig_data_format', 'internal/firmware_common'):
            path = cls.tmp/(header+'.h')
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        cls.ops, cls.bins = {}, {}
        for layer, first in cls.LAYERS:
            g = E.graph(layer, 6)
            entries = []
            for _, _, op in E.guarded(g):
                reader, writer, compute = op.kernels
                args = []
                for x, col in reader.runtime_args.items():
                    for y, row in col.items():
                        assert row == writer.runtime_args[x][y]
                        for rt in (row, compute.runtime_args[x][y]):
                            args.append(rt+[0]*(16-len(rt)))
                args = args or [[0]*16]*2                   # v41_sfpu_rows_io has none: all of its cores have the same
                flags = tuple((k, v) for k, v in reader.defines
                              if k.startswith(('RAPIDTT_VECTOR_', 'RAPIDTT_INDEX_', 'RAPIDTT_DSA_Q_')))
                assert int(dict(flags)['RAPIDTT_INDEX_FIRST']) == first
                entries.append((flags, np.array(args, 'I'), g.ctrl.buffer_address()))
            assert [dict(f).get('RAPIDTT_DSA_Q_HEADS') is not None for f, _, _ in entries] == [False, False, True]
            cls.ops[layer] = entries

    def binary(self, flags, kernels):
        key = (flags, str(kernels))
        if key not in self.bins:
            exe = self.tmp/f'earlydsa{len(self.bins)}'
            subprocess.run(['c++', '-std=c++20', '-O2', '-no-pie', '-fpermissive', '-I', self.tmp, '-I', kernels,
                            *(f'-D{k}={v}' for k, v in flags), self.source, '-o', exe], check=True)
            self.bins[key] = exe
        return self.bins[key]

    def run_cases(self, layer, cases, kernels):
        """cases [(ctrl [6, 256] u32, expected decision)] through the three gated programs: their exit codes."""
        codes = []
        for flags, args, edge in self.ops[layer]:
            data = bytearray()
            for ctrl, expected in cases:
                data.extend(np.array([len(args)//2, len(ctrl), expected, edge], 'I').tobytes())
                data.extend(np.ascontiguousarray(ctrl, np.uint32).tobytes())
                data.extend(args.tobytes())
            codes.append(subprocess.run([self.binary(flags, kernels)], input=bytes(data),
                                        capture_output=True).returncode)
        return codes

    def test_comb_tails_get_the_linear_chains_decision_on_the_real_kernels(self):
        from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
        from rapidtt.v41.executor import controls as linear
        from rapidtt.kernel_files import KERNELS
        layouts = comb_layouts()
        self.assertGreater(sum(c.is_tree for c in layouts), 20)
        tails = Counter()
        for layer, first in self.LAYERS:
            cases, seen = [], set()
            for p in self.STARTS:
                lin = linear(range(p, p+6), [0]*6, LONG_CONTEXT)
                chain_live = any(r.selection for r in plan(layer, 6).rows(lin))
                self.assertEqual(chain_live, p+5 >= first, (layer, p))
                cases.append((lin, int(chain_live)))
                for comb in layouts:
                    ctrl = T.controls(p, comb, 0, LONG_CONTEXT)
                    lpos = T.check_controls(ctrl, LONG_CONTEXT)
                    # a block with any logical position at or past the threshold is never skipped
                    self.assertTrue(chain_live or max(lpos) < first, (layer, p))
                    key = (p, ctrl[5, :16].tobytes())      # the gate reads these 64 bytes, nothing else
                    if key not in seen:
                        seen.add(key)
                        tails[layer, int(ctrl[5, 2]), int(ctrl[5, 4]), chain_live] += 1
                        cases.append((ctrl, int(chain_live)))
            self.assertEqual(self.run_cases(layer, cases, KERNELS), [0, 0, 0], layer)
            live = sum(c[1] for c in cases)
            print(f'index gate L{layer} (first {first}): {len(layouts)} layouts x {len(self.STARTS)} starts validated; '
                  f'{len(cases)} distinct tails: {live} live, '
                  f'{len(cases)-live} fast path', flush=True)
        for layer, _ in self.LAYERS:
            for link, hole in ((5, 0), (3, 2), (1, 4)):
                for live in (False, True):
                    self.assertGreater(tails[layer, link, hole, live], 0, (layer, link, hole, live))

    def test_the_check_tells_the_fast_path_from_the_full_projections(self):
        # Both tails of a leaf take the fast path here. All three programs notice the wrong expectation.
        from rapidtt.kernel_files import KERNELS
        tails = {}
        for comb in comb_layouts():
            tails.setdefault(comb.layout()[5], comb)
        self.assertEqual(sorted(tails), [(1, 1), (3, 3), (5, 5)])
        for layer, _ in self.LAYERS:
            for shape in ((1, 1), (3, 3)):
                ctrl = T.controls(300, tails[shape], 0, 1 << 20)
                self.assertEqual(self.run_cases(layer, [(ctrl, 0)], KERNELS), [0, 0, 0], (layer, shape))
                self.assertNotIn(0, self.run_cases(layer, [(ctrl, 1)], KERNELS), (layer, shape))

    def test_malformed_tails_never_take_the_fast_path(self):
        from rapidtt.kernel_files import KERNELS
        base = T.controls(300, T.chain((11, 12, 13, 14, 15)), 0, 1 << 20)
        cases = []
        for link, hole in ((2, 2), (5, 2), (1, 2), (3, 4), (4, 1), (2, 3), (0, 5), (0, 4), (1, 6), (5, 1),
                           (0xffffffff, 6), (0xfffffffd, 8)):
            ctrl = base.copy()
            ctrl[5, 2], ctrl[5, 4] = link, hole
            cases.append((ctrl, 1))
        for word, value in ((1, 1), (3, 6)):          # a slot or a next link on an otherwise valid leaf tail
            ctrl = base.copy()
            ctrl[5, 2], ctrl[5, 4], ctrl[5, word] = 1, 4, value
            cases.append((ctrl, 1))
        valid = base.copy()
        valid[5, 2], valid[5, 4] = 1, 4
        cases.append((valid, 0))
        for layer, _ in self.LAYERS:
            self.assertEqual(self.run_cases(layer, cases, KERNELS), [0, 0, 0], layer)


# ================================================================================================ teardown hygiene
class Teardown(unittest.TestCase):
    """At the end nothing keeps the engine alive: gc_quiet has frozen its objects, so a cycle between Executor and Relocator would never go,
    and with it the handles of the submeshes, whose last close stops the fabric routers of TT-Metal. There is no such cycle, close() takes
    the freeze back, and Blackhole.close() closes every submesh itself."""

    def stand_in(self):
        """An Executor's attributes as Executor.relocator() and Executor.close() read them."""
        from rapidtt.v41 import executor

        class Engine:
            relocator = executor.Executor.relocator
            close = executor.Executor.close
            _relocator = None
        ex = Engine()
        ex.storage = SimpleNamespace(pages=[{}, {}], close=mock.Mock())
        ex.draft = None
        return ex

    def test_the_relocator_keeps_no_engine_alive_under_gc_freeze(self):
        import gc
        import weakref
        ex = self.stand_in()
        rel = ex.relocator()
        self.assertIs(ex.relocator(), rel)
        ref = weakref.ref(ex)
        gc.collect()
        gc.freeze()                       # gc_quiet.captured() after every plan capture
        try:
            del ex
            self.assertIsNone(ref())      # refcounting alone frees it: nothing it owns points back
        finally:
            gc.unfreeze()
        # The check sees a cycle: with a reference back to the executor the engine stays.
        ex = self.stand_in()
        ex._relocator = SimpleNamespace(ex=ex)
        ref = weakref.ref(ex)
        gc.collect()
        gc.freeze()
        try:
            del ex
            gc.collect()
            self.assertIsNotNone(ref())
        finally:
            gc.unfreeze()
        gc.collect()
        self.assertIsNone(ref())          # unfrozen, the cycle is collected

    def test_close_releases_the_relocator_then_undoes_the_freeze_even_if_the_storage_fails(self):
        import gc
        from rapidtt.v41 import executor
        ex = self.stand_in()
        order = []
        rel = ex.relocator()
        rel.close = lambda: order.append('relocator')
        ex.storage.close = lambda: (order.append('storage'), 1/0)
        ex.device = SimpleNamespace(close=lambda: order.append('device'))
        for name in ('engram', 'prefetched'):
            setattr(ex, name, None)
        ex.plans, ex.images = (SimpleNamespace(close=lambda name=name: order.append(name)) for name in ('plans', 'images'))
        ex.edges = SimpleNamespace(close=lambda: None)
        ex.embedding = SimpleNamespace(cache_clear=lambda: None)
        ex.draft_words = SimpleNamespace(close=lambda: order.append('words'))      # what the rank without the draft model has of it
        with mock.patch.object(executor.gc_quiet, 'close', side_effect=lambda: order.append('unfreeze')):
            with self.assertRaises(ZeroDivisionError):
                ex.close()
        self.assertEqual(order, ['plans', 'words', 'images', 'relocator', 'storage', 'unfreeze'])     # run.engine() closes the device
        self.assertEqual((ex._relocator, ex.images, ex.draft_words), (None, None, None))
        # and the real gc_quiet.close() leaves nothing frozen
        gc.freeze()
        executor.gc_quiet.close()
        self.assertEqual(gc.get_freeze_count(), 0)

    def blackhole(self, subs, listed, fail=()):
        from rapidtt.v41.card_mesh import Blackhole
        bh = object.__new__(Blackhole)
        calls = []

        def close_mesh_device(handle):
            calls.append(handle)
            if handle in fail:
                raise RuntimeError(f'close {handle}')
        bh.tt = SimpleNamespace(close_mesh_device=close_mesh_device)
        bh.mesh = SimpleNamespace(get_submeshes=lambda: list(listed), name='parent')
        bh.constants, bh.expert_mailboxes, bh.cards = {}, [None, None], list(subs)
        return bh, calls

    def test_blackhole_close_closes_every_submesh_after_the_parent(self):
        import contextlib
        import io
        bh, calls = self.blackhole(['c0', 'c1'], ['c0', 'c1', 'c9'])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            bh.close(lambda: None)
        self.assertEqual(calls, [bh.mesh, 'c0', 'c1', 'c9'])      # parent first, then each submesh exactly once
        self.assertEqual(bh.cards, [])
        self.assertIn('blackhole devices-closed submeshes=3 errors=0', err.getvalue())
        # one failing submesh close never skips the others; a failing parent close still closes the submeshes
        bh, calls = self.blackhole(['c0', 'c1'], ['c0', 'c1'], fail=('c0',))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            bh.close(lambda: None)
        self.assertEqual(calls[1:], ['c0', 'c1'])
        self.assertIn('submeshes=1 errors=1', err.getvalue())
        bh, calls = self.blackhole(['c0', 'c1'], ['c0', 'c1'])
        bh.mesh.fail = True
        parent = bh.mesh

        def close_mesh_device(handle):
            calls.append(handle)
            if handle is parent:
                raise RuntimeError('parent')
        bh.tt.close_mesh_device = close_mesh_device
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError):
            bh.close(lambda: None)
        self.assertEqual(calls, [parent, 'c0', 'c1'])
