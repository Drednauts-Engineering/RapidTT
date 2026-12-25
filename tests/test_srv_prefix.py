"""A turn that finds its beginning in the cache gives the same bits as one that reads all of its prompt.

Two real ranks (`Link` over a socketpair) run the real `Driver`, `Executor.prefill` and `draft_proposal`, `lookup.graph_greedy` and the
verifier for sampled tokens over a `ToyExecutor`. It keeps every state that depends on the position (windows of 160 rows, carries of 17
pairs, a ring of 256 index keys with tiles of 32, the ring of 160 rows of the draft model) at the places of the cards, and hashes everything
that a row reads. Any stale or misplaced read of a ring would change all later tokens, logits and state."""
import unittest

import numpy as np

from rapidtt.prefix_cache import REWIND_LIMIT, Resident, common_prefix
from rapidtt.v41.toy import KEY_RING, WINDOW, WINDOW_RING
from tests.srv_ranks import Ranks

SAMPLED = {'temperature': 0.9, 'top_p': 0.95, 'seed': 1214, 'logprobs': True, 'top_logprobs': 3}


def prompt(n, seed=0):
    rng = np.random.default_rng(seed)
    return [0] + rng.integers(100, 120000, n - 1).tolist()


def state_view(ranks, rank, length):
    """Every position-indexed value a request at ``length`` may read, per rank."""
    snap = ranks.r[rank].model.snapshot()
    view = {}
    lo = max(0, length - WINDOW)
    rows = np.arange(lo, length) % WINDOW_RING
    for name, arr in snap.items():
        if name.startswith('window') or name == 'draft':
            view[name] = arr[rows].copy()
        elif name.startswith(('values', 'tiles')):
            src = int(name.split('.')[1])
            visible = length // 2 if src == 1 else length
            view[name] = arr[:visible].copy()
        elif name.startswith('ring'):
            src = int(name.split('.')[1])
            visible = length // 2 if src == 1 else length
            keys = np.arange(max(0, visible - KEY_RING + 32), visible)
            view[name] = arr[keys % KEY_RING].copy()
    return view


def same_state(test, a, b, rank_a, rank_b, length):
    va, vb = state_view(a, rank_a, length), state_view(b, rank_b, length)
    test.assertEqual(sorted(va), sorted(vb))
    for k in va:
        np.testing.assert_array_equal(va[k], vb[k], err_msg=k)


class Plan(unittest.TestCase):
    def test_decisions(self):
        r = Resident()
        self.assertEqual(r.plan([0, 1, 2]), (0, 'empty'))
        r.tokens, r.hw = [0, 5, 6, 7, 8], 7
        self.assertEqual(r.plan([0, 5, 6, 7, 8, 9, 10]), (5, 'extend'))
        self.assertEqual(r.plan([0, 5, 6, 7, 8, 9]), (5, 'hit'))
        self.assertEqual(r.plan([0, 5, 6, 1, 1]), (3, 'rewind'))
        self.assertEqual(r.plan([9, 9, 9]), (0, 'miss'))
        self.assertEqual(r.plan([0, 5, 6, 7, 8, 9, 10], enabled=False), (0, 'disabled'))
        r.tokens, r.hw = list(range(100)), 105
        self.assertEqual(r.plan(list(range(73)) + [7, 7])[1], 'rewind')        # hw - P = 32
        self.assertEqual(r.plan(list(range(72)) + [7, 7]), (0, 'unsafe'))       # hw - P = 33
        self.assertEqual(REWIND_LIMIT, 32)
        with self.assertRaises(ValueError):
            Resident(limit=33)
        self.assertEqual(common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(common_prefix([], [1]), 0)


class Exact(unittest.TestCase):
    def turn(self, ranks, rid, ids, mode, max_tokens):
        sampling = SAMPLED if mode == 'sample' else None
        done, toks = ranks.generate(rid, ids, max_tokens, mode, sampling)
        self.assertEqual(done['ev'], 'done', done)
        return done, toks, ranks.logprobs(rid)

    def check(self, pf, mode, follow):
        """Turn 1, then turn 2 = follow(turn-1 prompt, generated, resident, hw); compare with a fresh turn 2."""
        x1 = prompt(301, seed=pf)
        cached = Ranks(ngram_ahead=pf)
        fresh = Ranks(ngram_ahead=pf)
        try:
            d1, g1, _ = self.turn(cached, 't1', x1, mode, 60)
            res, hw = cached.resident(1)
            self.assertEqual(cached.resident(0), (res, hw))
            x2 = follow(x1, g1, res, hw)
            d2, g2, lp2 = self.turn(cached, 't2', x2, mode, 48)
            df, gf, lpf = self.turn(fresh, 'f2', x2, mode, 48)
            self.assertGreater(d2['cached'], 0, d2)
            self.assertEqual(df['cached'], 0)
            self.assertEqual(g2, gf)
            self.assertEqual(lp2, lpf)
            self.assertEqual((d2['n'], d2['finish'], d2['proposed'], d2['accepted']),
                             (df['n'], df['finish'], df['proposed'], df['accepted']))
            self.assertEqual(cached.resident(0)[0], fresh.resident(0)[0])
            length = len(cached.resident(1)[0])
            for rank in (0, 1):
                same_state(self, cached, fresh, rank, rank, length)
            return d2
        finally:
            cached.close()
            fresh.close()

    def test_append_greedy_and_sampled(self):
        for pf in (0, 32):
            for mode in ('greedy', 'sample'):
                with self.subTest(pf=pf, mode=mode):
                    d2 = self.check(pf, mode, lambda x1, g1, res, hw: x1 + g1 + [128803, 4242, 77, 128804, 128821])
                    self.assertIn(d2['reason'], ('extend', 'rewind'))

    def test_rewind_within_the_ring_bound(self):
        def follow(x1, g1, res, hw):
            keep = hw - 25                          # rewind 25 <= 32 positions behind the high-water mark
            return res[:keep] + [555, 556, 557]
        for mode in ('greedy', 'sample'):
            with self.subTest(mode=mode):
                d2 = self.check(32, mode, follow)
                self.assertEqual(d2['reason'], 'rewind')

    def test_rewind_at_exactly_the_bound(self):
        d2 = self.check(0, 'greedy', lambda x1, g1, res, hw: res[:hw - REWIND_LIMIT] + [9, 9])
        self.assertEqual(d2['reason'], 'rewind')

    def test_full_hit_regenerates_identically(self):
        d2 = self.check(32, 'sample', lambda x1, g1, res, hw: x1)
        # The 60 generated tokens moved hw far beyond the prompt: no ring-safe reuse, a full exact reset.
        self.assertIsNotNone(d2)

    def test_beyond_the_bound_falls_back_to_a_full_reset(self):
        ranks = Ranks(ngram_ahead=32)
        try:
            x1 = prompt(301, 3)
            ranks.generate('a', x1, 60)
            res, hw = ranks.resident(1)
            done, _ = ranks.generate('b', res[:hw - REWIND_LIMIT - 1] + [1, 2], 8)
            self.assertEqual((done['cached'], done['reason']), (0, 'unsafe'))
        finally:
            ranks.close()

    def test_unsafe_rewind_is_detected_by_the_model(self):
        """Negative control: bypass the bound and the outputs/state diverge from a fresh run."""
        cached, fresh = Ranks(ngram_ahead=0), Ranks(ngram_ahead=0)
        try:
            x1 = prompt(301, 4)
            cached.generate('a', x1, 120)
            res, hw = cached.resident(1)
            for r in cached.r:
                r.driver.resident.limit = 10 ** 6
            x2 = res[:hw - 100] + [4, 5, 6]
            d2, g2 = cached.generate('b', x2, 40)
            df, gf = fresh.generate('f', x2, 40)
            self.assertEqual(d2['reason'], 'rewind')
            length = len(cached.resident(1)[0])
            differs = g2 != gf
            try:
                same_state(self, cached, fresh, 1, 1, length)
            except AssertionError:
                differs = True
            self.assertTrue(differs, 'a stale-ring rewind must be visible to the toy model')
        finally:
            cached.close()
            fresh.close()

    def test_cached_prefill_runs_on_the_fresh_chunk_grid(self):
        ranks = Ranks(ngram_ahead=32)
        try:
            x1 = prompt(200, 6)
            ranks.generate('a', x1, 20)
            res, hw = ranks.resident(0)
            before = len(ranks.r[0].model.runs)
            x2 = res + list(range(300, 470))
            done, _ = ranks.generate('b', x2, 4)
            self.assertEqual(done['reason'], 'extend')
            full = [pos[0] for pos, predict, _ in ranks.r[0].model.runs[before:] if len(pos) == 8 and not predict]
            self.assertGreater(len(full), 8)
            self.assertTrue(all(p % 8 == 0 for p in full), full)         # a fresh prompt has its B8 steps there
        finally:
            ranks.close()


if __name__ == '__main__':
    unittest.main()
