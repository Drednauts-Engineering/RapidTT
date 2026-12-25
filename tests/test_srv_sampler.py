"""The sampler of the server: exact sampling for any draft, options, seeds and logprobs, and the same draws as in NumPy."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import host_sampler
from rapidtt.host_sampler import EOS, VOCAB, HostSampler, SamplingParams
from tests import sampler_reference
from tests.sampler_reference import NUCLEUS_FIRST, Reference, largest


def rows(*logits):
    out = np.full((len(logits), VOCAB), -30.0, np.float32)
    for i, row in enumerate(logits):
        for tok, v in row.items():
            out[i, tok] = v
    return out


class Sampling(unittest.TestCase):
    def test_speculative_sampling_is_exact_for_any_draft(self):
        block = rows(*[{3: 2.0, 4: 1.5, 5: 0.5, 6: 0.0, 7: -1.0}]*2)
        s = Reference(SamplingParams(temperature=0.8, top_p=0.95))
        p = np.zeros(VOCAB)
        cand, p[cand] = s.distribution(s.process(block[0]))
        support, n = p > 0, 6000
        for draft in (3, 5, 7, 20):           # likely, unlikely, outside top_p, never sampled
            s = HostSampler(SamplingParams(temperature=0.8, top_p=0.95, seed=123 + draft))
            counts = np.bincount([s.speculate(block, [draft])[0][0] for _ in range(n)], minlength=VOCAB)
            # chi-square goodness of fit over the support (df <= 4); 99.9% critical value 18.47
            chi = float(np.sum((counts[support] - n * p[support]) ** 2 / (n * p[support])))
            self.assertLess(chi, 18.47, (draft, counts[support], n * p[support]))
            self.assertEqual(counts[~support].sum(), 0, draft)

    def test_acceptance_probability_and_bonus_token(self):
        block = rows(*[{3: 1.0, 4: 1.0}]*3)
        s = HostSampler(SamplingParams(temperature=1.0, seed=7))
        accepted = 0
        for _ in range(4000):
            outs, _ = s.speculate(block, [3, 4])
            self.assertIn(len(outs), (1, 2, 3))
            accepted += len(outs) - 1
            if len(outs) == 3:
                self.assertEqual(outs[:2], [3, 4])
        # P(accept d1) = 0.5, P(accept d2 | d1) = 0.5 -> E[accepted] = 0.5 + 0.25
        self.assertAlmostEqual(accepted / 4000, 0.75, delta=0.05)

    def test_greedy_is_the_device_verifier(self):
        s = HostSampler(SamplingParams(temperature=0))
        r = rows({3: 1.0, 4: 2.0}, {9: 5.0}, {10: 1.0})
        self.assertEqual(s.speculate(r, [4, 9])[0], [4, 9, 10])
        self.assertEqual(s.speculate(r, [3, 9])[0], [4])
        self.assertTrue(SamplingParams(temperature=0).device_greedy)
        self.assertFalse(SamplingParams(temperature=0, repetition_penalty=1.1).device_greedy)
        self.assertFalse(SamplingParams(temperature=0, logprobs=True).device_greedy)
        self.assertFalse(SamplingParams(temperature=0.5).device_greedy)

    def test_eos_ends_the_block_unless_ignored(self):
        r = rows({EOS: 9.0}, {4: 9.0})
        self.assertEqual(HostSampler(SamplingParams(temperature=0)).speculate(r, [EOS])[0], [EOS])
        self.assertEqual(HostSampler(SamplingParams(temperature=0, ignore_eos=True)).speculate(r, [EOS])[0], [EOS, 4])
        s = HostSampler(SamplingParams(temperature=0, min_tokens=2))
        self.assertEqual(s.speculate(rows({EOS: 9.0, 5: 1.0}), [])[0], [5])

    def test_images_in_the_prompt_are_no_tokens_to_repeat(self):
        r, penalty = rows({3: 2.0, 4: 1.9}), SamplingParams(temperature=0, repetition_penalty=1.5)
        for prompt, token in ([5], 3), ([3, 5], 4), ([3, VOCAB, VOCAB+1, 5], 4):
            self.assertEqual(HostSampler(penalty, prompt).speculate(r, [])[0], [token])

    def test_seed_reproducibility(self):
        block = rows(*[{3: 1.0, 4: 0.9, 5: 0.8, 6: 0.7}]*2)
        draw = lambda seed: tuple(HostSampler(SamplingParams(seed=seed)).speculate(block, [5])[0])   # noqa: E731
        self.assertEqual(len({draw(42) for _ in range(5)}), 1)
        self.assertGreater(len({draw(k) for k in range(40)}), 1)

    def test_logprobs_are_raw_log_softmax(self):
        r = rows({3: 2.0, 4: 1.0, 5: 1.0})
        x = r[0].astype(np.float64)
        lse = math.log(np.exp(x - x.max()).sum()) + x.max()
        s = HostSampler(SamplingParams(temperature=0, logprobs=True, top_logprobs=3, logit_bias={4: 9.}))
        (tok,), ((same, lp, top),) = s.speculate(r, [])
        self.assertEqual((tok, same), (4, 4))
        self.assertAlmostEqual(lp, 1.0 - lse, places=6)
        self.assertEqual([t for t, _ in top], [3, 4, 5])          # ties ordered by token ID
        outs, lps = s.speculate(rows({3: 20.0}, {4: 20.0}), [3])
        self.assertEqual([e[0] for e in lps], outs)

    def test_validation(self):
        for bad in (dict(temperature=-1), dict(top_p=0), dict(top_k=-2), dict(min_p=2), dict(top_logprobs=21),
                    dict(logit_bias={-1: 1.0}), dict(logit_bias={3: 200.0}), dict(seed=1.5)):
            with self.assertRaises(ValueError, msg=bad):
                SamplingParams(**bad).validate()
        p = SamplingParams(temperature=0.3, top_k=5, logit_bias={7: -2.0}, stop_token_ids=(9,), seed=3).validate()
        self.assertEqual(SamplingParams.from_wire(p.to_wire()), p)

    def test_wrong_rows_and_another_vocabulary(self):
        bad = np.zeros((1, VOCAB), np.float32)
        bad[0, 3] = np.nan
        for cls in (HostSampler, Reference):
            with self.assertRaisesRegex(FloatingPointError, 'nonfinite logits'):
                cls(SamplingParams(seed=3)).speculate(bad, [])
        with self.assertRaisesRegex(ValueError, 'one logits row per verified input'):
            HostSampler(SamplingParams()).speculate(np.zeros((1, 7), np.float32), [])
        host_sampler.library.cache_clear()
        self.addCleanup(host_sampler.library.cache_clear)
        for vocab in 129281, 1 << 19:
            with patch.object(host_sampler, 'VOCAB', vocab), self.assertRaisesRegex(ValueError, f'has {vocab} tokens'):
                host_sampler.library()


PARAMS = [
    dict(temperature=1.0),
    dict(temperature=0.7),
    dict(temperature=1.6),
    dict(temperature=0.7, top_p=0.95),
    dict(temperature=1.0, top_p=0.5),
    dict(temperature=1.3, top_p=0.999),
    dict(temperature=1.0, top_k=40),
    dict(temperature=0.9, top_k=7, top_p=0.8),
    dict(temperature=0.6, min_p=0.05),
    dict(temperature=0.6, top_p=0.9, min_p=0.02),
    dict(temperature=0.8, repetition_penalty=1.2, presence_penalty=0.5, frequency_penalty=0.3),
    dict(temperature=1.0, logit_bias={5: 8.0, 9: -100.0, 300: 3.5}),
    dict(temperature=1.0, min_tokens=3, stop_token_ids=(7, 11)),
    dict(temperature=0.7, ignore_eos=True),
    dict(temperature=1.0, logprobs=True, top_logprobs=5),
    dict(temperature=0.8, top_p=0.95, logprobs=True, top_logprobs=20),
    dict(temperature=0, logprobs=True, top_logprobs=3),
    dict(temperature=0.5, top_k=1),
    dict(temperature=1e-300),
]


def logits(rng, kind, n=6, vocab=VOCAB):
    x = rng.standard_normal((n, vocab))
    if kind == 'peaked':
        x *= 2.0
        x[np.arange(n), rng.integers(0, vocab, n)] += rng.uniform(4, 14, n)
    elif kind == 'flat':
        x *= 0.05
    elif kind == 'ties':
        # Many equal values, including at the top and nucleus boundaries.
        x = np.round(x * 2.0) / 2.0
        x[:, :3] = x.max(axis=1, keepdims=True)
    else:
        x *= 3.0
    return x.astype(np.float32)


class SameDraws(unittest.TestCase):
    """native/sampler.cpp and NumPy take the same numbers from the generator and commit the same tokens."""
    def same(self, block, drafts, prompt=(), direct=False, blocks=1, **params):
        a, b = (cls(SamplingParams(**params).validate(), prompt) for cls in (HostSampler, Reference))
        for _ in range(blocks):                     # from the second on, penalties and min_tokens see the first
            (ids, lps), (want, entries) = (s.speculate(block, drafts, direct_draw=direct) for s in (a, b))
            self.assertEqual(ids, want)
            self.assertEqual(lps is None, entries is None)
            for (_, lp, top), (_, x, best) in zip(lps or (), entries or (), strict=True):
                self.assertEqual([i for i, _ in top], [i for i, _ in best])
                np.testing.assert_allclose([lp, *(v for _, v in top)], [x, *(v for _, v in best)], rtol=0, atol=1e-11)
            self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
            self.assertEqual((a.counts, a.n_out), (b.counts, b.n_out))
        return len(ids)

    @unittest.skipUnless(np.__version__.startswith('1.26.'), 'NumPy 1.26 has the order that the sampler keeps')
    def test_the_order_of_candidates(self):
        rng = np.random.default_rng(5)
        rows = [logits(rng, kind)[0] for kind in ('peaked', 'flat', 'ties', 'normal')] + [np.zeros(VOCAB, np.float32)]
        rows.append(np.where(rng.random(VOCAB) < 0.3, -np.inf, rows[2]))
        for i, x in enumerate(rows):
            for k in (1, 2, 3, 4, 7, 40, 1000, NUCLEUS_FIRST, VOCAB//2, VOCAB-1):
                with self.subTest(row=i, k=k):
                    np.testing.assert_array_equal(largest(x, k), np.argpartition(-x, k-1)[:k])

    def test_every_option_on_every_kind_of_row(self):
        rng, committed = np.random.default_rng(VOCAB), 0
        for params in PARAMS:
            for kind in ('peaked', 'flat', 'ties', 'normal'):
                for turn in range(3):
                    block = logits(rng, kind)
                    # Mostly the best token of each row, which is often accepted; sometimes a random or a masked one.
                    drafts = block[:5].argmax(axis=1).tolist()
                    if turn == 1:
                        drafts[1] = int(rng.integers(0, VOCAB))
                    if turn == 2:
                        drafts[0] = 9 if 'logit_bias' in params else 1
                    with self.subTest(kind=kind, turn=turn, **params):
                        committed += self.same(block, drafts, rng.integers(0, VOCAB, 50).tolist(), direct=turn == 0, blocks=2,
                                               seed=int(rng.integers(0, 1 << 62)), **params)
        self.assertGreater(committed, 250)

    def test_other_vocabularies_and_longer_blocks(self):
        """Those of the other models, and up to 15 drafts of one sequence."""
        rng, lengths = np.random.default_rng(8), set()
        for vocab in 202048, 248320, 262144:
            with patch.object(host_sampler, 'VOCAB', vocab):
                for params in PARAMS[::2]:
                    for kind in ('peaked', 'flat', 'ties', 'normal'):
                        n = int(rng.integers(1, 17))
                        block = logits(rng, kind, n, vocab)
                        block[-1, vocab-1] = 20             # the last token of all
                        with self.subTest(vocab=vocab, kind=kind, n=n, **params):
                            lengths.add(self.same(block, block[:-1].argmax(axis=1).tolist(), direct=True, seed=n, **params))
        self.assertTrue(lengths & set(range(7, 17)), lengths)

    def test_nucleus_at_the_borders_of_equal_values(self):
        flat, tie, step = np.zeros(VOCAB), np.full(VOCAB, -20.0), np.full(VOCAB, -30.0)
        tie[:5000] = 0.0                            # more than the candidates of the first look
        step[:4095], step[4095:4200] = 1.0, 0.5
        for x in (flat, tie, step):
            # NumPy takes any of the equal values into its first look, the compiled sampler the lowest IDs, as a full sort does.
            with patch.object(sampler_reference, 'NUCLEUS_FIRST', NUCLEUS_FIRST if x is flat else VOCAB):
                for top_p in (1e-6, 0.02, 0.3, 0.8, 0.97, 0.99999, 1.0):
                    for seed in range(6):
                        self.same(x.astype(np.float32)[None], [], temperature=1.0, top_p=top_p, seed=seed)

    def test_top_logprobs_of_equal_values(self):
        for best in ([0.], [5.0]*10, [3.0, 2.0, 2.0, 2.0]):
            row = np.r_[best, np.zeros(VOCAB-len(best))].astype(np.float32)
            for top in (1, 2, 3, 5, 20):
                self.same(row[None], [], seed=1, temperature=0, logprobs=True, top_logprobs=top)

    def test_the_smallest_temperature_is_greedy(self):
        rng = np.random.default_rng(3)
        for kind in ('peaked', 'flat', 'normal'):
            block = logits(rng, kind)
            best = block.argmax(axis=1).tolist()
            s = HostSampler(SamplingParams(seed=1, temperature=1e-310, ignore_eos=True).validate())
            self.assertEqual(s.speculate(block, best[:5]), (best, None))


if __name__ == '__main__':
    unittest.main()
