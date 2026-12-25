import unittest
from types import SimpleNamespace

import numpy as np

from rapidtt.lookup import accepted, propose
from rapidtt.run import reference
from rapidtt.v41.reference_attention import Cache
from rapidtt.v41.reference_model import Sequence


class Fake:
    def weight(self, name):
        return 1

    def linear(self, name, x):
        return x[:128] if 'indexer' in name else x


class ChunkTests(unittest.TestCase):
    def test_shared_prefix(self):
        s = Sequence()
        p = s.cache.global_kv[20]
        for i in range(257):
            p.append(i, i)
        t = s.fork()
        q = t.cache.global_kv[20]
        self.assertIs(q.pages[0], p.pages[0])
        self.assertIsNot(q.pages[1], p.pages[1])
        p.append(1, 2)
        q.append(3, 4)
        self.assertEqual(p.pages[1][1, 0], 1)
        self.assertEqual(q.pages[1][1, 0], 3)

    def test_partial_shared_prefix(self):
        calls = []

        def step(sequences, tokens, trace, logits=True, kv_only=False):
            calls.append(tokens)
            for s, token in zip(sequences, tokens):
                s.tokens.append(token)
            return np.eye(len(sequences), dtype=np.float32)

        model = SimpleNamespace(step=step, link=None, profiles=None)
        metrics = {}
        next(reference(model, [[0, 3, 4, 5], [0, 3, 7, 8]], 1, metrics=metrics))
        self.assertEqual(calls, [[0], [3], [4, 7], [5, 8]])
        self.assertEqual(metrics['prefill_tokens'], 4)
        self.assertEqual(metrics['reused_tokens'], 2)

    def test_ced_boundary(self):
        parts = []

        def step(sequences, tokens, trace, logits=True, kv_only=False):
            parts.append((1, kv_only))
            return np.array([[0, 1]], np.float32)

        def prefill(sequences, chunks, trace, kv_only):
            parts.append((len(chunks[0]), kv_only))

        m = SimpleNamespace(link=None, step=step, prefill=prefill, profiles=None)
        list(reference(m, [[0]*2579], 3, chunk=16, ced=True))
        self.assertEqual(parts[:3], [(16, True), (3, True), (16, False)])
        self.assertEqual(sum(n for n, skip in parts if not skip), 2560)
        self.assertEqual(sum(n for n, _ in parts), 2579)

    def test_mask_inside_chunk(self):
        cache = Cache()
        cache.global_kv[20].count = 535
        # At L24, KV has already been compressed at L20 for the whole chunk.
        cache.index(None, 24, None, None, 506)
        np.testing.assert_array_equal(cache.selected, np.arange(507))
        cache.global_kv[2].count = 20
        cache.index(None, 2, None, None, 4)
        np.testing.assert_array_equal(cache.selected, [0, 1])

    def test_reject_invalid_settings(self):
        for opts in (dict(chunk=0), dict(lookahead=128), dict(hint=[1])):
            with self.assertRaises(ValueError):
                next(reference(None, [[0]], 1, **opts))


class VerificationTests(unittest.TestCase):
    def test_ragged_verifier(self):
        # First row accepts two drafts. Second rejects its first draft, third
        # has no match. EOS shortens the second row on the following pass.
        calls = []
        seen = {}

        def predict(states, chunks, trace):
            calls.append(chunks)
            predictions = []
            for s,chunk in zip(states,chunks,strict=True):
                if len(chunk)>1:
                    s.cache.begin_verify()
                seen.setdefault(s,chunk[0])
                for token in chunk:
                    s.tokens.append(token)
                    s.cache.window[0].append(token)
                    predictions.append({3:4,4:5,5:6,6:7,9:10,10:1,15:16,16:17,17:18,18:19}.get(token,2))
            return np.eye(32,dtype=np.float32)[predictions]

        model = SimpleNamespace(link=None, profiles=None, verify_batch=predict,
                                step=lambda states,tokens,trace: predict(states,[[t] for t in tokens],trace))
        out=[[],[],[]]
        for rows, ids, logits, _ in reference(model,[[3],[9],[15]],4,lookahead=2,hint=[3,4,5,9,8,7]):
            self.assertEqual(ids,logits.argmax(axis=1).tolist())
            for row,t in zip(rows,ids,strict=True):
                out[row].append(t)
        self.assertEqual(calls[0],[[3,4,5],[9,8,7],[15]])
        self.assertEqual(out,[[4,5,6,7],[10,1],[16,17,18,19]])
        self.assertEqual([s.tokens for s in seen],[[3,4,5,6],[9,10],[15,16,17,18]])
        for seq in seen:
            self.assertEqual(seq.tokens,list(seq.cache.window[0]))
            self.assertIsNone(seq.cache.checkpoints)

    def test_lookup(self):
        self.assertEqual(propose([0, 2, 4, 5, 2], 4, 2), [5, 2])
        self.assertEqual(propose([0, 2], 5, 1, [2, 5, 31, 34]), [31])
        self.assertEqual(propose([0, 2], 5, 3), [])
        self.assertEqual(accepted([6, 7, 8], [6, 7]), 3)
        self.assertEqual(accepted([6, 7, 8], [6, 9]), 2)
        self.assertEqual(accepted([1, 7, 8], [1, 7]), 1)

    def test_rollback_at_page_and_pair_boundary(self):
        def append(cache, i):
            cache.window[2].append(i)
            for layer in (2, 20):
                x = np.full(512, float(i+1), np.float32)
                cache.compress(Fake(), layer, x, i)

        for keep in (1, 2, 3, 4):
            cache, exact = Cache(), Cache()
            for i in range(254):
                append(cache, i)
                append(exact, i)
            cache.begin_verify()
            for i in range(254, 258):
                append(cache, i)
            cache.accept(4, keep)
            for i in range(254, 254+keep):
                append(exact, i)
            self.assertEqual(cache.window[2], exact.window[2])
            self.assertEqual(len(cache.global_kv[20].pages), (254+keep+255)//256)
            append(cache, 254+keep)
            append(exact, 254+keep)
            for l in (2, 20):
                a, b = cache.global_kv[l], exact.global_kv[l]
                self.assertEqual(a.count, b.count)
                self.assertEqual(a.partial is None, b.partial is None)
                ids = np.arange(b.count)
                np.testing.assert_array_equal(a.gather(ids, slice(None)), b.gather(ids, slice(None)))
