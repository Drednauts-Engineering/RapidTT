import os
import unittest

import numpy as np

from rapidtt.ops import gather, index_scores
from rapidtt.v41.reference_attention import Cache, Pages, attend_batch, best
from rapidtt.v41.reference_model import Sequence


class Projection:
    def weight(self, name):
        return np.zeros(64, np.float32) if 'sinks' in name else 1

    def linear(self, name, x):
        if 'attn_k.weight' in name:
            return x[:128]
        if 'indexer.attn_q_b.weight' in name:
            return np.eye(32, 128, dtype=np.float32)
        if 'indexer.proj.weight' in name:
            return np.ones(32, np.float32)
        if 'q_b.weight' in name:
            return np.tile(x, (1, 64)).astype(np.float64)
        return x

    def grouped(self, name, x):
        return x


class AttentionReuseTests(unittest.TestCase):
    def test_full_window_rejection_then_fork(self):
        seq = Sequence()
        rows = np.arange(430, dtype=np.float32)[:, None]
        window = seq.cache.window[20]
        window.extend(rows[:299])
        seq.cache.begin_verify()
        window.extend(rows[299:427])
        seq.cache.accept(128, 3)
        child = seq.fork()
        window.append(rows[427])
        child.cache.window[20].append(rows[428])
        for cache, last in ((seq.cache, 427), (child.cache, 428)):
            expected = np.concatenate((rows[175:302], rows[last:last+1]))
            np.testing.assert_array_equal(cache.window[20].read(), expected)
            np.testing.assert_array_equal(list(cache.window[20]), expected)

    def test_sparse_chunk_matches_one_token_at_a_time(self):
        seq = Sequence()
        for i in range(511):
            seq.cache.global_kv[20].append(i/512, i/1024)
        single = seq.fork()
        device = Projection()
        x = np.random.default_rng(917).standard_normal((3, 512), dtype='f')
        layers = (20, 21, 24, 25, 28, 32, 36, 39)
        positions = [511, 512, 513]
        expected = {layer: [] for layer in layers}
        for row, pos in zip(x, positions):
            for layer in layers:
                result = single.cache.attend(device, layer, row, pos)
                expected[layer].append((result, single.cache.selected.copy()))
        selections = [(None, None, None)] * 3
        for layer in layers:
            out = attend_batch(device, layer, x, [seq.cache]*3, positions, selections)
            for i, (result, ids) in enumerate(expected[layer]):
                self.assertEqual(out[i].tobytes(), result.tobytes())
                np.testing.assert_array_equal(selections[i][0], ids)
                self.assertTrue((ids <= positions[i]).all())


@unittest.skipUnless(os.getenv('RAPIDTT_LIB') or os.getenv('RAPIDTT_WEIGHTS'), 'requires native library')
class NativeAttentionReuseTests(unittest.TestCase):
    def test_native_scores_and_gather(self):
        rng = np.random.default_rng(16)
        p = Pages()
        p.pages, p.count = [rng.standard_normal((256, 640), dtype='f').astype('f2') for _ in range(65)], 64*256+3
        q, w = rng.standard_normal((32, 128), dtype='f'), rng.standard_normal(32, dtype='f')/64
        a, b = p.scores(q, w), index_scores(p.pages, p.count, q, w)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-6)
        np.testing.assert_array_equal(best(a, 512), best(b, 512))
        ids = [255, 256, p.count-1, 0, 255]
        for first, width in [(0, 512), (512, 128)]:
            np.testing.assert_array_equal(gather(p.pages, p.count, ids, first, width), p.gather(ids, slice(first, first+width)))
        with self.assertRaises(IndexError):
            gather(p.pages, p.count, [p.count], 0, 512)

    def test_page_tail_replaced_after_rejection_and_fork(self):
        seq = Sequence()
        cache = seq.cache
        pages = cache.global_kv[20]
        for i in range(255):
            pages.append(i, -i)
        cache.begin_verify()
        for i in range(255, 257):
            cache.compress(Projection(), 20, np.ones(512, np.float32), i)
        gather(pages.pages, pages.count, [256], 0, 512)
        cache.accept(2, 1)
        pages.append(100, -100)
        child = seq.fork().cache.global_kv[20]
        pages.append(101, -101)
        child.append(202, -202)
        for p, last in ((pages, 101), (child, 202)):
            values = gather(p.pages, p.count, [257, 0, 256], 0, 512)
            np.testing.assert_array_equal(values[:, 0], [last, 0, 100])

    def test_partial_candidate_blocks_remain_query_local(self):
        cache = Cache()
        pages = cache.global_kv[20]
        for _ in range(65):
            pages.pages.append(np.zeros((256, 640), np.float16))
        pages.count = 16386
        pages.pages[-1][:2, 512] = [1, 2]
        for layer in (24, 28, 32, 36):
            for n in (1, 2):
                cache.subset = np.r_[0:16376, 16384:16384+n]
                cache.index(Projection(), layer, None, None, 16383+n)
                expected = np.r_[0:512-n, 16384:16384+n]
                np.testing.assert_array_equal(cache.selected, expected)
