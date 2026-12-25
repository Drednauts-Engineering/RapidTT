"""What the chunked prefill gives the rows of images: their mark for the router, their embeddings, and nothing from the n-gram
table."""
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import reference_attention, kv_plan, executor, chunk_engram, chunk_run
from rapidtt.image_rows import ImageRows
from rapidtt.images import FIRST, Grid
from rapidtt.v41.reference_model import engram_ids
from rapidtt.spec import LAYOUT, MODEL
from rapidtt.batch_sched import start_of
from tests.fake_engine import bare
from tests.test_v41_engram import HASH, row

GRID = Grid(5, 7)
N = chunk_run.N


def prompt(*parts, seed=1214):
    """Token IDs: a number stands for so many tokens of text, a base for the image there."""
    rng, ids = np.random.default_rng(seed), []
    for part in parts:
        ids += range(part, part+GRID.tokens) if part >= FIRST else rng.integers(2, 128, part).tolist()
    return ids


class StartTest(unittest.TestCase):
    def test_no_image_is_left_to_steps(self):
        """Steps feed the rows from the cached prefix to the next multiple of 32, unless an image has one of them."""
        images = [(40, 50), (96, 100), (127, 160)]
        for cached in range(200):
            steps = range(cached, -(-cached//32)*32)
            low = any(first <= i < stop for i in steps for first, stop in images)
            self.assertEqual(start_of(cached, images), cached//32*32 if low else cached, cached)
            self.assertEqual(start_of(cached, []), cached)


class EmbeddingTest(unittest.TestCase):
    def executor(self, rank):
        """The bits of an embedding are the token in every column, and those of an image a number in its pixels and the row."""
        e = bare(NS(rank=rank), None)
        table = np.broadcast_to(np.arange(MODEL.vocab, dtype=np.uint16)[:, None], (MODEL.vocab, MODEL.hidden))
        if rank == LAYOUT.embed_rank:
            e._embed_bf16 = table
        else:
            e.embedding = lambda token: (table[token].astype(np.uint32) << 16).view(np.float32)
        self.encoded = []

        def rows(grid, pixels):
            yield 1
            self.encoded.append(int(pixels[0, 0, 0]))
            yield 2
            return np.repeat(np.arange(grid.tokens, dtype=np.uint16)+256*int(pixels[0, 0, 0]), MODEL.hidden).reshape(-1, MODEL.hidden)
        e.images = ImageRows(NS(rows=rows))
        return e

    def test_rows_of_a_chunk(self):
        numbers = {FIRST: 7, FIRST+1000: 5, FIRST+2000: 9}
        ids = prompt(N//4-3, FIRST, N//4, FIRST+1000, 3, FIRST+2000, FIRST+1000, N, 5)

        def word(token):
            base = FIRST+(token-FIRST)//1000*1000
            return token % (1 << 16) if token < FIRST else 256*numbers[base]+token-base
        for rank in range(LAYOUT.ranks):
            e = self.executor(rank)
            for base, number in numbers.items():
                e.add_image(base, GRID, np.full((*GRID.size, 3), number, np.uint8))
            with self.assertRaises(KeyError):                   # not computed yet
                e.embedding_rows([5, FIRST])
            some = ids[-N-10:]                                  # the end of the last image and text
            work = e.encode_image(some)                         # nothing before it is asked for, and only what the IDs need
            self.assertEqual(self.encoded, [])
            self.assertEqual(([*work], self.encoded), ([1, 2], [5]))
            self.assertEqual(([*e.encode_image(some)], self.encoded), ([], [5]))
            self.assertEqual(([*e.encode_image(ids)], self.encoded), ([1, 2]*2, [5, 7, 9]))
            ahead = chunk_run.EmbeddingAhead(e.embedding_rows, rank)
            self.addCleanup(ahead.close)
            inside = ids.index(FIRST+1004)-32                   # the last row is an image's, and so all behind it
            for first, fill, early in (0, None, True), (32, None, False), (32, inside+1, True):
                rows = [*ids[first:first+(fill or N)]]
                rows += rows[-1:]*(N-len(rows))
                if early:
                    ahead.start_next(ids, first, fill)
                cards = ahead.take([*ids[:first], *rows], first)
                self.assertEqual([c.shape for c in cards], [(N//4, MODEL.hidden)]*LAYOUT.cards)
                got = np.concatenate([np.ascontiguousarray(c).view(np.uint32) for c in cards])
                start = LAYOUT.shard(rank, 0)*(N//4)
                want = [word(t) << 16 for t in rows[start:start+len(got)]]
                np.testing.assert_array_equal(got[:, 0], want)
                self.assertTrue((got == got[:, :1]).all())
            e.drop_image(FIRST)
            with self.assertRaises(KeyError):
                e.embedding_rows([5, FIRST])
            e.images.drop(FIRST+1000)
            self.assertEqual({*e.images.ready}, {FIRST+2000})


class ControlTest(unittest.TestCase):
    chunk = NS(_e=NS(context=kv_plan.LONG_CONTEXT))

    def test_the_mark_is_all_that_changes(self):
        """For the rows of images in the chunk, not for those behind its end."""
        ids = prompt(60, FIRST, 3, FIRST+1000, N+500, FIRST+2000, 9)
        text = [t if t < FIRST else 5 for t in ids]
        for first, fill in (0, None), (64, None), (N, 600), (0, 65):
            got, plain = (chunk_run.controls(self.chunk, tokens, first, fill=fill) for tokens in (ids, text))
            image = np.zeros(N, bool)
            image[:fill or N] = np.asarray(ids[first:first+(fill or N)]) >= FIRST
            self.assertTrue(image.any())
            np.testing.assert_array_equal(got[:, chunk_run.IMAGE], image)
            np.testing.assert_array_equal(np.delete(got, chunk_run.IMAGE, 1), np.delete(plain, chunk_run.IMAGE, 1))
            rows = executor.controls(range(first, first+32), [0]*32, kv_plan.LONG_CONTEXT)
            np.testing.assert_array_equal(plain[:32], rows)

    def test_many_panels_at_once(self):
        """The same bits as those of one panel after the other, also where the phases go over to FP64 (65,536)."""
        end = kv_plan.slot_positions(kv_plan.LONG_CONTEXT)
        starts = [*range(0, 1024, 32), *range(65536-256, 65536+256, 32), *range(end-512, end, 32)]
        want = [executor.controls(range(k, k+32), [0]*32, kv_plan.LONG_CONTEXT) for k in starts]
        np.testing.assert_array_equal(executor.panel_controls(starts, 0), np.concatenate(want))
        self.assertEqual([reference_attention.phases(k, True, False)[0].dtype for k in (65535, 65536)], ['f', 'd'])      # with every version of NumPy


class TableTest(unittest.TestCase):
    def test_the_reader_steps_back(self):
        """Also in a process that has less priority already, which nobody may raise."""
        for start, want in (0, 10), (15, 15):
            def reader():
                if start: os.setpriority(os.PRIO_PROCESS, 0, max(start, os.getpriority(os.PRIO_PROCESS, 0)))
                before = os.getpriority(os.PRIO_PROCESS, 0)
                chunk_engram._behind_the_steps()
                return before, os.getpriority(os.PRIO_PROCESS, 0)
            with ThreadPoolExecutor(1) as pool:
                before, after = pool.submit(reader).result()
            self.assertEqual(after, max(before, 10))
            self.assertGreaterEqual(after, want)

    def test_rows(self):
        """A row of text gets the entries of its n-grams, none of which reaches over an image, and a row of an image zeros."""
        def read(fd, keys, rows, stop, out):
            out[:] = np.stack([row(k) for k in keys.ravel().tolist()]).reshape(out.shape)
            return keys.size
        self.enterContext(patch.object(chunk_engram, 'table_rows', read))
        table = self.enterContext(tempfile.TemporaryFile())
        store = NS(ngram=HASH, engram=dict(rows=0), _fd=table.fileno)
        self.addCleanup(chunk_engram.close_tables, store)
        self.enterContext(patch.object(chunk_engram.os, 'O_DIRECT', 0))
        ids = prompt(3, FIRST, 2, FIRST+1000, 200)
        for first, count in (0, len(ids)), (4, 9):         # more rows than a step has, and few
            histories = [ids[max(0, i-3):i+1] for i in range(first, first+count)]
            fetch = chunk_engram.Prefetch(store, histories)
            self.addCleanup(fetch.close)
            for layer in MODEL.ngram_layers:
                self.assertTrue(fetch.wait(layer, 60))
                words, _ = fetch.get(layer)
                want = [np.zeros(words.shape[1]) if h[-1] >= FIRST else np.concatenate([row(k) for k in engram_ids(HASH, layer, h)])
                        for h in histories]
                np.testing.assert_array_equal(words, want)


if __name__ == '__main__':
    unittest.main()
