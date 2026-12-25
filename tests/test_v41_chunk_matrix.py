"""The matrices of a chunk, 512 rows at a time (rapidtt/v41/chunk_matrix.py): what they leave, how long they take on a card, and what they wait for.

    python3 -B -m tools.measure --cards 1 --minutes 3 --test tests.test_v41_chunk_matrix"""
import hashlib
import os
from types import SimpleNamespace as NS
import unittest
from zlib import crc32

import numpy as np

from tools import measure
from rapidtt.v41 import chunk_matrix, weight_stream
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.chunk_views import View
from rapidtt.v41.chunk_matrix_shapes import OB_SLICE, QB_SLICE, QKV_ROW, RAW_ROW
from rapidtt.spec import HUB
from tests.on_cards import cards
from tests.v41_small import pages, read, write

ROWS, PANELS = 512, 16
DOWN = weight_stream.EXPERT[1]
# (name, dimensions, words of a row and of a page of an FP32 output, what it left when only NoC 0 wrote)
OPS = (('Q_b', QB_SLICE, RAW_ROW, RAW_ROW, '242d057971756376'), ('Q_b into the rows of the hub', QB_SLICE, QKV_ROW, QKV_ROW, 'c7b3ce79a7581252'),
       ('O_a', weight_stream.OA_SLICE, None, None, '4143807053132b49'), ('O_b', OB_SLICE, OB_SLICE[0], 512, '3101cb97e42f0854'),
       ('Down of the shared expert', DOWN, DOWN[0], DOWN[0], '3e6a841baf4930a0'))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a card')
class Matrices(unittest.TestCase):
    def setUp(self):
        self.cards = c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)
        self.g = g = Graph(Storage(NS(tt=c.tt, cards=[c.mesh], weight_pages=None), 0, 1), HUB, ROWS, [])
        self.addCleanup(g.close)
        g.panel_views, self.matrices = True, []
        chunk_matrix.mailbox(g)

    def tiles(self, count, rng=None):
        """BF16 tiles of 32 rows, of numbers between 1/128 and 1/2."""
        t = self.g.const(rng.integers(0x3c00, 0x3f00, (count, 1024), 'u2').view('I')) if rng else self.g.empty(count, 512)
        return View(t, count, 1024, self.g.tt.bfloat16, 2048, 0)

    def product(self, name, dims, row, page):
        """The program for a matrix, and where its results are."""
        n, k, groups, _ = dims
        rng = np.random.default_rng(crc32(name.encode()))
        inputs = [self.tiles(k*groups//32, rng) for _ in range(PANELS)]
        outputs = [self.g.empty(32*row//page, page) if row else self.tiles(n//32) for _ in range(PANELS)]
        self.matrices.append(self.g.const(pages(name, n, k, 4)))            # the program knows only its address
        chunk_matrix.dense(self.g, dims, inputs, outputs, self.matrices[-1].buffer_address(), bits=4)
        return self.g.ops.pop(), outputs

    def left(self, dims, row, program, outputs):
        """The words that it leaves [row or page, number]."""
        run, tensors, desc = program
        whole = [getattr(y, 'backing', y) for y in outputs]
        for y in whole:
            write(y, np.full(tuple(y.shape), 0x7fc07fc0, 'I'))              # no number
        run(tensors, desc)
        return np.concatenate([read(y).reshape(32 if row else y.shape[0], -1)[:, :dims[0]] for y in whole])

    def test_answers(self):
        """Thirty times in a row, for a write may be lost."""
        for name, dims, row, page, known in OPS:
            with self.subTest(name):
                program, outputs = self.product(name, dims, row, page)
                words = [self.left(dims, row, program, outputs) for _ in range(30)]
                self.assertEqual({hashlib.sha1(w).hexdigest()[:16] for w in words}, {known})
                self.assertGreater(np.unique(words[0]).size, 1000)

    def test_times(self):
        for name, dims, row, page, _ in OPS:
            n, k, groups, _ = dims
            (run, tensors, desc), _ = self.product(name, dims, row, page)
            if 'RAPIDTT_SIMULATED' in os.environ:                           # it knows no times
                run(tensors, desc)
                continue
            needs = measure.product(ROWS, k, n, 'bfp4', 'HiFi2')
            needs['reads'] += ROWS*k*groups*2
            measure.program(self.cards, f'{name}: 512 rows, {n} of {k*groups}', lambda: run(tensors, desc), times=100,
                            writes=ROWS*n*(4 if row else 2), **needs)


if __name__ == '__main__':
    unittest.main()
