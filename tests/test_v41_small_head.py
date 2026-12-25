"""The greedy IDs are the same whichever cards have the vocabulary (see tests/v41_small.py)."""
import itertools
import os
import unittest

import numpy as np

from rapidtt.spec import HUB
from rapidtt.v41 import vocab_head, parallel
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.greedy import VOCAB
from tests.v41_small import open_card, read, record, write

SEAMS = sorted({int(n)*32 for split in parallel.VOCAB_SPLITS.values() for n in np.cumsum((0, *split))})       # where the parts of the vocabulary begin, for any number of cards
SPOTS = sorted({int(s+d) % VOCAB for s in SEAMS for d in (-1, 0)})


def rows():
    """(column, value) pairs for rows whose other logits are lower and finite."""
    for a in SPOTS:
        yield (a, 9.5),
    for a, b in itertools.combinations(SPOTS, 2):       # equal ones: the lower ID
        yield (a, 9.5), (b, 9.5)
    for a, b in itertools.pairwise(SPOTS):
        yield (a, -0.), (b, 0.)                         # equal, too
        yield (a, 1e-41), (b, 1.1e-41)
        yield (a, 9.5), (b, np.nan)                     # no ID for a row that is not finite
        yield (a, np.inf), (b, 9.5)
        yield (a, 9.5), (b, -np.inf)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class HeadFirstTests(unittest.TestCase):
    def test_first_maximum_around_the_seams(self):
        rng = np.random.default_rng(1217)
        dev = open_card(self)
        cases = [list(c) for c in rows()]
        widths, first = vocab_head.geometry()
        for b in 1, 2, 6, 8, 16:
            order = []
            g = Graph(Storage(dev, 0, 1), HUB, b, order)
            self.addCleanup(g.close)
            parts, tables = [], []
            for shard, (n, start) in enumerate(zip(widths, first)):
                leaf = bool(shard % vocab_head.LAYOUT.cards)     # its logits are in the pages of the wire
                x = g.empty(parallel.wire_pages(b, n*4), 512) if leaf else g.empty(b, n)
                table = g.empty(parallel.wire_pages(b, vocab_head.PARTS*8), 512)
                vocab_head._stage0(g, x, table, n, start, leaf)
                parts.append((x, start, n))
                tables.append(table)
            ids = g.empty(1, b)
            vocab_head._merge(g, tables, ids)
            replay = None
            for i in range(0, max(2*b, len(cases)), b):
                logits = -1-rng.random((b, VOCAB), 'f')
                for r in range(b):
                    for column, value in cases[(i+r) % len(cases)]:
                        logits[r, column] = value
                for x, start, n in parts:
                    data = np.zeros(tuple(x.shape), 'f')
                    data.reshape(-1)[:b*n] = logits[:, start:start+n].reshape(-1)
                    write(x, data)
                replay = replay or record([g], order)
                replay()
                expected = logits.argmax(1).astype('I')
                expected[~np.isfinite(logits).all(1)] = 0xffffffff
                with self.subTest(rows=b, at=i):
                    np.testing.assert_array_equal(read(ids)[0], expected)
