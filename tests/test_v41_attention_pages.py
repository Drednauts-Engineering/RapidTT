"""The format of a dense matrix of the target: it was noted when the matrix was pinned."""
from types import SimpleNamespace
import unittest

from rapidtt.v41.graph import Graph


def graph(**dev):
    g = Graph.__new__(Graph)
    g.card, g.dev = 0, SimpleNamespace(**dev)
    return g


class WeightWidthTests(unittest.TestCase):
    def test_the_pin_decides(self):
        g = graph(dense_bits={(0, 111): 8, (0, 222): 4, (1, 111): 2})
        self.assertEqual([g.weight_width(p) for p in (111, 222)], [8, 4])
