"""Which programs of a layer a chunk runs before the experts (chunk_layer_four.Rows.front), by its rows and by the way of each block to its records."""
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41 import chunk_layer_four, chunk_records
from rapidtt.v41.chunk_layer_four import N, Rows

LAYER = max((l for l in range(1, MODEL.depth) if MODEL.layers[l].mixer.lookup), key=lambda l: MODEL.layers[l].mixer.lookup.ratio)
RATIO = MODEL.layers[LAYER].mixer.lookup.ratio


def controls(first, rows=N, slot=0):
    c = np.zeros((N, 256), 'I')
    c[:, 0], c[:, 1] = np.arange(first, first+N), slot
    c[rows:, 1] = 8                             # rows that do not exist
    return c


class Card:
    """A graph whose programs are their names."""
    def __init__(self, card, order):
        self.card, self.ops, self.order = card, [], order

    def add(self, name):
        self.order.append((self, len(self.ops)))
        self.ops.append((None, name, None))


class FrontTest(unittest.TestCase):
    def layer(self):
        """As Rows.__init__ leaves a layer of eight blocks: a program before them, in each block Q, the ways and O, two behind them, a tail. The queries are
        turned for all ways but the slab's."""
        p, order = Rows.__new__(Rows), []
        cards = [Card(c, order) for c in (0, 1)]
        def both(name):
            for g in cards: g.add(name)
        p.attends, p.blocks, p.ob_tail, p.masked_cmds = [], [], {}, {}
        both('begin')
        for b in range(8):
            start = len(order) if b else 0
            both(f'Q{b}')
            for g in cards:
                first = len(order)
                for name in ('turn', 'slab', *['pool']*8, *['direct']*4*(b < RATIO)): g.add(f'{name}{b}')
                p.attends.append((b, order[first+1:first+2], order[first+2:first+10], order[first+10:], order[first:first+1]))
            both(f'O{b}')
            p.blocks.append((start, len(order)))
        both('scatter'), both('gather')
        p.order, p.boundary, p.layer, p.ep = order, len(order), LAYER, cards
        both('tail')
        p.all = p.posts = p.front_traces = None
        p.commands = chunk_layer_four.Commands(cards, order[:p.boundary])
        return p

    def names(self, cmd, card=0):
        return [g.ops[i][1] for g, i in cmd.order if g.card == card]

    def expected(self, slab, pool, direct=(), blocks=8):
        return ['begin', *[x for b in range(blocks) for x in (f'Q{b}', *[f'turn{b}']*(b in pool or b in direct), *[f'slab{b}']*(b in slab),
                                                              *[f'pool{b}']*8*(b in pool), *[f'direct{b}']*4*(b in direct), f'O{b}')],
                'scatter', 'gather']

    def test_programs(self):
        p, all8 = self.layer(), range(8)
        # Before TT-NN has compiled them: all.
        self.assertIs(p.front(N, controls(0)), p.commands)
        self.assertEqual(self.names(p.commands), self.expected(all8, all8, range(RATIO)))
        p.usual()
        for card in 0, 1:
            self.assertEqual(self.names(p.front(N, controls(4*N)), card), self.expected(all8, ()))
        self.assertIs(p.front(N, controls(4*N)), p.commands)
        # The first rows of a text: no more records than a query wants, in a short text, too.
        early = range(RATIO)
        self.assertEqual(self.names(p.front(N, controls(0))), self.expected([b for b in all8 if b not in early], (), early))
        self.assertEqual(self.names(p.front(300, controls(0, 300))), self.expected((), (), [0], blocks=1))
        # Some rows of a block want to choose, and others have too few.
        self.assertEqual(self.names(p.front(512, controls(512*RATIO-32, 512))), self.expected((), [0], blocks=1))
        self.assertIs(p.front(N, controls(0)), p.front(N, controls(0)))
        # Behind very many records only the card knows whether those of a block fit.
        self.assertEqual(self.names(p.front(N, controls(65536*RATIO))), self.expected(all8, all8))
        # A chunk of 700 rows: the second block is not full.
        self.assertEqual(self.names(p.front(700, controls(4*N, 700))), self.expected([0], [1], blocks=2))
        self.assertEqual(self.names(p.front(1024, controls(4*N, 1024))), self.expected([0, 1], (), blocks=2))

    def test_programs_that_come_later(self):
        """The experts of a quarter of a chunk are built when a chunk needs them for the first time. Their graphs put them into the list of the layer."""
        p = self.layer()
        graph, before = p.ep[0], p.order
        p.usual()
        self.assertIs(p.order, before)
        whole, some = len(p.all[0]), len(p.order)
        graph.add('late')
        self.assertEqual((p.order[-1], len(p.order), len(p.all[0])), ((graph, len(graph.ops)-1), some+1, whole))

    def test_the_card_decides_the_same(self):
        """v41_chunk_records_compact.cpp, for every start of a block near the borders."""
        for start in 0, 512*RATIO-512, 512*RATIO, 65536*RATIO-1024, 65536*RATIO-512, 65536*RATIO, (1 << 20)-512:
            with self.subTest(start):
                (slab, pool, direct), = chunk_records.ways(controls(start)[:512], RATIO)
                rank = start >= 512*RATIO
                compact = rank and (start+512)//RATIO > 65536
                self.assertEqual((slab, pool or direct), (rank, not rank or compact))
                self.assertFalse(pool and direct)
                self.assertEqual(direct, start <= 512*RATIO-512)

    def test_recorded_ends(self):
        """A front that is not recorded ends with the records of the usual one."""
        p = self.layer()
        p.usual()
        p.posts = [('c1', None, 'its record'), ('c0', None, 'its record')]
        cmd = p.front(N, controls(0))
        (queue, _, (send, (ops,))), *rest = cmd.segments
        self.assertEqual(rest, p.posts)
        self.assertEqual(len(ops), len(cmd.order)-4)            # scatter and gather of both cards
        self.assertNotIn('scatter', [name for _, name, _ in ops])


if __name__ == '__main__':
    unittest.main()
