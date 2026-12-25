"""The transfers of the prefill in both directions of a link (rapidtt/v41/chunk_exchange.py) between simulated cards, and one to which the other card does not
come (see tests/v41_small.py).

    tools/sim 4 -m unittest tests.test_v41_chunk_exchange_cards"""
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import LAYOUT
from rapidtt.v41 import chunk_exchange, chunk_fifos
from rapidtt.v41.chunk_edges import Edges, local_pairs
from rapidtt.v41.graph import Graph
from tests import v41_small

RANKS, CARDS = range(LAYOUT.ranks), range(LAYOUT.cards)


def open_links(engines):
    """The links that Prefill.prime opens, where the other host is in the same process."""
    devs = [e.storage.dev for e in engines]
    tt = devs[0].tt

    def pairs(sockets):
        """sockets: {(card, sending rank): configuration}, the same on both ranks. The ends of each, for the ranks."""
        ends = [{}, {}]
        for (card, sender), config in sockets.items():
            a, b = tt.create_socket_pair(devs[sender].cards[card], devs[1-sender].cards[card], config)
            ends[sender][card, sender], ends[1-sender][card, sender] = a, b
        return ends
    with patch.object(tt, 'MeshSocket', lambda card, config: config):
        for e, dev in zip(engines, devs):
            e.device = dev
            e.chunk_sockets, e.chunk_local = chunk_fifos.open_sockets(e), local_pairs(dev)
            chunk_fifos._open_duplex_sockets(e)
    for e, there, back in zip(engines, pairs(engines[0].chunk_sockets), pairs({(c, 1): s for c, s in engines[0].chunk_duplex.items()})):
        e.chunk_sockets, e.chunk_duplex = there, {c: s for (c, _), s in back.items()}
    places, pins = [], []
    with patch.object(chunk_fifos, 'addresses', lambda link, local: places.extend(local)):
        for e in engines:
            e.link = None
            pins += chunk_fifos.reserve(e)[0]
    for e in engines:
        for pool in e.storage.fixed:
            pool[chunk_fifos.KEY] = tuple(places)
    return pins


@unittest.skipIf(LAYOUT.shards < 4, 'two hosts with two cards')
@v41_small.all_cards
class DuplexTests(unittest.TestCase):
    def setUp(self):
        self.engines = self.enterContext(v41_small.ranks(()))
        self.pins = open_links(self.engines)
        self.addCleanup(self.close)
        self.graphs = {(r, c): Graph(self.engines[r].storage, c, 32, []) for r in RANKS for c in CARDS}

    def close(self):
        for g in self.graphs.values():
            g.close()
        self.graphs.clear()
        self.pins.clear()
        for e in self.engines:
            e.chunk_sockets.clear(), e.chunk_duplex.clear(), e.chunk_local.clear()
            e.chunk_duplex_local = None

    def run_all(self, graphs):
        for g in graphs:
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
        for g in graphs:
            g.tt.synchronize_device(g.device)

    def test_both_ways(self):
        """One page and many, between the hosts and beside each other, three times."""
        rng, sent, got = np.random.default_rng(1223), {}, {}
        for (r, c), g in self.graphs.items():
            edges = Edges(self.engines[r])
            for pages in 1, 2, 37:
                for way, other in ('duplex', (1-r, c)), ('duplex_local', (r, 1-c)):
                    x, y = g.empty(pages, 512), g.empty(pages, 512)
                    getattr(edges, way)(g, x, y)
                    sent[r, c, way, pages], got[(*other, way, pages)] = x, y
        for _ in range(3):
            words = {}
            for key, x in sent.items():
                words[key] = rng.integers(1 << 32, size=tuple(x.shape), dtype='I')
                v41_small.write(x, words[key])
            self.run_all(self.graphs.values())
            chunk_exchange.overdue(self.graphs.values())
            for key, y in got.items():
                np.testing.assert_array_equal(v41_small.read(y), words[key], str(key))

    def test_nobody_comes(self):
        """The card does not hang, and the host does not take what is there for an answer."""
        g = self.graphs[1, 0]
        with patch.object(chunk_exchange, 'DEADLINE', 200):          # 0.15 ms
            Edges(self.engines[1]).duplex(g, g.empty(4, 512), g.empty(4, 512))
        self.run_all([g])
        with self.assertRaisesRegex(RuntimeError, 'card C: a transfer to or from another card did not end in time'):
            chunk_exchange.overdue(self.graphs.values())


if __name__ == '__main__':
    unittest.main()
