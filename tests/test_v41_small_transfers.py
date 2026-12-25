"""Transfers straight into the memory of other cards (rapidtt/v41/direct_wire.py) between simulated ones: from each to all others, every kind of place, and what
is left of a step in which one of them does not come (see tests/v41_small.py).

    tools/sim 4 -m unittest tests.test_v41_small_transfers
    cd "$(python3 -B tools/layout.py 1x2)" && tools/sim 2 -m unittest tests.test_v41_small_transfers"""
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT
from rapidtt.v41 import direct_wire
from rapidtt.v41.direct_wire import Place
from rapidtt.v41.graph import Graph
from rapidtt.v41.step_commands import Commands
from tests import v41_small

# Buffers of the sender and of the receiver, as pages and words of a page, and the part of the latter: byte of a page, bytes, first page, pages.
CASES = {'one piece': ((1, 512), (1, 512), ()), 'three': ((3, 512), (3, 512), ()), 'a row': ((1, 2560), (5, 512), ()),
         'streams': ((3, 20480), (3, 20480), ()), 'into rows': ((60, 512), (6, 5120), ()), 'half of the rows': ((30, 512), (6, 5120), (10240, 10240)),
         'behind the others': ((16, 512), (32, 512), (0, None, 16)), 'a quarter of the rows': ((15, 512), (6, 5120), (5120, 5120)),
         'between the others': ((16, 512), (64, 512), (0, None, 16, 16)), 'small rows': ((6, 32), (6, 32), ()),
         'one small row': ((1, 32), (3, 32), (0, None, 1, 1))}
RANKS, CARDS = range(LAYOUT.ranks), range(LAYOUT.cards)


class Step:
    """The same few programs on every rank, recorded."""
    def __init__(self, engine, make, shift=0):
        self.engine, order = engine, []
        self.graphs = [Graph(engine.storage, card, 6, order) for card in CARDS]
        for g in self.graphs:
            if shift:
                g.locals['shift'] = g.empty(shift, 512)         # all that follows has other addresses
        self.transfers = engine.edges.begin(*self.graphs)
        self.make = make(engine.edges, engine.storage.rank, *self.graphs)
        engine.edges.finish()
        self.commands = Commands(self.graphs, order)

    def close(self):
        self.commands.close()
        for g in self.graphs:
            g.close()


class All:
    """Every case from every card to all others. Each card sends all that it has to send in two programs, and then waits."""
    def __init__(self, edges, rank, *graphs):
        self.sent, self.got, direct = {}, {}, edges.direct
        sends, waits = {g: ([], []) for g in graphs}, {g: [] for g in graphs}
        for i, (name, (source, target, part)) in enumerate(CASES.items()):
            for sender in ((r, c) for r in RANKS for c in CARDS):
                key, x = (sender, name), None
                if sender[0] == rank:
                    x = self.sent[key] = graphs[sender[1]].temp((key, 'x'), *source)
                y = [g.temp((key, 'y'), *target) for g in graphs]
                for t in direct.fan(graphs, sender, x, [Place.of(t, *part) for t in y], name):
                    g = graphs[t.way.sender[1]]
                    if sender[0] == rank:
                        sends[g][i % 2].append(t)
                    if t.way.receiver[0] == rank:
                        to = t.way.receiver[1]
                        self.got[*key, to] = y[to]
                        waits[graphs[to]].append(t)
        for half in 0, 1:
            for g in graphs:
                direct.send(g, *sends[g][half])
        for g in graphs:
            direct.wait(g, *waits[g][:3])
            direct.wait(g, *waits[g][3:])


@unittest.skipIf(LAYOUT.shards == 1, 'a card alone sends nothing')
@v41_small.all_cards
class TransferTests(unittest.TestCase):
    def setUp(self):
        self.engines = self.enterContext(v41_small.ranks(()))
        self.rng = np.random.default_rng(1217)

    def step(self, make, rank, shift=0):
        step = Step(self.engines[rank], make, shift)
        self.addCleanup(step.close)
        return step

    def run_steps(self, steps):
        """Once program by program, which records them, or from the record."""
        for s in [s for s in steps if s.commands.submit()]:
            s.commands.capture()

    def faults(self, steps):
        return [text for s in steps for text in s.engine.edges.direct.faults(s.transfers)]

    def check(self, steps, times=3):
        for n in range(times):
            words = {}
            for s in steps:
                for key, x in s.make.sent.items():
                    words[key] = self.rng.integers(1 << 32, size=tuple(x.shape), dtype='I')
                    v41_small.write(x, words[key])
                for y in s.make.got.values():
                    v41_small.write(y, np.full(tuple(y.shape), 0xdeadbeef, 'I'))
            for s in steps:                         # a sender does not wait for what is still in the queue of the receiver
                for g in s.graphs:
                    g.tt.synchronize_device(g.device)
            self.run_steps(steps)
            self.assertEqual(self.faults(steps), [])
            for s in steps:
                for key, y in s.make.got.items():
                    with self.subTest(key, time=n):
                        part = CASES[key[1]][2]
                        first, size, row, rows = (*part, *(0, None, 0, None)[len(part):])
                        want = np.full(tuple(y.shape), 0xdeadbeef, 'I')
                        size = size or y.shape[1]*4
                        want[row:rows and row+rows, first//4:(first+size)//4] = words[key[:2]].reshape(-1, size//4)
                        np.testing.assert_array_equal(v41_small.read(y), want)

    def test_every_way_and_place(self):
        steps = [self.step(All, rank) for rank in RANKS]
        self.check(steps)
        # A host builds the step anew, so its places move. The other one keeps its record.
        for rank in RANKS:
            steps[rank] = self.step(All, rank, shift=24)
            self.check(steps, times=2)

    def clean(self):
        """The boards as they are when the cards are opened. After a fault the engine is closed, and with it the cards."""
        for e in self.engines:
            for b in e.storage.dev.boards:
                for t in b:
                    v41_small.write(t, np.zeros(tuple(t.shape), 'I'))

    def pair(self, programs):
        """The steps of all ranks in which two cards have these programs, one after the other: ('send' or 'wait', card 0 or 1, kind). 0 is the hub
        of rank 0, 1 the hub of the other rank, or the leaf if there is none."""
        class Pair:
            def __init__(self, edges, rank, *graphs):
                direct, across = edges.direct, LAYOUT.ranks > 1
                mine = {rank: graphs[HUB]} if across else dict(enumerate(graphs))

                def transfer(sender, kind):
                    a, b = (graphs[HUB],)*2 if across else (graphs[sender], graphs[1-sender])
                    x, y = a.temp((kind, 'from'), 4, 512), b.temp((kind, 'to'), 4, 512)
                    return direct.across(a, sender, x if sender == rank else y, kind) if across else direct.beside(a, b, x, y, kind)
                sender = [card if what == 'send' else 1-card for what, card, _ in programs]
                # Both hosts name them in the same order, whatever the order of their programs.
                named = {k: transfer(*k) for k in dict.fromkeys((a, kind) for a, (*_, kind) in zip(sender, programs))}
                for a, (what, card, kind) in zip(sender, programs):
                    if card in mine:
                        getattr(direct, what)(mine[card], named[a, kind])
        self.addCleanup(self.clean)
        self.clean()
        return [self.step(Pair, rank) for rank in RANKS]

    @patch.object(direct_wire, 'LIMIT', 1)
    def test_a_transfer_that_does_not_come(self):
        """The card that waits for it goes on, and so do all that wait for this card. The next step ends as well."""
        names = 'rank 0, card 0', 'rank 1, card 0' if LAYOUT.ranks > 1 else 'rank 0, card 1'
        steps = self.pair([('wait', 1, 'there'), ('send', 1, 'back'), ('wait', 0, 'back'), ('send', 0, 'later'), ('wait', 1, 'later')])
        self.run_steps(steps)
        self.run_steps(steps)
        first, second = sorted(self.faults(steps))
        self.assertIn(f"{names[0]}: 'back' over link 0 ", first)            # it gives up at the same time, or hears of the other one's fault
        self.assertIn(f"{names[1]}: 'there' over link 0 did not come in time (0 there, 0 used", second)

    def test_a_transfer_that_comes_twice(self):
        steps = self.pair([('send', 0, 'x'), ('send', 0, 'x'), ('send', 0, 'y'), ('wait', 1, 'y'), ('wait', 1, 'x')])
        self.run_steps(steps)
        found = self.faults(steps)
        self.assertEqual(len(found), 1, found)
        self.assertIn("'x' over link 0 came again before anyone had used it (2 there, 0 used", found[0])

    @unittest.skipIf(LAYOUT.ranks == 1, 'the list is for the other host')
    @patch.object(direct_wire, 'LIMIT', 1)
    def test_nothing_is_written_without_the_right_list(self):
        def one(sends, *others):
            class One:
                def __init__(self, edges, rank, g, *_):
                    direct = edges.direct
                    for key in others:
                        direct.across(g, 0, g.temp(key, 4, 512), key)
                    self.x = g.temp('x', 4, 512)
                    t = direct.across(g, 0, self.x, 'x')
                    (direct.send if sends else direct.wait)(g, t)
            return One
        for case, other, words in (('no step', (), 'has not begun this step'), ('other transfers', ('a',), 'has a step with other transfers')):
            with self.subTest(case):
                self.addCleanup(self.clean)
                self.clean()
                steps = [self.step(one(True), 0), self.step(one(False, *other), 1)]
                for s, word in zip(steps, (1, 2)):
                    v41_small.write(s.make.x, np.full((4, 512), word, 'I'))
                self.run_steps(steps if other else steps[:1])
                found = self.faults(steps[:1])
                self.assertEqual(len(found), len(direct_wire.LANES[direct_wire.ACROSS, 0]), found)
                self.assertTrue(all(words in text and "'x'" in text for text in found), found)
                self.assertTrue((v41_small.read(steps[1].make.x) == 2).all())


if __name__ == '__main__':
    unittest.main()
