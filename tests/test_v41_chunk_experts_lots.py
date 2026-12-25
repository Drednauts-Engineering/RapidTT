"""Who asks for the experts of the next layer in a chunk on two hosts with two cards each, and when (chunk_experts_host.admit, chunk_experts.admit, chunk_expert_fetch.Lots)."""
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from rapidtt.v41 import chunk_experts, chunk_experts_host
from rapidtt.v41.chunk_expert_fetch import EXPERTS, LAYERS, Lots, share
from rapidtt.v41.chunk_expert_products import LEFT, TOP_K
from rapidtt.v41.chunk_layer_four import LAST, N


def admit(p, parts, left=(0, 0), live=None, said=None):
    """chunk_experts_host.admit() for a layer. parts: {name: what happens when the host queues it}. left: results for which the first pass of a card has no room. live:
    those that it has. said: gets what the host says to the other one."""
    tt, ep, tables = mock.Mock(), [], []
    commands = {name: NS(submit=parts.get(name, lambda: None)) for name in ('tables', 'experts', 'back', 'ask', 'second 0', 'second 1')}
    for card, more in enumerate(left):
        table = np.zeros((10, 256), 'I')
        table[0, 248:] = 0, live[card] if live else (N*TOP_K//4-more) % (1 << 32), 0, 9, 0, 0, 0, chunk_experts.SIG
        table[0, LEFT] = more
        tables.append(NS(to_numpy=lambda table=table: table))
        ep.append(NS(card=card, rank=0, tt=tt, device=card, locals={'jobs.work': np.zeros((10, 256), 'I')}))
    three = [commands[k] for k in ('tables', 'experts', 'back')]
    a = NS(ep=ep, ask=commands['ask'], commands=NS(tables=three[0], experts=three[1], back=three[2], parts=three, second=[commands['second 0'], commands['second 1']]))
    said = [] if said is None else said
    words = mock.Mock(**{'both.side_effect': lambda stage, flag: (said.append(flag) or flag, 0)})
    with (mock.patch.object(chunk_experts, 'admission', lambda *_: a), mock.patch.object(chunk_experts_host, 'admission', lambda *_: a),
          mock.patch.object(chunk_experts, '_host', lambda *_: (tables.pop(0), None)),
          mock.patch.object(chunk_experts, 'quarters', lambda *_: parts.get('quarters', lambda: None)())):
        chunk_experts_host.admit(NS(device=NS(tt=tt), chunk_fill=None), p, words)


class Asks(unittest.TestCase):
    def queued(self, layer, left=(0, 0), then=False, lots=True, short=False):
        done, names = [], ('tables', 'experts', 'back', 'ask', 'second 0', 'second 1', 'quarters')
        first = NS(submit=lambda: done.append('first'))
        p = NS(layer=layer, short=short, experts=None, chunk=NS(lots=NS(then=NS(first=first) if then else None) if lots else None))
        admit(p, {name: lambda name=name: done.append(name) for name in names}, left)
        return done

    def test_the_way_back_asks(self):
        self.assertEqual(self.queued(3), ['tables', 'experts', 'back'])
        self.assertEqual(self.queued(3, (5, 0)), ['tables', 'experts', 'second 0', 'back'])

    def test_no_room_for_all_results(self):
        """The way back of all rows has not run, so its program has not asked."""
        self.assertEqual(self.queued(3, (chunk_experts.ROOM+1, 0)), ['tables', 'experts', 'quarters', 'ask'])

    def test_the_last_layer(self):
        """Its homes are for the first layer of the next chunk, if there is one that takes them. Its own `ask` has no program."""
        for short in False, True:
            with self.subTest(short=short):
                self.assertEqual(self.queued(LAST-1, short=short), ['tables', 'experts', 'back'])
                self.assertEqual(self.queued(LAST-1, short=short, then=True), ['tables', 'experts', 'back', 'first'])
                self.assertEqual(self.queued(LAST-1, short=short, lots=False), ['tables', 'experts', 'back'])
        self.assertEqual(self.queued(LAST-1, (0, chunk_experts.ROOM+1), then=True), ['tables', 'experts', 'quarters', 'ask', 'first'])


def divide(experts):
    """v41_chunk_expert_jobs.cpp: (results of the first pass over a card's experts, those that it leaves). experts: the results of each one."""
    room = chunk_experts.ROOM
    for n in sorted(experts, key=lambda n: n <= chunk_experts.ROOM//6):       # the busy ones first
        room -= n if n <= room else 0
    return chunk_experts.ROOM-room, sum(experts)-chunk_experts.ROOM+room


class TwoHosts(unittest.TestCase):
    """Only the host of a card knows whether it has more results than two passes hold. Then the rows of all cards come a quarter at a time, over other links. So
    the hosts have to speak about it in the same layers, and in all where this can be."""
    def one(self, hosts):
        """hosts: the experts of each of their two cards."""
        spoken = []
        for cards in hosts:
            live, left = zip(*map(divide, cards))
            done, said = [], []
            p = NS(layer=3, short=False, experts=None, chunk=NS(lots=None))
            admit(p, {name: lambda name=name: done.append(name) for name in ('quarters', 'back')}, left, live, said)
            self.assertLessEqual(len(said), 1)
            spoken.append((len(said), 'quarters' in done))
        (asked, full), (too, other) = spoken
        self.assertEqual(asked, too)
        self.assertTrue(asked or not (full or other))
        return asked, full or other

    def test_busy_experts(self):
        """Three of them do not fit beside each other, and two passes have no room for what is left. There would be if the first one were full."""
        rest = N*TOP_K-17500
        self.assertEqual(self.one((([4000, 3600, 3550, 3400, 2950], []), ([64]*(rest//128), [64]*(rest//128)+[rest % 128]))), (1, True))

    def test_any(self):
        rng, seen = np.random.default_rng(1224), set()
        for _ in range(300):
            wanted = rng.permutation(384)
            shares = rng.dirichlet(np.full(384, 10.**rng.uniform(-2, .5)))
            some = np.minimum(rng.multinomial(N*TOP_K, shares), N)
            while (more := N*TOP_K-some.sum()):                                 # nobody has more results than there are rows
                some += rng.multinomial(more, np.where(some < N, 1, 0)/np.count_nonzero(some < N))
                some = np.minimum(some, N)
            cuts = np.sort(rng.integers(0, 385, 3))
            cards = [[int(n) for n in some[ids] if n] for ids in np.split(wanted, cuts)]
            seen.add(self.one((cards[:2], cards[2:])))
        self.assertEqual(seen, {(0, False), (1, False), (1, True)})


class Homes(unittest.TestCase):
    """Whatever chunks come behind each other: the experts of a layer are in its homes when its programs read them. What the plans of a layer have
    (chunk_layer_four.admission) is written down here; who begins, asks for the first layer, and gives the homes back is the engine's own."""
    def setUp(self):
        self.rng = rng = np.random.default_rng(1013)
        ram = {(l, int(e)) for l in LAYERS for e in rng.choice(range(0, EXPERTS, 2), rng.integers(40, 90), replace=False)}
        places = iter(range(64, 1 << 30, 64))
        slots = {l: [(e, *(next(places) for _ in range(3))) for e in range(0, 40, 2)] for l in range(8)}
        _, lots = share(0, ram, slots)
        self.there, self.tickets, self.uses = {}, {}, 0
        whole = self.whole = self.make(lots, 1025)
        whole.few = {rows: self.make({key: dict(list(lot.items())[:most]) for key, lot in lots.items()}, rows) for rows, most in ((512, 40), (1024, 64))}
        whole._empty = lambda own: self.there.clear()
        self.chunk = NS(lots=whole)

    def make(self, lots, enough):
        some = Lots.__new__(Lots)
        some.lots, some.enough, some.few, some.first = lots, enough, {}, NS(submit=lambda: self.ask(some, 0))
        return some

    def ask(self, lots, layer):
        self.tickets[id(lots)] = layer
        self.there.update({home: (layer, eid) for eid, home in lots.lots[layer, 0].items()})

    def use(self, lots, layer):
        self.assertEqual(self.tickets.get(id(lots)), layer, 'v41_chunk_expert_wait.cpp: nobody has asked for this lot')
        for eid, home in lots.lots[layer, 0].items():
            self.assertEqual(self.there.get(home), (layer, eid))
        self.uses += 1

    def read(self, chunks, stop=None):
        """A prompt. stop: (chunk, layer) before which nobody wants it any more."""
        self.whole.begin(chunks[0])
        for i, rows in enumerate(chunks):
            self.whole.chunk(rows, [(0, n) for n in chunks[i+1:]])
            plan = next((n for n in (512, 1024) if rows is not None and rows <= n), N)
            for layer in range(LAST):
                if (i, layer) == stop:
                    return self.whole.give_back()
                lots, full = self.chunk.lots.of_rows(plan), plan == N and self.rng.random() < .1
                asks = lambda lots=lots, layer=layer: layer+1 < LAST and self.ask(lots, layer+1)
                admit(NS(layer=layer, short=plan < N, experts=None, chunk=self.chunk),
                      dict(experts=lambda lots=lots, layer=layer: self.use(lots, layer), back=asks, ask=asks), (chunk_experts.ROOM+1, 0) if full else (0, 0))
        self.whole.give_back()

    def test_prompts(self):
        for chunks in ([None], [300], [700], [2000], [None, None, 300], [300, None], [700, 300, None, 700], [None, 1025], [512, 512], [1024, 513, None]):
            with self.subTest(chunks=chunks):
                self.uses = 0
                self.read(chunks)
                self.assertEqual(self.uses, LAST*len(chunks))

    def test_many_prompts(self):
        for _ in range(40):
            chunks = [None if n > 3000 else int(n) for n in self.rng.integers(130, 5000, self.rng.integers(1, 5))]
            stop = (int(self.rng.integers(len(chunks))), int(self.rng.integers(LAST))) if self.rng.random() < .3 else None
            with self.subTest(chunks=chunks, stop=stop):
                self.read(chunks, stop)


if __name__ == '__main__':
    unittest.main()
