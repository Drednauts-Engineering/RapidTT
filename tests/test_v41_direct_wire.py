"""Transfers straight into the memory of another card (kernels/v41_direct_wire.hpp): are all pages there when the flag is, and how long does it take?

    tools/sim 4 -m unittest tests.test_v41_direct_wire
    and on the four cards of two hosts: tests.test_v41_direct_wire"""
from itertools import product
import os
import time
import unittest

import numpy as np

from rapidtt.nn.launch import Launch
from rapidtt.nn.rows import everywhere
from tests.on_cards import cards

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
WORDS, OUT, WAY, BIG = 64, 32, 48, 4096                             # as in direct_wire.cpp. BIG: pages of 8 KiB
WRITTEN = 0x5a5a5a5a                                                # what a load writes
WAYS = {'to the other card of the host': (0, (7, 15)), 'to the other host': (1, (3, 13))}       # links, and the cores of the two lanes
SIZES = (1, 2, 3, 5, 6, 16, 18, 30, 32, 60)


class DirectWire(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = c = cards(trace_bytes=16 << 20)
        cls.addClassCleanup(c.close)
        if c.n == 1:
            raise unittest.SkipTest('one card')
        cls.area, cls.number, cls.big = everywhere(c, WORDS), 0, None
        c.fill(cls.area, *(np.broadcast_to(cls.words(c, card), (c.grid.x*c.grid.y, WORDS)) for card in range(c.first, c.first+c.per_host)))
        rows = lambda a: c.put(a, c.tt.uint32, layout=c.tt.ROW_MAJOR_LAYOUT)
        cls.pattern = np.random.default_rng(1).integers(0, 1 << 32, (max(SIZES), 512), '<u4')
        cls.source, cls.target, cls.apart = rows(cls.pattern), rows(np.zeros_like(cls.pattern)), rows(np.zeros((max(SIZES), 1024), '<u4'))

    @staticmethod
    def words(c, card):
        """The area of a card, with its ways to the others."""
        tt, (down, across), (y, x), words = c.tt, c.shape, divmod(card, c.shape[1]), np.zeros(WORDS, '<u4')
        for way, to in enumerate([(y, 1-x)]*(across > 1)+[(1-y, x)]*(down > 1)):
            here, there = (c.mesh.get_fabric_node_id(tt.MeshCoordinate(*at)) for at in ((y, x), to))
            channels = (tt.setup_fabric_connection(c.mesh, here, there, lane, tt.ProgramDescriptor(), tt.CoreCoord(0, 0))[0] for lane in range(2))
            words[WAY+4*way:][:4] = there.chip_id, int(there.mesh_id), *channels
        return words

    def ways(self):
        across, down = self.cards.shape[1] > 1, self.cards.shape[0] > 1
        for name, (way, lanes) in WAYS.items():
            if (across, down)[way]:
                yield name, way if across else 0, lanes, (1, self.cards.shape[1])[way]

    def launch(self, way, lanes, other, pages, rounds, sender=0, seats=6, check=False, load=0, both=False, once=False, answer=False, writes=False):
        """load: a bit for each card whose other cores read the GDDR as fast as they can, or write into the rows in which the pages come (writes).
        answer: B answers with a flag, not with pages."""
        c, p = self.cards, Launch(self.cards)
        type(self).number += 1
        what = dict(seats=seats, way=way, a=0, b=other, lane0=lanes[0], lane1=lanes[1], check=check, both=both, once=once,
                    answer=answer, load=len(p.all) if load else 0, big=BIG, writes=WRITTEN if writes else 0)
        io = [c.number, self.area, self.source, self.apart if writes else self.target]
        common = [t.buffer_address() for t in io]+[pages, rounds, self.number, load]
        p.buffer(0, lanes, 'uint32', 2*seats, page=2048)
        p.buffer(1, lanes, 'uint32', 1, page=2048)
        if load:
            if self.big is None:
                type(self).big = c.put(np.zeros((BIG, 2048), '<u4'), c.tt.uint32, layout=c.tt.ROW_MAJOR_LAYOUT)
            io.append(self.big)
            common.append(self.big.buffer_address())
            rest = [i for i in p.all if i not in lanes]
            for noc in 0, 1:
                p.buffer(2+noc, rest, 'uint32', 4, page=8192)
                p.move('../../tests/direct_wire', rest, noc, common=common, kind=2, **what)
        p.move('../../tests/direct_wire', lanes, 1-sender, common=common, kind=0, **what)
        p.move('../../tests/direct_wire', lanes, sender, common=common, kind=1, **what)
        p.run(*io, io[3])

    def run_it(self, way, lanes, *a, **kw):
        """[card of this host, lane]: clocks of the sender, clocks until the answer, those of the slowest round, errors, flags (direct_wire.cpp)."""
        self.launch(way, lanes, *a, **kw)
        out = np.stack(self.cards.read(self.area))
        self.reads = out[:, :, OUT+8:OUT+10].sum((1, 2))*8192       # bytes, of a load
        out = out[:, list(lanes), OUT:].astype('i8')
        return np.stack([out[..., 0]+(out[..., 1] << 32), out[..., 2]+(out[..., 3] << 32), *np.moveaxis(out[..., 4:7], -1, 0)], -1)

    def test_the_pages_are_there_when_the_flag_is(self):
        """Every round has other words in every page. The receiver looks at them as soon as it sees the flag."""
        many = 3 if SIMULATED else 2000
        for name, way, lanes, other in self.ways():
            for sender in (1,) if SIMULATED else (0, 1):
                for pages in SIZES[:6] if SIMULATED else SIZES:
                    for both, answer in (False, False), (True, False), (False, True):
                        with self.subTest(name, pages=pages, both=both, answer=answer, sender=sender):
                            out = self.run_it(way, lanes, other, pages, many, sender, check=True, both=both, answer=answer)
                            for card in range(self.cards.per_host):
                                if self.cards.first+card in (0, other):
                                    got = out[card, :min(pages, 2)]
                                    self.assertEqual(got[:, 3].tolist(), [0]*len(got), 'words that were not there')
                                    self.assertEqual(got[:, 4].tolist(), [many]*len(got), 'flags')
                            # all words but the five of each page that change
                            want = self.pattern[:pages].copy()
                            for card, a in enumerate(self.cards.read(self.target)):
                                if self.cards.first+card in (0, other):
                                    keep = np.setdiff1d(np.arange(512), (0, 101, 202, 307, 511))
                                    np.testing.assert_array_equal(a[:pages][:, keep], want[:, keep])

    @unittest.skipIf(SIMULATED, 'a simulator has no load')
    def test_beside_a_busy_memory(self):
        """The other cores of the cards read the GDDR as fast as they can, on both NoCs, or write there. No page may come late, and no card may stop. A read
        takes 15 us then, and a checked round trip .7 ms: a program must be over long before the host gives up, after 15 s."""
        n, many = 1000, 10
        for name, way, lanes, other in self.ways():
            for writes, load in product((False, True), (1 << other, 1 | 1 << other)):
                with self.subTest(name, load=load, writes=writes):
                    slow, there = 0, [card for card in range(self.cards.per_host) if self.cards.first+card in (0, other)]
                    self.cards.meet()                       # a host that has no card in the one before must not wait for the other for so long
                    for _ in range(many):
                        start = time.perf_counter()
                        out = self.run_it(way, lanes, other, 30, n, check=True, load=load, answer=load != (1 | 1 << other), writes=writes)
                        slow = max(slow, time.perf_counter()-start)
                        for card in there:
                            self.assertEqual(out[card, :, 3:].tolist(), [[0, n]]*2)
                    for card in there if writes else ():
                        if load >> self.cards.first+card & 1:
                            self.assertTrue((self.cards.read(self.apart)[card][:30, 512:] == WRITTEN).all())
                    print(f'{name}, load {load:04b}{", which writes" if writes else ""}: {n*many:,} checked round trips, no page late; '
                          f'the longest program {slow:.1f} s', flush=True)

    @unittest.skipIf(SIMULATED, 'a simulator has no load')
    def test_landing(self):
        """us until the pages and the flag are in a card that is idle or busy. The answer is only a flag: half of a round trip of flags is taken off."""
        first, n = self.cards.first == 0, 500
        for name, way, lanes, other in self.ways():
            for pages in 2, 4, 18, 30, 60:
                idle, busy = (self.run_it(way, lanes, other, pages, n, load=load, answer=True) for load in (0, 1 << other))
                if first:
                    print(f'landing {name} | {pages} | idle {idle[0, :, 1].max()/1350/n:.2f}, slowest {idle[0, :, 2].max()/1350:.1f} | '
                          f'busy {busy[0, :, 1].max()/1350/n:.2f}, slowest {busy[0, :, 2].max()/1350:.1f} (there and the flag back)', flush=True)

    @unittest.skipIf(SIMULATED, 'a simulator has no time')
    def test_speed(self):
        """us of the kernels. A program takes about .7 us more, for it has to start and to be reported."""
        first, n = self.cards.first == 0, 1000                      # card 0 has the clocks
        us = lambda out, i, by=n: out[0, :, i].max()/1350/by
        if first:
            print('\nway | pages | sender on NoC | packets on the way | the sender is busy | there and back, half of it | slowest | both at once |'
                  ' beside a busy memory, its sender')
        for name, way, lanes, other in self.ways():
            for sender, seats, sizes in (1, 6, (1, 6, 16, 18, 30, 32, 60)), (0, 6, (18, 30, 60)), (1, 3, (30, 60)), (1, 12, (30, 60)):
                for pages in sizes:
                    what = way, lanes, other, pages, n, sender, seats
                    alone, both, busy = self.run_it(*what), self.run_it(*what, both=True), self.run_it(*what, load=15)
                    if first:
                        print(f'{name} | {pages} | {sender} | {seats} | {us(alone, 0):.2f} | {us(alone, 1)/2:.2f} | {us(alone, 2, 2):.2f} | {us(both, 1):.2f} | '
                              f'{us(busy, 1)/2:.2f}, {us(busy, 0):.2f}', flush=True)

    @unittest.skipIf(SIMULATED, 'a simulator has no time')
    def test_programs(self):
        """The whole programs, by the clock of the dispatcher: card 0 sends once, the other card waits."""
        from tools import measure
        tt, mesh = self.cards.tt, self.cards.mesh
        for name, way, lanes, other in self.ways():
            for pages in 18, 30, 60:
                self.launch(way, lanes, other, pages, 1, once=True)
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                self.launch(way, lanes, other, pages, 1, once=True)
                tt.end_trace_capture(mesh, trace, cq_id=0)
                measure.step(self.cards, f'{name}, {pages} pages', lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=True), times=200)
                tt.release_trace(mesh, trace)


if __name__ == '__main__':
    unittest.main()
