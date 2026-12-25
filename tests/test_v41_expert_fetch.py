"""Experts that borrowed cores bring from the RAM of the host beside the programs (rapidtt/v41/expert_fetch.py).

    tools/sim 1 -m unittest tests.test_v41_expert_fetch
    bin/rapidtt python -m tests.on_cards tests.test_v41_expert_fetch.Copies                          # or --cards 2, or one card of each of two hosts
    bin/rapidtt python -m tests.on_cards tests.test_v41_expert_fetch.Speed                           # "layout": "1x1" in config/active.json, and nobody else on the host"""
from collections import defaultdict, deque
import os
import time
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.nn.launch import Launch
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.rows import line
from rapidtt.nn.weights import TILE_BYTES, Part
from rapidtt.v41 import expert_packets
from rapidtt.v41.expert_fetch import POSTED, RECORDS, Fetch
from rapidtt.v41.host_pages import WeightPages, segments
from rapidtt.weight_dma import DMASegments
from tests.on_cards import cards
from tests.test_nn_matrix import get

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
MATRIX, WIRE, LUT, PAGE = expert_packets.matrix_bytes(expert_packets.TI), expert_packets.PITCH[expert_packets.TI], expert_packets.LUT, expert_packets.WARM_PACKETS['tb1920']
PAGES, MOST, SOIL = expert_packets.PAGES+8, 48, 0xee            # of a home; records for a program at most (aside_ask.cpp); what is in a home before
NONE = 2**32-1
SHAPES = ((3, 8, 1), (3, 14, 1), (2, 14, 2))                # cores, loads, requests of a load: the first one is what Fetch takes
HOG = 4 if SIMULATED else 20                                    # bursts that a core reads on each NoC in aside_hog.cpp


class FirstCard:
    """What WeightPages does, for one card of several that are one mesh."""
    def __init__(self, tt, mesh, private):
        if not private:
            raise unittest.SkipTest('the simulator has no RAM of a host to pin')
        self.tt, self.card = tt, SimpleNamespace(get_device_ids=lambda: mesh.get_device_ids()[:1])

    def reserve(self, sizes, segment_bytes):
        lengths, _, self.places = segments(sizes, segment_bytes)
        self.memory = DMASegments(self.tt, self.card, lengths, 24 << 6 | 19)            # where PCIe is in the NoC
        self.table = self.memory.table

    def add(self, data):
        segment, offset, _ = self.places.popleft()
        self.memory.add(segment, offset, data)

    def close(self):
        self.memory.close()


class Fetched(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1792)
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        self.tt, self.mesh, self.at = c.tt, c.mesh, divmod(c.first, c.shape[1])         # the first card of this host reads its RAM

    def ram(self, experts, segment):
        """Random experts in the RAM of the host, so many in a segment. Matrix m is matrix m%3 of an expert."""
        self.data = self.rng.integers(0, 2**32, (3*experts, MATRIX//4), '<u4').view('u1')
        self.per = 3*segment
        self.pages = pages = (WeightPages if self.cards.n == 1 else FirstCard)(self.tt, self.mesh, private=not SIMULATED)
        self.addCleanup(pages.close)
        pages.reserve([3*MATRIX]*experts, segment_bytes=segment*3*MATRIX)
        for e in range(experts):
            pages.add(self.data[3*e:3*e+3].reshape(-1))
        self.meta = pages.finish() if self.cards.n == 1 else self.cards.put(pages.table, self.tt.uint32, layout=self.tt.ROW_MAJOR_LAYOUT)
        self.segments = -(-experts//segment)

    def homes(self, count):
        """Homes of matrices in GDDR, with dirt in them."""
        dirt = np.full((PAGES, PAGE), SOIL, 'u1').view('<u4')
        homes = [self.cards.put(dirt, self.tt.uint32, layout=self.tt.ROW_MAJOR_LAYOUT) for _ in range(count)]
        self.tt.synchronize_device(self.mesh)               # the copies do not wait for what is in the queue of the programs
        return homes

    def fetch(self, **how):
        f = Fetch(self.tt, self.mesh, self.meta, self.segments, at=self.at, **how)
        self.addCleanup(f.close)                            # before the pages and the card
        return f

    def record(self, matrix, home):
        return matrix//self.per+1, matrix % self.per*MATRIX, home.buffer_address(), expert_packets.WIDTHS[matrix % 3]

    def some(self, homes):
        """Another matrix for each home."""
        return self.rng.choice(len(self.data), len(homes), replace=False)

    def program(self, fetch, count, check):
        """aside_ask.cpp as a recorded program. Returns run(records) -> what each core has found."""
        if self.cards.n > 1:
            self.skipTest('the same program runs on all cards, but only one has somebody to ask')
        tt, c = self.tt, self.cards
        listed, found = (c.put(np.zeros((n, words), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT) for n, words in ((1, 256), (110, 64)))
        p = Launch(c)
        cores = p.all if check else range(1)
        p.buffer(0, cores, 'uint32', 1, page=-(-(1024+64+64+64+256+2*(14*WIRE+LUT))//64)*64)
        p.move('../../tests/aside_ask', cores, common=[fetch.queue, *(t.buffer_address() for t in (listed, self.meta, found)),
                                                       *(x | y << 16 for x, y in fetch.places)], check=check, bringers=len(fetch.places), all=110)
        first = int(fetch.aside.read(0, fetch.queue+POSTED)[0])

        def fill(records):
            nonlocal first
            words = np.zeros((1, 256), '<u4')
            words[0, :2] = first, len(records)
            words[0, 4:4+4*len(records)] = np.array(records, '<u4').reshape(-1)
            c.fill(listed, words)
            first = first+len(records) & NONE
        fill(())
        p.run(listed, self.meta, found)               # it waits for nothing
        trace = tt.begin_trace_capture(self.mesh, cq_id=0)
        p.run(listed, self.meta, found)
        tt.end_trace_capture(self.mesh, trace, cq_id=0)
        self.addCleanup(lambda: tt.release_trace(self.mesh, trace))

        def run(records):
            fill(records)
            tt.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
            return c.read(found)[0]
        return run

    def product(self):
        """A program that the GDDR decides, 8 rows and a matrix of 37 MB, and the sum over the cards behind it."""
        class Weights:
            def format(self, name):
                return 'bfp4'

            def shape(self, name):
                return 32*shape[0], 32*shape[1]

            def part(self, *_):
                tiles = np.random.default_rng(0).integers(0, 8, (shape[0]*shape[1], TILE_BYTES['bfp4']), 'u1')
                tiles[:, :64] = 120                         # the exponents: about 1/128
                return Part(self.shape(''), tiles.reshape(-1))
        tt, shape = self.tt, (16, 24) if SIMULATED else (208, 312)
        net = Matrix(self.cards, Weights(), [Block('up', None)])
        a = np.random.default_rng(0).standard_normal((1, 1, 8, 32*shape[0]), 'f')
        x = tt.Tensor(a, tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((8, 32))).to(self.mesh, line(self.cards, 32*shape[0], 8))
        self.cards.sum(net.step(x))
        trace = tt.begin_trace_capture(self.mesh, cq_id=0)
        y = self.cards.sum(net.step(x))
        tt.end_trace_capture(self.mesh, trace, cq_id=0)
        self.addCleanup(lambda: tt.release_trace(self.mesh, trace))
        return (lambda: tt.execute_trace(self.mesh, trace, cq_id=0, blocking=False)), (lambda: get(self.cards, y)[0].copy())


class Copies(Fetched):
    def check(self, matrix, home):
        """Every packet is in the page that it has in a home from the disk (rocket.NativeStore.compact), and the dictionary is in each bank."""
        got, wire = self.cards.read(home)[0].view('u1').reshape(PAGES, PAGE), self.data[matrix]
        want = np.full((PAGES, PAGE), SOIL, 'u1')
        want[expert_packets.swizzle(expert_packets.WIDTHS[matrix % 3]), :WIRE] = wire[:-LUT].reshape(expert_packets.PAGES, WIRE)
        want[expert_packets.PAGES:, :LUT] = wire[-LUT:]
        self.assertTrue(np.array_equal(got, want), f'matrix {matrix}: pages {np.flatnonzero((got != want).any(1))[:20]} are wrong')

    def rounds(self, fetch, homes, rounds, meanwhile=lambda: None):
        """Each round fills all homes with other matrices."""
        for _ in range(rounds):
            which = self.some(homes)
            fetch.post([self.record(m, h) for m, h in zip(which, homes)])
            meanwhile()
            fetch.wait()
            for m, h in zip(which, homes):
                self.check(m, h)

    def test_pages(self):
        """Byte for byte, whoever copies, for all three kinds of matrices, from several segments. Stopped and started again, with the numbers of the
        records about to begin again."""
        self.ram(4, segment=3)
        homes = self.homes(4 if SIMULATED else 12)
        for how in (dict(cores=3, loads=8, together=1), dict(cores=1, loads=4, together=2), dict(cores=2, loads=2, together=8)):
            fetch = self.fetch(first=2**32-6, **how)
            self.rounds(fetch, homes, 2 if SIMULATED else 24)
            fetch.close()
            print(f'{how}: {len(homes)*(2 if SIMULATED else 24)} matrices are right', flush=True)

    def test_beside_programs(self):
        """While the programs of a trace run, both are right."""
        self.ram(4, segment=4)
        homes, fetch, (play, read) = self.homes(3 if SIMULATED else 12), self.fetch(), self.product()
        play()
        want = read()

        def meanwhile():
            for _ in range(2 if SIMULATED else 60):
                play()
        for _ in range(1 if SIMULATED else 20):
            self.rounds(fetch, homes, 1, meanwhile)
            np.testing.assert_array_equal(read(), want)

    def test_asked_by_a_program(self):
        """A recorded program asks, and all of its cores look at what comes at once. The ring goes around some times."""
        self.ram(3 if SIMULATED else 66, segment=2 if SIMULATED else 16)
        homes, fetch = self.homes(4 if SIMULATED else MOST), self.fetch(first=2**32-6)
        run, wrong, rounds = self.program(fetch, len(homes), check=1), 0, 2 if SIMULATED else 30
        for _ in range(rounds):
            found = run([self.record(m, h) for m, h in zip(self.some(homes), homes)])
            wrong += int(found[:, 0].sum())
            self.assertFalse(found[:, 1].any(), 'refused')
        print(f'{rounds*len(homes)} matrices, {rounds*len(homes)*MATRIX/1e9:.1f} GB: {wrong} words are wrong', flush=True)
        self.assertEqual(wrong, 0)
        self.assertEqual(fetch.left(), 0)

    def test_closed_in_between(self):
        """What has not begun does not come. The next Fetch begins anew."""
        self.ram(4, segment=4)
        homes = self.homes(3 if SIMULATED else 12)
        for _ in range(1 if SIMULATED else 10):
            fetch = self.fetch()
            fetch.post([self.record(m, h) for m, h in zip(self.some(homes), homes)]*(1 if SIMULATED else 20))
            fetch.close()
            fetch = self.fetch()
            self.rounds(fetch, homes, 1)
            fetch.close()

    def test_refused(self):
        """A matrix that is not there, or a home that cannot be, gets nothing, and everybody can see it."""
        self.ram(1, segment=1)
        home, = self.homes(1)
        good = self.record(0, home)
        for bad in (0, *good[1:]), (2, *good[1:]), (good[0], 2*MATRIX+64, *good[2:]), (*good[:2], 0, 20), (*good[:3], 0):
            fetch = self.fetch()
            self.assertEqual(fetch.aside.read(0, fetch.arrivals, 4).tolist(), [0]*4)
            fetch.post([bad])
            with self.assertRaisesRegex(RuntimeError, 'a matrix was asked for that is not in the RAM of the host, or for a home that cannot be'):
                fetch.wait()
            fetch.close()
        self.assertTrue((self.cards.read(home)[0].view('u1') == SOIL).all())


class Speed(Fetched):
    """How fast the copies are alone and beside programs that take all that the GDDR gives, and what those lose. The kinds take turns, for the RAM
    is not equally fast at all times. In the simulator it only shows that it runs."""
    def test_beside_programs(self):
        experts, segment, turns = (2, 2, 1) if SIMULATED else (66, 16, 20)
        self.ram(experts, segment)
        self.there = self.homes(6 if SIMULATED else MOST)
        plays, sizes = (self.hog(), self.product()[0]), (110*2*HOG*10*PAGE, 208*312*TILE_BYTES['bfp4'])
        found, alone = defaultdict(list), []
        for play in plays:
            self.beside(play)
        for _ in range(turns):
            for shape in SHAPES[:1] if SIMULATED else SHAPES:
                fetch = self.fetch(**dict(zip(('cores', 'loads', 'together'), shape)))
                records = self.records(RECORDS)
                for i in range(shape[0]):                   # the ring is full from here on, and more() only a number
                    fetch.aside.write(i, fetch.queue, np.array(records, '<u4').reshape(-1))
                alone.append([self.beside(play) for play in plays])
                some = [x for play in plays for x in self.beside(play, fetch)]
                found[shape].append((*some, self.quiet(fetch), *self.arrival(fetch, experts)))
                fetch.close()
        alone = np.median(alone, 0)
        print('A program that only reads GDDR takes {:.1f} us alone ({:.0f} GB/s), and a product {:.1f} us ({:.0f} GB/s)'.format(
            *(x for us, size in zip(alone, sizes) for x in (us, size/us/1e3))), flush=True)
        for shape, rows in found.items():
            us, rate, least, us2, rate2, least2, quiet, posted, one, two, three = np.median(rows, 0)
            print('| {} cores, {} loads of {} |'.format(*shape), f'{quiet:.1f} GB/s alone; posted after {posted:.2f} us, there after {one:.1f}, '
                  f'{two:.1f}, {three:.1f} us | {rate:.1f} beside the first program, which takes {100*(us/alone[0]-1):.1f} % longer then | '
                  f'{rate2:.1f} beside the second, {100*(us2/alone[1]-1):.1f} % | {min(least, least2):.0f} or more were waiting |', flush=True)

    def hog(self):
        """A program that only reads GDDR, as fast as it comes (aside_hog.cpp)."""
        tt, c, pages = self.tt, self.cards, 1024 if SIMULATED else 32768
        weights, out = (c.put(np.zeros((n, words), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT) for n, words in ((pages, PAGE//4), (1, 16)))
        p = Launch(c)
        p.buffer(0, p.all, 'uint32', 1, page=2*2*10*PAGE)
        for noc in 0, 1:
            p.move('../../tests/aside_hog', p.all, noc=noc, common=[weights.buffer_address()], pages=pages, bursts=HOG)
        p.run(weights, out)
        trace = tt.begin_trace_capture(self.mesh, cq_id=0)
        p.run(weights, out)
        tt.end_trace_capture(self.mesh, trace, cq_id=0)
        self.addCleanup(lambda: tt.release_trace(self.mesh, trace))
        return lambda: (weights, out) and tt.execute_trace(self.mesh, trace, cq_id=0, blocking=False)

    def records(self, count):
        which = [int(m) for _ in range(-(-count//len(self.there))) for m in self.some(self.there)]
        return [self.record(m, home) for m, home in zip(which, self.there*count)][:count]

    def more(self, fetch, count):
        """The next so many records of the ring. The host takes longer to write records than the cores to copy."""
        posted = int(fetch.aside.read(0, fetch.queue+POSTED)[0])+count
        for i in range(len(fetch.places)):
            fetch.aside.write(i, fetch.queue+POSTED, [posted])

    def beside(self, play, fetch=None):
        """us of a program, one behind the other. With fetch: GB/s of the copies meanwhile, and how few of them were waiting."""
        tt, events, least, copied, (groups, group) = self.tt, deque(), RECORDS, 0, (2, 2) if SIMULATED else (12, 40)
        some = 12 if SIMULATED else RECORDS//2

        def feed():
            nonlocal copied
            if fetch and fetch.left() <= some:
                self.more(fetch, some)
                copied += some
        feed()
        play()
        start = time.perf_counter()
        if fetch:
            copied = fetch.left()
        for _ in range(groups):
            for i in range(group):
                play()
                if i % 5 == 0:
                    feed()
            events.append(tt.record_event(self.mesh, 0))
            if len(events) > 2:
                tt.event_synchronize(events.popleft())
            least = min(least, fetch.left()) if fetch else 0
        tt.event_synchronize(events[-1])
        took = time.perf_counter()-start
        us = 1e6*took/(groups*group+1)
        return (us, (copied-fetch.left())*MATRIX/took/1e9, least) if fetch else us

    def quiet(self, fetch, count=12 if SIMULATED else 240):
        """GB/s with nothing beside the copies."""
        fetch.wait()
        self.more(fetch, count)
        fetch.wait(count-8)
        start = time.perf_counter()
        fetch.wait()
        return (count-8)*MATRIX/(time.perf_counter()-start)/1e9

    def arrival(self, fetch, experts):
        """us from the question for the three matrices of an expert, by a program, until it is posted, and until each of them is there."""
        ask, some = self.program(fetch, 3, check=0), self.rng.integers(experts, size=1 if SIMULATED else 8)
        return np.median([ask([self.record(3*int(e)+i, self.there[i]) for i in range(3)])[0, 2:6]/1350 for e in some], 0)


if __name__ == '__main__':
    unittest.main()
