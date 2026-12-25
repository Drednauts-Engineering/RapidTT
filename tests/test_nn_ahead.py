"""Weights that the memory pushes ahead (nn/ahead.py), against the same matrices when the cores read them:
bin/rapidtt python -m tests.on_cards tests.test_nn_ahead [--cards 2], or on the four cards of two hosts.
The simulator has no cores in the memory. There all matrices are read, and the test is about how they stand in it."""
from collections import Counter
from math import inf
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import unittest

import numpy as np

from types import SimpleNamespace as NS

from rapidtt.nn.ahead import Ahead, Own, Ring, best, fitting, matrices_of, pieces, places, queue, timeline, whole, with_experts
from rapidtt.nn.cards import Recording
from rapidtt.nn.engine import Program
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.weights import Weights, Writer
from tests.on_cards import cards
from tests.test_nn_matrix import bf16, get, on_host, put

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
WIDE = 32*32                                            # a line has two tiles on each of 16 cores
LAYERS = 3


class Places(unittest.TestCase):
    def test_places(self):
        """Blocks of 6 stand at 0, 6, 12, 18 in a ring of 25, and those of 8 at 0, 8, 16."""
        # 18 + 6 is 24, the end: 25 is counted. Then 0 to 8. From there to 12, and two blocks: 24 is the end again.
        self.assertEqual(places([(6, 4), (8, 1), (6, 2)], 25), [(0, 0, 25), (0, 0, 8), (8, 12, 17)])
        self.assertIsNone(places([(6, 4), (8, 1)], 25))
        self.assertEqual(places([(8, 2), (6, 1), (8, 3)], 25)[1:], [(16, 18, 9), (0, 0, 25)])
        self.assertEqual(places([(8, 2), (6, 3)], 25), None)

    def test_sender(self):
        """The host and the sender check the same allocations. The 7 blocks filled with zeros have a matrix of their own."""
        from rapidtt.nn import push
        cards = NS(grid=NS(x=11, y=10), mesh=NS(worker_core_from_logical_core=lambda c: c), tt=NS(CoreCoord=lambda x, y: NS(x=x+1, y=y+2)))
        ring = NS(space=NS(buffer_address=lambda: 1 << 20, config_address=lambda: 1024), cores=64, size=15*8704, blocks=[(8704, 8)], more=7)

        def setup(address=1 << 22, count=8, order=15):
            requests = [(NS(buffer_address=lambda: address, buffer_num_pages=lambda: 64*8, buffer_aligned_page_size=lambda: 8704), count),
                        (NS(buffer_address=lambda: 1 << 23, buffer_num_pages=lambda: 64*7, buffer_aligned_page_size=lambda: 8704), 7)]
            return push.manifest(cards, [ring], [(ring, requests)], [(0, order)], 42)

        data = setup()
        self.assertEqual(data[16:22].tolist(), [1 << 20, ring.size, 1024, 8, 0, 2])
        self.assertEqual(data[416:424].tolist(), [1 << 22, 8*8704, 8, 8704, 1 << 23, 7*8704, 7, 8704])
        self.assertEqual(data[32+63], 9+(7 << 16))
        for bad in [dict(address=(1 << 32)-8704), dict(count=7), dict(order=8), dict(order=16)]:
            with self.assertRaises(ValueError):
                setup(**bad)
        ring.size = 1 << 20
        with self.assertRaisesRegex(ValueError, 'outside L1'):
            setup()

    @unittest.skipUnless(shutil.which('g++'), 'no g++ to compile the sender for the host')
    def test_letters(self):
        """The senders of all banks bring every page that a letter asks for to the place where a core looks for it, once: the first units of experts (nn_experts.hpp: Units), and
        the columns of two matrices (nn_column.hpp), and the first blocks of a product (nn_dense.hpp)."""
        here = Path(__file__).parent
        text = (here.parent/'rapidtt/kernels/nn_push.hpp').read_text()
        text = text[text.index('struct Letter {'):]
        flag, area = 1 << 19, 1 << 20
        with tempfile.TemporaryDirectory() as folder:
            source, program = Path(folder)/'push.cpp', Path(folder)/'push'
            source.write_text((here/'nn_push.cpp').read_text().replace('\nLETTER\n', '\n'+text[:text.index('\n};\n')+4]))
            subprocess.run(['g++', '-std=c++20', '-O1', '-fsanitize=address,undefined', '-Wall', '-Werror', '-Wno-unused', '-o', program, source], check=True)

            def sent(kind, late, *letter, sizes=(128, 3), to=area):
                # Where Linux spreads the addresses of a process wide (vm.mmap_rnd_bits = 32), one start in four of a program with the address sanitizer of GCC 12
                # finds no room for itself, and says so without end. With this option it dies at once, and is started again.
                for _ in range(40):
                    done = subprocess.run([program, *map(str, (kind, late, *sizes, to, *letter))], capture_output=True, text=True,
                                          env=dict(os.environ, ASAN_OPTIONS='handle_segv=0'))
                    if done.returncode != -signal.SIGSEGV:
                        break
                self.assertEqual(done.returncode, 0, done.stdout+done.stderr)
                return {(core, to): value for core, to, value in (map(int, line.split()) for line in done.stdout.splitlines())}
            from unittest.mock import patch
            from rapidtt.nn import moe
            experts = moe.Experts.__new__(moe.Experts)
            experts.cards = NS(tt=NS(CoreCoord=lambda x, y: NS(x=x, y=y)), grid=NS(x=11, y=10), mesh=NS(worker_core_from_logical_core=lambda xy: xy))
            experts.homes, experts.units, experts.formats = True, 56, ['mxfp4']
            experts.area = NS(buffer_address=lambda: area)
            sparse = {}
            with patch.object(moe, 'SPARSE', True):
                for width in 768, 1536:
                    experts.shape = moe.Shape(5632, 512, 10, 3584, width=width, gated=False, activation='relu2')
                    experts.sparse = moe.sparse(experts.shape, experts.formats)
                    for experts.up, length, offset in (576, 6912, 0), (320, 3840, 24576):
                        sparse[length] = experts.facts()[:2], experts._to()
                        self.assertEqual(sparse[length], ([length, 1 | 768 << 16], area+offset))
            page, deep = 128, 3
            for late in 0, 1:
                # Experts of 8 units and of 16, as the root of a router names them, and only what is already there, with holes of odd sizes
                spans = [[(first, min(units, 110-first)) for first in range(0, min(units*count, 110), units)] for units in (8, 16) for count in (1, 2, 3, 10, 14, 80)]
                for some in [*spans, [(0, 56), (56, 54)], [(7, 13), (20, 5), (32, 1), (34, 17), (65, 45)], [(7*i, 5) for i in range(16)]]:
                    letter, want = [], {}
                    for i, (first, count) in enumerate(some):
                        start = (i+1) << 16
                        if not i % 2:
                            letter.extend([start, 0, 0])
                        else:
                            letter[-2] = start
                        letter[-1] |= (first | count << 8) << (16*(i % 2))
                        for u in range(count):
                            want[1000+first+u, flag] = 8
                            for p in range(8*deep):             # page p of unit u is in bank (p+u)%8
                                for at in range(0, page, 64):
                                    want[1000+first+u, area+p*page+at] = (p+u) % 8 << 28 | start+(u*deep+p//8)*page+at
                    self.assertEqual(sent(1+16*7, late, len(some), *letter), want, some)
                # Only up and the exponents of down. Two part lengths, a hole, and a wrap of the banks.
                for length, (sizes, to) in sparse.items():
                    want = {}
                    for start, first, n in [(65536, 0, 11), (1 << 20, 37, 4)]:
                        for u in range(n):
                            want[1000+first+u, flag] = 8
                            for x in range(8):
                                for at in range(0, (length+768), 64):
                                    dst = 55296-8*length+x*length+at if at < length else 55296+x*768+at-length
                                    want[1000+first+u, area+dst] = (x+u) % 8 << 28 | start+u*(length+768)+at
                    self.assertEqual(sent(1, late, 2, 65536, 1 << 20, 11 << 8 | 37 << 16 | 4 << 24, sizes=sizes, to=to), want)
            for late in 0, 1, 2:                        # immediate, slow acceptance and reply, newer write replies first
                for first, count in (16, 40), (1, 2), (5, 42):
                    starts, want, page_ = (1 << 20, 3 << 20), {}, 8704
                    where = [i << 6 | 63-i for i in range(count)]
                    for i in range(count):
                        c = i-first*(i >= first)
                        want[where[i], flag] = 12
                        for p in range(12):
                            g = 13*c+p                          # among the pages of its matrix
                            for at in range(0, page_, 64):
                                want[where[i], area+p*page_+at] = g % 8 << 28 | starts[i >= first]+g//8*page_+at
                    pairs = [a | b << 16 for a, b in zip(where[::2], [*where[1::2], 0])]
                    self.assertEqual(sent(2+16*300, late, count, *starts, first, *pairs), want, f'{first} and {count-first} columns')
                # The first blocks of a product: page r*cores+c, in the banks in turn, is the one of core c in row r. A core has a place among those of the experts (nn_experts_spread.hpp).
                place = {core: i for i, core in enumerate(moe.spread(NS(all=range(110), wide=11), 110))}
                self.assertEqual([place[y*11+x] for y in range(10) for x in range(11)], [(100*x+11*y) % 110 for y in range(10) for x in range(11)])
                # In a deep matrix all blocks of a core stand behind each other, `whole` bytes.
                for cores, some in ((8, [(1 << 20, 64, 1, 0)]), (16, [(1 << 20, 8704, 5, 0), (3 << 20, 16384, 2, 0)]),
                                    (88, [(1 << 20, 8704, 17, 0)]), (88, [(1 << 20, 4608, 14, 0), (3 << 20, 8704, 3, 0)]), (80, [(1 << 20, 5184, 6, 0)]), (8, [(1 << 20, 64, 5, 0), (3 << 20, 128, 2, 0)]),
                                    (104, [(1 << 20, 640, 1, 0)]), (88, [(1 << 20, 8704, 17, 17*8704)]), (88, [(1 << 20, 4608, 14, 14*4608), (3 << 20, 8704, 3, 3*8704)]), (80, [(1 << 20, 5184, 6, 59*5184)])):
                    want, turn, to = {}, 0, area
                    for start, size, rows, whole in some:
                        for r in range(rows):
                            for c in range(cores):
                                g = r*cores+c
                                want[1000+place[c], flag+4*(turn % 2)] = want.get((1000+place[c], flag+4*(turn % 2)), 0)+1
                                for at in range(0, size, 64):
                                    want[1000+place[c], to+at] = c % 8 << 28 | start+(c//8*whole+r*size if whole else g//8*size)+at
                            turn, to = turn+1, to+size
                    letter = [word for start, size, rows, whole in some for word in (start, size | rows << 16, whole or size)]
                    self.assertEqual(sent(3, late, len(some) | 11 << 4 | cores << 8 | 100 << 16 | 11 << 24, *letter), want, f'{cores} cores, {some}')

    def test_with_experts(self):
        """The memory brings their first weights between the router and them, and then the ring gets nothing: what it lacks comes behind the last of them."""
        class Some:
            def __init__(self, columns):
                self.deep, self.runs = True, [NS(cores=8, piece=(8//columns, columns), formats=('bfp8',), matrices=[NS(shape=(1, 1, 512, 256*columns))])]
        ring = Ring([Some(1), Some(1)]*4, 40 << 10)
        plain = [Own(10., 2.), (ring, 5.), 5., Own(50., 10.), (ring, 5.), 40.]
        for us, reads in (25., 40.), (6., 44.), (90., 40.):                 # the two between take 10 us
            step = with_experts(plain, 0, 3, us)
            self.assertEqual((step.pop(1), step[3].reads), (min(us, 50.), reads))
            self.assertEqual(step[:3]+step[4:], plain[:3]+plain[4:])
        before, now = (timeline([ring], None, events*4) for events in (plain, with_experts(plain, 0, 3, 25.)))
        self.assertEqual(before[0]-now[0], 4*10)
        # The room that a product between the two does not tell the memory of
        self.assertEqual((before[1], now[1]), ([0]*8, [2*8704//16, 0]*4))

    def test_router_of_flash(self):
        """The sparse attention of Flash has one product for all that it projects. The memory brings the matrices of the router beside the last product of it, or before everything
        if the experts live in the RAM of the host, for then the router comes first."""
        from rapidtt.nets import mistral5
        block, us = mistral5.Block.__new__(mistral5.Block), mistral5.TIMES[4][8]
        block.cards, block.reads, block.up, block.down, block.mixer = NS(n=4), [None]*2, 'up', 'down', NS(index=None, out='out', leaves='out')
        for homes, before in (None, ('out', us['out'])), (True, us['router'].rest+9.):
            block.chosen = NS(homes=homes, early=NS(part=1.))
            found = block.events(us, 8, 14.)
            self.assertEqual(found[found.index(mistral5.Busy(mistral5.BESIDE))+1], before)

    def test_zeros_behind_the_last(self):
        """119 blocks end where they began in a ring of 7 or 17, and 120 in one of 15."""
        size, found, more = fitting([(1088, 2), (1088, 5)]*17, 16*1088)
        self.assertEqual((size, more, found[-1][0]+found[-1][2]), (15*1088, 1, 15*1088))
        self.assertEqual(fitting([(1088, 8)]*4, 16*1088)[::2], (16*1088, 0))


    def test_whole(self):
        def matrix(cores, rows, each, format='bfp8'):
            return NS(runs=[NS(cores=cores, formats=(format,), matrices=[NS(shape=(1, 1, 32*rows, 32*cores*each))])])
        self.assertEqual(whole([matrix(96, 64, 1), matrix(64, 32, 1), matrix(96, 64, 1), matrix(64, 64, 1, 'bfp4')]), {96: 64*1088, 64: 64*576})

    def test_queue(self):
        """Two rings. In every fourth layer the first one has no matrix: then the next one for it does not wait behind that layer's other one, if all of it fits
        into the ring. And whatever fits, a step goes through: no product waits for a matrix behind one that waits for a later product."""
        class Some:
            def __init__(self, size, *taken):
                self.size, self.places = size, [(0, 0, n) for n in taken]
        for sizes in (64, 32), (32, 32), (64, 16), (16, 8):
            wide, small = Some(sizes[0], *[64]*6), Some(sizes[1], *[32]*8)
            turns = [r for l in range(8) for r in ((wide, small) if l % 4 != 3 else (small,))]
            order = queue([wide, small], turns)
            for ring in wide, small:
                self.assertEqual([k for r, k in order if r is ring], list(range(len(ring.places))))
            if sizes == (64, 32):
                self.assertEqual([('w' if r is wide else 's')+str(k) for r, k in order], 'w0 s0 w1 s1 w2 s2 w3 s3 s4 w4 s5 w5 s6 s7'.split())
            if sizes == (16, 8):
                self.assertEqual([r for r, _ in order], turns)
            # pushed, used: units of each ring. The memory stands at one matrix, and a product at another one.
            pushed, used, at, left, product, todo = Counter(), Counter(), 0, order[0][0].places[0][2], 0, None
            while product < len(turns):
                moved = False
                if at < len(order):
                    ring = order[at][0]
                    some = min(left, ring.size-(pushed[ring]-used[ring]))
                    pushed[ring] += some
                    left, moved = left-some, some > 0
                    if not left:
                        at, moved = at+1, True
                        left = order[at][0].places[order[at][1]][2] if at < len(order) else 0
                ring = turns[product]
                todo = ring.places[0][2] if todo is None else todo
                some = min(todo, pushed[ring]-used[ring])
                used[ring] += some
                todo, moved = todo-some, moved or some > 0
                if not todo:
                    product, todo, moved = product+1, None, True
                self.assertTrue(moved, f'{sizes}: product {product} waits for the memory, and that waits at matrix {at}')

    def test_timeline(self):
        """Two rings, for four layers with a wide matrix, a small one and two programs that read their weights themselves. With 40 us before these the memory has pushed all
        that it can, and with 3 it has not: the rest is told behind them, but only as much as it pushes before the next one."""
        class Some:
            deep = True

            def __init__(self, cores):
                self.runs = [NS(cores=cores, formats=('bfp8',), piece=(1, 8), matrices=[NS(shape=(1, 1, 32*8, 32*8*cores))])]
        wide, small = ([Some(cores) for _ in range(4)] for cores in (96, 64))
        rings = [Ring(m, 8*8704) for m in (wide, small)]                    # each holds one matrix
        self.assertEqual([(r.size, r.more) for r in rings], [(8*8704, 0)]*2)
        order, all_ = [(r, 8) for r, _ in queue(rings, [r for _ in range(4) for r in rings])], 8*8704//16
        for us, held in (40., False), (3., True):
            layer = (rings[0], 5.), us, (rings[1], 5.), us, Own(20., 5.), Own(20., 5.)
            _, holds, stops, same = timeline(rings, order, [e for _ in range(4) for e in layer])
            self.assertEqual(same, order)
            self.assertEqual([n for n, _ in stops], [2, 2, 4, 4, 6, 6, 8, 8])
            self.assertEqual((any(holds), any(any(rest.values()) for _, rest in stops)), (held, held))
            self.assertFalse(any(stops[-1][1].values()), 'the end of a step has all room')
            # Whatever the us are in truth, a step goes on: when a product begins, the memory has been told of the room for its blocks and all before them
            told, freed, at, behind = dict.fromkeys(rings, all_), dict.fromkeys(rings, 0), 0, [(r, (i//2+1)*all_) for i, (r, _) in enumerate(order)]
            for i, hold in enumerate(holds):
                ring = rings[i % 2]
                while at < len(behind) and told[behind[at][0]] >= behind[at][1]:
                    at += 1
                freed[ring] += all_
                self.assertIn((ring, freed[ring]), behind[:at], f'product {i} of {us} us waits for ever')
                self.assertGreaterEqual(all_+freed[ring]-hold, told[ring])
                told[ring] = all_+freed[ring]-hold
                for n, rest in stops:
                    if n == i+1:
                        told = {r: max(told[r], all_+freed[r]-rest[r]) for r in rings}
        with self.assertRaises(ValueError):
            timeline(rings, [(rings[1], 32), (rings[0], 32)], [(rings[0], 5.), (rings[1], 5.), Own(20., 5.)]*4)


    def test_blocks(self):
        """The memory goes to the other ring in the middle of a matrix, as soon as there is no room in this one. In a step of two layers as on two cards that takes less time, and whatever the us
        are in truth, nobody waits forever: neither for the room, nor for a block that is behind another one."""
        class Some:
            deep = True

            def __init__(self, cores, blocks):
                self.runs = [NS(cores=cores, formats=('bfp8',), piece=(1, 8), matrices=[NS(shape=(1, 1, 32*blocks, 32*8*cores))])]
        rng = np.random.default_rng(3)
        for wide_room, line_room in (16, 8), (12, 12), (10, 20), (9, 9):
            layers = [(Some(64, 8), Some(96, 16), Some(64, 8), Some(64, 8)) for _ in range(6)]
            wide, line = Ring([l[1] for l in layers], wide_room*8704), Ring([m for l in layers for m in (l[0], *l[2:])], line_room*8704)
            rings, turns = [wide, line], [line, wide, line, line]*6
            layer = (line, 10.), (wide, 6.), 11., (line, 5.), (line, 10.), Own(24., 4., True, 5.)
            events = layer*6
            order = best(rings, turns, [events])
            self.assertEqual({r: sum(n for ring, n in order if ring is r) for r in rings}, {r: len(sum(r.counts(), [])) for r in rings})
            self.assertEqual([k for r, k in matrices_of(order) if r is wide], [*range(6)])
            us, holds, stops, _ = timeline(rings, order, events)
            if wide_room == 16:                             # each has room for one matrix
                usual = pieces(r for r, k in queue(rings, turns) for _ in r.counts()[k])
                self.assertLess(us, .985*timeline(rings, usual, events)[0])
                self.assertEqual(matrices_of(usual), queue(rings, turns))
            for _ in range(20):                             # a step in which everything takes as long as it likes: the memory, the products and the others
                self.goes_on(rings, turns, order, holds, stops, rng)

    def goes_on(self, rings, turns, order, holds, stops, rng):
        """Two steps in a row. told, pushed, used: units of each ring"""
        counts, line = {r: r.counts() for r in rings}, [r for r, n in order for _ in range(n)]
        behind = {r: [lap*counts[r][-1][-1]+n for lap in range(2) for some in counts[r] for n in some] for r in rings}
        told, pushed, blocks, freed, at = {r: r.size for r in rings}, Counter(), Counter(), Counter(), 0

        def memory(until=1 << 30):
            nonlocal at
            while at < 2*len(line) and until:
                ring = line[at % len(line)]
                if behind[ring][blocks[ring]] > told[ring]:
                    return
                pushed[ring] = behind[ring][blocks[ring]]
                blocks[ring] += 1
                at, until = at+1, until-1
        for lap in range(2):
            turn, stood = Counter(), 0
            for i, (ring, hold) in enumerate(zip(turns, holds)):
                told[ring] = max(told[ring], freed[ring]+ring.size)                 # what the product before this one in the ring has kept back
                mine = [lap*counts[ring][-1][-1]+n for n in counts[ring][turn[ring]]]
                turn[ring] += 1
                for n in mine:
                    if pushed[ring] < n:
                        memory()
                    self.assertGreaterEqual(pushed[ring], n, f'product {i} waits forever')
                    self.assertLessEqual(pushed[ring]-freed[ring], ring.size)
                    freed[ring] = n
                    told[ring] = max(told[ring], min(n, mine[-1]-hold*16)+ring.size)
                    memory(int(rng.integers(0, 4)))
                while stood < len(stops) and stops[stood][0] == i+1:
                    memory(int(rng.integers(0, 40)))
                    for r, rest in stops[stood][1].items():
                        told[r] = max(told[r], freed[r]+r.size-rest*16)
                    stood += 1


class Pushed(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)
        self.cards.grid = self.cards.tt.CoreCoord(self.cards.grid.x, 2)
        self.rng = np.random.default_rng(9)

    def weights(self, format, beside, pairs):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        writer = Writer(Path(folder.name)/'set', {})
        for l in range(LAYERS):
            for name, inputs, outputs in (('direct', WIDE, WIDE), ('out', WIDE, WIDE), ('gate', WIDE, 32*pairs), ('up', WIDE, 32*pairs),
                                          ('down', 32*pairs or WIDE, WIDE)):
                if outputs:
                    writer.add(f'{l}.{name}', self.rng.standard_normal((inputs, outputs), 'f')*(2 if name in ('gate', 'up') else 1)/inputs**.5, format)
            if beside:
                writer.add(f'{l}.beside', self.rng.standard_normal((WIDE, 64), 'f')/WIDE**.5, 'bf16')
        writer.close()
        return Weights(Path(folder.name)/'set')

    def nets(self, format, beside=False, pairs=0, gap=3, **more):
        """The same layers two times: with all but the first matrix from the ring, and as they are read otherwise. beside: `down` has two more
        columns of tiles in BF16. pairs: before `down` comes a gated product with so many outputs, in tiles."""
        weights, parts = self.weights(format, beside, pairs), dict(up=['gate', 'up'], down=['down', 'beside'] if beside else ['down'])

        def layers(deep):
            return [[Matrix(self.cards, weights, [Block(f'{l}.{b}', None) for b in parts.get(name, [name])], 'swiglu' if name == 'up' else None,
                            deep=deep and name != 'direct') for name in ('direct', 'out', *['up'][:pairs], 'down')] for l in range(LAYERS)]
        ahead, plain = layers(True), layers(False)
        ring = Ahead(self.cards, [(m, gap) for layer in ahead for m in layer[1:]], **more)
        self.assertEqual(self.cards.ahead is ring, not SIMULATED)

        def run(net, x):
            if net is ahead:
                ring.begin()
            y = []
            for matrices in net:
                for m in matrices:
                    y.append(m.step(x))
                    if y[-1].shape[-1] == WIDE or m.act:            # what stands beside it is for nobody
                        x = y[-1]
            return y
        return ring, lambda x: run(ahead, x), lambda x: run(plain, x)

    def recorded(self, f):
        f()
        out = []
        recording = Recording(self.cards, lambda: out.extend(f()))
        self.addCleanup(recording.close)
        return out, lambda: recording.run(blocking=True)

    def same(self, a, b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            for g, w in zip(get(self.cards, x), get(self.cards, y), strict=True):
                np.testing.assert_array_equal(g, w, f'product {i}')

    def test_same_bits(self):
        """Every product of three layers, in a trace, with other inputs every time. The ring is smaller than what a step takes from it."""
        for format, rows, gap, blocks, beside, pairs in (('bfp4', 8, 0, 12, False, 0), ('bfp4', 32, 3, 24, False, 0), ('bfp8', 8, 1000, 8, True, 0),
                                                         ('bfp4', 8, 3, 15, False, 24), ('bfp4', 32, 0, 31, False, 48), ('bfp8', 32, 1000, 20, False, 24)):
            with self.subTest(format=format, rows=rows, gap=gap, pairs=pairs):
                size = 8*(576 if format == 'bfp4' else 1088)
                ring, ahead, plain = self.nets(format, beside, pairs, gap, room=blocks*size)
                if not pairs:
                    self.assertEqual((ring.size, ring.rings[0].blocks), (blocks*size, [(size, 8)]*2*LAYERS))
                x = put(self.cards, [np.zeros((rows, WIDE), 'f')]*self.cards.n)
                (a, again), (b, before) = self.recorded(lambda: ahead(x)), self.recorded(lambda: plain(x))
                for _ in range(2 if SIMULATED else 20):
                    now = bf16(self.rng.standard_normal((rows, WIDE), 'f'))
                    self.cards.tt.copy_host_to_device_tensor(on_host(self.cards, [now]*self.cards.n), x)
                    again()
                    before()
                    self.same(a, b)
                if self.cards.ahead:                    # and the cores can read them where they stand
                    self.cards.ahead.close()
                    self.cards.ahead = None
                    for m in ring.matrices:
                        m.ring = None
                    self.same(ahead(x), b)

    def test_two_rings(self):
        """Matrices on 16 and on 8 cores, each with a ring, and the memory never waits. Now and then two on 8 cores follow each other, and a step breaks off."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        writer, names = Writer(Path(folder.name)/'set', {}), [name for l in range(LAYERS) for name in (f'{l}.wide', f'{l}.small', *([f'{l}.more'] if l % 2 else ()))]
        for name in names:
            inputs, outputs = {'wide': (8*32, WIDE), 'small': (WIDE, 8*32), 'more': (8*32, 8*32)}[name.split('.')[1]]
            writer.add(name, self.rng.standard_normal((inputs, outputs), 'f')/inputs**.5, 'bfp8')
        writer.close()
        weights = Weights(Path(folder.name)/'set')
        ahead, plain = ([Matrix(self.cards, weights, Block(name, None), deep=deep) for name in names] for deep in (True, False))
        self.assertEqual([m.runs[0].cores for m in ahead], [16 if 'wide' in name else 8 for name in names])
        ring = Ahead(self.cards, [(m, inf) for m in ahead], room=64 << 10, rings=2)
        self.assertEqual({r.cores for r in ring.rings}, {16, 8})

        def run(net, x):
            if net is ahead:
                ring.begin()
            y = []
            for m in net:
                x = m.step(x)
                y.append(x)
            return y
        x = put(self.cards, [bf16(self.rng.standard_normal((8, 8*32), 'f'))]*self.cards.n)
        (one, again), (two, _) = self.recorded(lambda: run(ahead, x)), self.recorded(lambda: run(plain, x))
        for _ in range(2 if SIMULATED else 200):
            again()
        self.same(one, two)
        if not SIMULATED:
            with self.assertRaises(ValueError):             # In no time the memory cannot fill a ring: it would have to wait.
                Ahead(self.cards, [(m, 0) for m in ahead], room=64 << 10, rings=2)
        ring.begin()                                        # and the cards can be closed behind the first product of a step
        ahead[0].step(x)

    def test_pieces(self):
        """Change rings in a matrix and cross from one matrix to the next in a single piece. Some senders have only the wider ring."""
        from unittest.mock import patch
        from rapidtt.nn import push
        if not self.cards.push or SIMULATED:
            self.skipTest('no senders of our own')
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        writer = Writer(Path(folder.name)/'set', {})
        for i in range(6):
            writer.add(str(i), self.rng.standard_normal((WIDE, 256 if i%2 else WIDE), 'f')/WIDE**.5, 'bfp8')
        writer.close()
        weights = Weights(Path(folder.name)/'set')
        matrices = [Matrix(self.cards, weights, Block(str(i), None), deep=True) for i in range(6)]
        x = put(self.cards, [bf16(self.rng.standard_normal((8, WIDE), 'f'))]*self.cards.n)
        direct = [m.step(x) for m in matrices]
        signal = push.signal

        def split(cards, rings, requests, pieces=None, facts=()):
            self.assertEqual([r.cores for r in rings], [16, 8])
            requests[:] = [(r, r.pushed) for r in rings]
            order = [(0, 3), (1, 3), (0, 5), (1, 2), (0, 2), (1, 1), (0, 6), (1, 3), (0, 8+rings[0].more), (1, 3+rings[1].more)]
            return signal(cards, rings, requests, order, facts)

        with patch.object(push, 'signal', split):
            ring = Ahead(self.cards, [(m, inf) for m in matrices], room={16: 15*8704, 8: 8*8704}, rings=2)
        self.assertEqual(len(ring.requests), 1)

        def step():
            ring.begin()
            return [m.step(x) for m in matrices]
        got, again = self.recorded(step)
        for _ in range(20):
            again()
        self.same(got, direct)
        ring.begin()                                       # stop in a step with both rings in use
        matrices[0].step(x)

    def test_programs(self):
        """As in the engine: every program is compiled, and then every one is recorded. What the one before it has left in the ring makes no difference."""
        ring, ahead, plain = self.nets('bfp4')
        x, seen = put(self.cards, [bf16(self.rng.standard_normal((8, WIDE), 'f'))]*self.cards.n), {}
        want = plain(x)

        def program(name, run):
            return Program(self.cards, lambda: seen.update({name: run()}) or ())
        programs = {name: program(name, run) for name, run in dict(step=lambda: ahead(x), more=lambda: plain(x) and ahead(x)).items()}
        for step in Program.compile, Program.record:
            for p in programs.values():
                step(p)
        for name in 'step', 'more', 'more', 'step', 'step':
            programs[name].replay()
            self.cards.tt.synchronize_device(self.cards.mesh)
            self.same(seen[name], want)

    def test_two_inputs(self):
        """Products of two lines, whose matrices are one, and matrices with rows for a part of a block."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        writer = Writer(Path(folder.name)/'set', {})
        sizes = dict(direct=WIDE, out=10*32, down=WIDE, outof=5*32)
        for l in range(LAYERS):
            for name, inputs in sizes.items():
                writer.add(f'{l}.{name}', self.rng.standard_normal((inputs, WIDE), 'f')/inputs**.5, 'bfp8')
        writer.close()
        weights = Weights(Path(folder.name)/'set')

        def layers(deep):
            def of(l, *names):
                return Matrix(self.cards, weights, [[Block(f'{l}.{name}', None)] for name in names], deep=deep and names[0] != 'direct')
            return [[of(l, 'direct'), of(l, 'out'), of(l, 'down', 'outof')] for l in range(LAYERS)]
        ahead, plain = layers(True), layers(False)
        ring = Ahead(self.cards, [(m, 3) for layer in ahead for m in layer[1:]], room=12*8*1088)
        self.assertEqual([n for _, n in ring.rings[0].blocks], [3, 10]*LAYERS)
        self.assertEqual((ring.size, ring.rings[0].more), (11*8*1088, 5))   # 39 blocks, and 44
        for rows in 8, 32:
            x, a, b = (put(self.cards, [bf16(self.rng.standard_normal((rows, sizes[name]), 'f'))]*self.cards.n) for name in ('direct', 'out', 'outof'))

            def run(net):
                if net is ahead:
                    ring.begin()
                y = []
                for direct, out, down in net:
                    y += [direct.step(x), out.step(a), down.step(y[-1] if y else x, b)]
                return y
            (one, again), (two, _) = self.recorded(lambda: run(ahead)), self.recorded(lambda: run(plain))
            for _ in range(2 if SIMULATED else 20):
                again()
                self.same(one, two)
        many = [self.cards.put(self.rng.standard_normal((1, 1, 64, sizes[name]), 'f'), self.cards.tt.bfloat16) for name in ('down', 'outof')]
        for one, two in zip(ahead, plain):
            np.testing.assert_array_equal(*(self.cards.read(m[2].chunk(*many)) for m in (one, two)))
            np.testing.assert_array_equal(*(self.cards.read(m[1].chunk(self.cards.tt.slice(many[0], [0]*4, [1, 1, 64, 320]))) for m in (one, two)))

    def test_folds(self):
        """Matrices whose columns several cores have together, and blocks in another format on cores of their own: the bits are the same if the cores
        read them. The columns: 3 on a core, for two parts of the inputs, and 1 for four."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        writer = Writer(Path(folder.name)/'set', {})
        for l in range(LAYERS):
            for name, outputs, format in ('in', 24*32, 'bfp4'), ('beside', 40, 'bf16'), ('out', WIDE//2, 'bfp4'), ('narrow', 4*32, 'bfp8'):
                writer.add(f'{l}.{name}', self.rng.standard_normal((WIDE, outputs), 'f')/WIDE**.5, format)
        writer.close()
        weights = Weights(Path(folder.name)/'set')
        nets = [[Matrix(self.cards, weights, [Block(f'{l}.{b}', None) for b in names], deep=True, cores=16)
                 for names in (('in', 'beside'), ('out',), ('narrow',))] for l in range(LAYERS)]
        self.assertEqual([(m.each, m.folds, [r.cores for r in m.runs]) for m in nets[0]], [(3, 2, [16, 4]), (1, 1, [16]), (1, 4, [16])])
        ring = Ahead(self.cards, [(m, 3) for layer in nets for m in layer], room=80 << 10)
        x = {rows: put(self.cards, [bf16(self.rng.standard_normal((rows, WIDE), 'f'))]*self.cards.n) for rows in (8, 32)}

        def run(rows):
            ring.begin()
            return [m.step(x[rows]) for layer in nets for m in layer]
        brought = {}
        for rows in x:
            y, again = self.recorded(lambda: run(rows))
            for _ in range(2 if SIMULATED else 20):
                again()
            brought[rows] = [get(self.cards, a) for a in y]
        if self.cards.ahead:
            self.cards.ahead.close()
            self.cards.ahead = None
            for m in ring.matrices:
                m.ring = None
        for rows in x:
            for i, (want, y) in enumerate(zip(brought[rows], run(rows), strict=True)):
                np.testing.assert_array_equal(want, get(self.cards, y), f'product {i}, {rows} rows')

    def test_chunks_between_steps(self):
        """A chunk has the cores and the memory for itself, and the next step finds its weights as before."""
        ring, ahead, plain = self.nets('bfp4')
        x = put(self.cards, [bf16(self.rng.standard_normal((8, WIDE), 'f'))]*self.cards.n)
        many = self.cards.put(self.rng.standard_normal((1, 1, 320, WIDE), 'f'), self.cards.tt.bfloat16)
        chunk = [self.cards.read(m.chunk(many)) for m in ring.matrices[:2]]
        for _ in range(3):
            self.same(ahead(x), plain(x))
            for m, first in zip(ring.matrices, chunk):
                np.testing.assert_array_equal(self.cards.read(m.chunk(many)), first)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_two_hosts(self):
        """TT-Metal asks native/fabric.cpp which cards are all of them, for what it pushes, for what is left in the pipes, and for the stop. A version
        that did not would end the process at the stop (docs/fabric.md)."""
        if self.cards.hosts == 1:
            self.skipTest('this is about the cards of another host')
        c, asked = self.cards, self.cards.plugin.rapid_prefetch_asked
        begun, _ = asked(), self.nets('bfp4')
        pushed = asked()
        self.assertGreater(pushed, begun)
        c.plugin.rapid_prefetch_here(0, 0)              # as if nobody had said it: this is what TT-Metal itself answers
        with self.assertRaisesRegex(RuntimeError, 'not in the mesh'):
            c.ahead.ask()
        c.plugin.rapid_prefetch_here(c.rank, c.per_host)
        pushed = asked()
        self.cards.ahead.close()
        self.cards.ahead = None
        self.assertGreaterEqual(asked(), pushed+2)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_a_step_that_breaks_off(self):
        """What is left in the ring must never go to another matrix."""
        ring, ahead, plain = self.nets('bfp4')
        x = put(self.cards, [np.zeros((8, WIDE), 'f')]*self.cards.n)
        with self.assertRaisesRegex(RuntimeError, 'begin'):
            ring.matrices[0].step(x)
        self.same(ahead(x), plain(x))

        def breaks():
            ring.begin()
            ring.matrices[0].step(x)
            raise KeyError('a layer')
        with self.assertRaises(KeyError):               # its recording: nothing has run, and the next step finds its weights
            Recording(self.cards, breaks)
        self.same(ahead(x), plain(x))
        ring.begin()
        ring.matrices[0].step(x)
        with self.assertRaisesRegex(RuntimeError, 'another one'):
            ring.matrices[2].step(x)
        with self.assertRaisesRegex(RuntimeError, 'has ended after 1 of 6'):
            ahead(x)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_long(self):
        """More than the 2^32 units of 16 bytes to which the ring counts: the counters of Glimmer get there within a minute."""
        ring, ahead, plain = self.nets('bfp8')
        x = put(self.cards, [bf16(self.rng.standard_normal((8, WIDE), 'f'))]*self.cards.n)
        many = 100

        def steps():
            for _ in range(many):                       # the results of the others leave the L1
                y = ahead(x)
            return y
        out, again = self.recorded(steps)
        want = plain(x)
        for _ in range(-(-2**32//(many*sum(n for _, _, n in ring.rings[0].places)//16))+2):
            again()
        self.same(out, want)


if __name__ == '__main__':
    unittest.main()
