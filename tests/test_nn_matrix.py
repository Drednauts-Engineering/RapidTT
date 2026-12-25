"""Products with matrices of the weights (nn/matrix.py) against NumPy: tools/sim 2 -m unittest tests.test_nn_matrix"""
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import dense, push
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.launch import together as launched
from rapidtt.nn.matrix import Block, Matrix, places, spread, together
from rapidtt.nn.moe import Experts, free
from rapidtt.nn.rows import everywhere, line
from rapidtt.nn.weights import TILE_BYTES, Weights, Writer, pack, unpack
from tests import test_nn_residual as lines
from tests.on_cards import Late, bring_blocks, cards, soil
from tools import measure


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def part(a, axis, i, n):
    """The i-th of n equal parts, whole tiles with zeros behind the end."""
    each, lack = -(-a.shape[axis]//(32*n))*32, [(0, 0), (0, 0)]
    lack[axis] = 0, each*n-a.shape[axis]
    return np.split(np.pad(a, lack), n, axis)[i]


def silu(x):
    return x/(1+np.exp(-x))


def relu2(x):
    return np.maximum(16*np.tanh(x/16), 0)**2


def here(cards):
    return range(cards.first, cards.first+cards.per_host)


def on_host(cards, parts):
    """parts: [rows, columns] in BF16 for every card, as tiles of a line."""
    tt, tile = cards.tt, cards.tt.Tile((len(parts[0]), 32))
    parts = [tt.Tensor(np.ascontiguousarray(p)[None, None], tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tile) for p in parts]
    return tt.from_host_shards(parts, tt.MeshShape(*cards.shape))


def put(cards, parts):
    """A line."""
    rows, width = parts[0].shape
    return on_host(cards, parts).to(cards.mesh, line(cards, width, rows))


def get(cards, x):
    """A line in BF16: [rows, columns] from every card of this host."""
    tt = cards.tt
    shards = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer()
    bits = [np.asarray(shards.get_shard(tt.MeshCoordinate(*divmod(i, cards.shape[1]))).__array__()).view('<u2') for i in here(cards)]
    return [(b.astype('<u4') << 16).view('<f4').reshape(x.shape[-2], x.shape[-1]) for b in bits]


def large(writer, rng, name, inputs, outputs):
    """A matrix in BFP4 as large as in a model, quickly made. Its x are to be 0 but for a few inputs: returns these, and their weights."""
    shape, two = (inputs//32, outputs//32, 576), np.arange(256)
    two = np.where(two & 15 == 8, 0, two & 15) | np.where(two >> 4 == 8, 0, two & 240)                  # there is no negative zero
    tiles = two.astype(np.uint8)[np.frombuffer(rng.bytes(int(np.prod(shape))), np.uint8)].reshape(shape)
    tiles[..., :64] = 125                                                                               # the exponents
    writer.add_tiles(name, tiles.reshape(-1, 576), (inputs, outputs), 'bfp4')
    some = np.linspace(0, inputs//32-1, 5).astype(int)
    return (32*some[:, None]+np.arange(32)).ravel(), unpack(tiles[some].reshape(-1, 576), 'bfp4', (160, outputs))


@contextmanager
def recorded(cards, f):
    """What f returns, and a function that runs it again from its trace. That one returns the time in us."""
    tt, mesh = cards.tt, cards.mesh
    f()
    trace = tt.begin_trace_capture(mesh, cq_id=0)
    out = f()
    tt.end_trace_capture(mesh, trace, cq_id=0)

    def again(times=1):
        start = time.monotonic()
        for _ in range(times):
            tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        return 1e6*(time.monotonic()-start)/times
    yield out, again
    tt.release_trace(mesh, trace)


class Places(unittest.TestCase):
    def test_spread(self):
        self.assertEqual([spread(*of) for of in ((156, 110), (24, 22), (60, 110), (208, 110), (52, 110), (416, 110))], [104, 16, 40, 0, 104, 0])

    def test_places(self):
        for blocks, want in ((((5, 'a'), (3, 'a'), (4, 'b')), ([0, 5, 8], 12, 1)),
                             (((100, 'a'), (100, 'b'), (20, 'b')), ([0, 100, 200], 220, 2)),
                             (((101, 'a'), (99, 'b'), (19, 'b')), ([0, 102, 201], 220, 2)),
                             (((101, 'a'), (100, 'b'), (19, 'a')), ([0, 102, 204], 225, 3)),    # with two for a core it would take 111
                             (((111, 'a'), (3, 'b'), (105, 'a')), ([0, 111, 114], 222, 3))):    # a line of 219 has two for a core
            self.assertEqual(places(blocks, 110), want)

    def test_together(self):
        """Mistral 5 on two and on four cards: q k v z, and the shared expert, with the 96 cores of Nano or the 88 of Flash."""
        for (rows, columns, cores), want in (((96, 288, 96), (3, 1, 0)), ((96, 144, 96), (3, 2, 0)), ((96, 64, 96), (2, 3, 0)), ((96, 32, 96), (1, 3, 0)),
                                             ((176, 240, 88), (3, 1, 24)), ((176, 480, 88), (6, 1, 48)), ((176, 56, 88), (0, 1, 0)), ((95, 32, 96), (0, 1, 0))):
            self.assertEqual(together(rows, columns, cores), want)

    def test_pair(self):
        """Qwen4 on two cards: the sparse attention uses the same ring as the linear one."""
        self.assertEqual(together(64, 160, 96), (0, 1, 0))
        self.assertEqual(together(64, 160, 96, padding=1/5), (2, 1, 32))
        # One Qwen4 card: keep qkvz intact and give the two BF16 columns and their padding a core each.
        self.assertEqual(together(64, 384, 96), (4, 1, 0))
        self.assertEqual(places([(384, 'bfp8'), (2, 'bf16')], 110, 4), ([0, 384], 388, 4))
        # Nano: its 48 columns on four cards, and 80 on two
        self.assertEqual(together(96, 48, 96, padding=1/5), (1, 2, 0))
        self.assertEqual(together(96, 80, 96, padding=1/5), (1, 1, 16))
        # Flash on four cards: q and kv leave a core per BF16 column of the index without splitting any sum.
        self.assertEqual(together(176, 80, 40), (2, 1, 0))


MATRICES = dict(q=(256, 1024, 'bfp4'), k=(256, 160, 'bfp4'), a=(256, 224, 'bfp8'), g=(256, 992, 'bf16'), one=(256, 1, 'bf16'),
                up=(256, 1024, 'bfp4'), down=(512, 224, 'bfp8'), odd=(480, 224, 'bfp4'), gate=(512, 768, 'bfp4'), other=(512, 768, 'bfp4'),
                below=(512, 1024, 'bfp4'))


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class Brought(unittest.TestCase):
    """The memory brings the first blocks of a product into the L1 of its cores: Matrix.expect()."""
    def setUp(self):
        self.cards = cards(trace_bytes=16 << 20)
        self.addCleanup(self.cards.close)
        self.addCleanup(setattr, self.cards, 'ahead', None)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        rng, n, self.rng = np.random.default_rng(3), self.cards.n, np.random.default_rng(4)
        w = Writer(Path(folder.name)/'set', {})
        # As in Mistral 5 Flash: the shared expert and what follows the others, in one format or in two, on 88 cores, and the matrices of the linear attention on 80, with a few columns in BF16 behind them
        for name, inputs, outputs, format in (('down', 24*32*n, 5632, 'bfp8'), ('few', 24*32*n, 5632, 'bfp4'), ('outof', 12*32*n, 5632, 'bfp8'), ('mix', 1024, 7680, 'bfp4'), ('ab', 1024, 160, 'bf16')):
            w.add(name, rng.standard_normal((inputs, outputs), 'f')/inputs**.5, format)
        w.close()
        self.weights = Weights(Path(folder.name)/'set')
        below = lambda name, **more: Matrix(self.cards, self.weights, [[Block(name, 'inputs')], [Block('outof', 'inputs')]], loose=True, **more)
        self.matrices = dict(down=below('down'), few=below('few'), mix=Matrix(self.cards, self.weights, [Block('mix', None), Block('ab', None)]), deep=below('down', deep=True), both=below('few', deep=True))

    def inputs(self, m, rows):
        return [put(self.cards, [bf16(self.rng.standard_normal((rows, 32*tiles), 'f'))]*self.cards.n) for tiles in m.runs[0].rows]

    @unittest.skipUnless('RAPIDTT_SIMULATED' in os.environ, 'cores do here what the senders in the memory do')
    def test_same_bits(self):
        """All of them, or some, for steps of any size, and while the program waits already: as if the cores read everything."""
        cards, tt, wide = self.cards, self.cards.tt, self.cards.grid.x
        letters, flag = everywhere(cards, 64), everywhere(cards, 16)
        xy = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide)) for i in range(16)]
        ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), [c.x | c.y << 16 for c in xy], flag, None), waits=False, prompt=False)
        words = lambda t: [x.reshape(110, -1) for x in cards.read(t)]
        for name, m in self.matrices.items():
            self.assertFalse(m.expect(), 'nobody brings them')
        self.assertEqual([(m.runs[0].cores, m.runs[0].piece, len(m.runs[0].matrices), len(m.runs)) for m in self.matrices.values()], [(88, (4, 2), 1, 1), (88, (4, 2), 2, 1), (80, (3, 3), 1, 2), (88, (4, 2), 1, 1), (88, (4, 2), 2, 1)])
        for name, rows, blocks, all_ in (('down', 8, None, 9), ('down', 1, 5, 9), ('down', 32, 7, 9), ('few', 8, None, 9), ('few', 32, 8, 9), ('few', 8, 3, 9), ('mix', 8, 4, 11), ('mix', 32, None, 11),
                                         ('deep', 8, None, 9), ('deep', 32, 5, 9), ('both', 8, None, 9), ('both', 8, 7, 9)):
            with self.subTest(name, rows=rows, blocks=blocks):
                m, cards.ahead = self.matrices[name], None
                x = self.inputs(m, 8 if rows == 1 else rows)
                want = get(cards, m.step(*x))
                cards.ahead = ahead
                everywhere(cards, np.zeros(64, '<u4'), letters)
                self.assertFalse(m.expect(blocks, beside=1 << 30), 'there is no room')
                size, room = m.runs[0].piece[0]*m.runs[0].piece[1]*TILE_BYTES[m.runs[0].formats[0]], 0
                if few := {('down', 32): 4, ('mix', 32): 2}.get((name, rows)):          # and here only for so many
                    room = free(cards)-few*size-64
                self.assertTrue(m.expect(blocks, later=500, beside=room))
                pushed, count = m.pushed, few or blocks or all_
                self.assertEqual((pushed.blocks, pushed.all), (count, count == all_))
                for letter in words(letters):
                    self.assertTrue((letter[:16] == letter[0]).all() and not letter[16:].any())
                soil(cards, rows)
                bring_blocks(cards, letters, flag, m)
                cores = m.runs[0].cores
                for f in words(flag):
                    self.assertEqual(f[:cores, 2:4].tolist(), [[(count+1)//2, count//2]]*cores)
                    self.assertFalse(f[:, :2].any() or f[cores:].any() or f[:, 4:].any())
                got = get(cards, m.step(*x))
                self.assertIsNone(m.pushed)
                for a, b in zip(got, want):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(np.any(want[0]))
                self.assertFalse(np.any(words(flag)), 'the blocks are counted from there on')

    @unittest.skipUnless('RAPIDTT_SIMULATED' in os.environ, 'cores do here what the senders in the memory do')
    def test_two_at_once(self):
        """The blocks of a second product come while those of the first one still wait: each counts its own, in whatever order they run. A third one reads its weights itself."""
        cards, tt, wide = self.cards, self.cards.tt, self.cards.grid.x
        letters, flag = everywhere(cards, 64), everywhere(cards, 16)
        xy = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide)) for i in range(16)]
        ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), [c.x | c.y << 16 for c in xy], flag, None), waits=False, prompt=False)
        words = lambda: np.stack([x.reshape(110, -1) for x in cards.read(flag)])
        for first, second, late in (('deep', 6), ('mix', 5), False), (('mix', 4), ('both', None), True), (('few', 3), ('deep', None), False):
            with self.subTest(first, second=second, late=late):
                some, cards.ahead = [self.matrices[name] for name in (first[0], second[0])], None
                xs = [self.inputs(m, 8) for m in some]
                want = [get(cards, m.step(*x)) for m, x in zip(some, xs)]
                cards.ahead = ahead
                for m, (_, blocks) in zip(some, (first, second)):
                    self.assertTrue(m.expect(blocks))
                    pending = m.pushed
                    self.assertFalse(m.expect(1), 'a second request must not replace the first')
                    self.assertIs(m.pushed, pending)
                    bring_blocks(cards, letters, flag, m)
                self.assertFalse(self.matrices['down'].expect(), 'two wait')
                self.assertEqual([m.pushed.flag-flag.buffer_address() for m in some], [8, 32])
                self.assertTrue(words()[:, 0, [2, 3, 8, 9]].all())
                for i in (1, 0) if late else (0, 1):
                    for a, b in zip(get(cards, some[i].step(*xs[i])), want[i]):
                        np.testing.assert_array_equal(a, b)
                self.assertFalse(words().any())
                self.assertTrue(self.matrices['down'].expect(), 'both have run')
                bring_blocks(cards, letters, flag, self.matrices['down'])
                self.matrices['down'].step(*self.inputs(self.matrices['down'], 8))

    @unittest.skipUnless('RAPIDTT_SIMULATED' in os.environ, 'the host brings the last ones')
    def test_late(self):
        """The last blocks of some cores come when the program is at work: it waits, and takes nothing before it is there."""
        from rapidtt.aside import Metal
        cards, tt, wide = self.cards, self.cards.tt, self.cards.grid.x
        letters, flag, m = everywhere(cards, 64), everywhere(cards, 16), self.matrices['down']
        xy = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide)) for i in range(110)]
        x = self.inputs(m, 8)
        want = get(cards, m.step(*x))
        cards.ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), [c.x | c.y << 16 for c in xy[:16]], flag, None), waits=False, prompt=False)
        m.expect()
        bring_blocks(cards, letters, flag, m)
        (area, count, *_), size, held = m.pushed, 8*1088, []
        tt.synchronize_device(cards.mesh)
        for i in range(cards.per_host):
            metal = Metal(tt, cards.mesh, divmod(i, cards.shape[1]))
            for core in 0, 41, 87:
                last = np.empty(2*size//4, '<u4')                       # blocks 7 and 8: one of each side
                metal.read((xy[core].x, xy[core].y), area.buffer_address()+7*size, last)
                held.append((metal, (core % wide, core//wide), last))
                metal.write(held[-1][1], area.buffer_address()+7*size, np.full(2*size//4, Late.GONE, '<u4'))
                metal.write(held[-1][1], count, np.array([4, 3], '<u4'))
        where, clock = area.buffer_address(), Late._clock()
        y = m.step(*x)
        for _ in range(20):
            clock(Late.CLOCKS)
        for metal, core, last in held:
            metal.write(core, where+7*size, last)
            metal.write(core, count, np.array([5, 4], '<u4'))
        for a, b in zip(get(cards, y), want):
            np.testing.assert_array_equal(a, b)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there are no cores in the memory')
    def test_on_cards(self):
        """The senders themselves, in a trace: they are asked beside one product, and bring the weights of the third one while the cores read those of the second. Beside that they can be asked
        for those of a fourth one, which come while the third one still has its own. The same bits, and the us of all."""
        from tests.test_nn_moe import NANO, Random
        cards, s, w = self.cards, replace(NANO, inner=1024*self.cards.n), Random(self.rng)
        for name, shape in ('e.up', (s.experts*s.io, s.inner)), ('e.down', (s.experts*s.inner, s.io)):
            w.add(name, shape, 'mxfp4')
        ring = Ahead(cards, [], experts=Experts(cards, w, 'e', s))
        self.assertTrue(ring.mail, 'the memory does not bring anything')
        for first, second, third, rows, blocks, *more in (('few', 'mix', 'deep', 8, None), ('down', 'mix', 'both', 8, None), ('few', 'down', 'mix', 8, 4), ('few', 'mix', 'down', 32, 5),
                                                          ('few', 'down', 'both', 8, None, 'mix'), ('few', 'both', 'mix', 32, 7, 'deep')):
            with self.subTest(third, rows=rows, blocks=blocks, more=more):
                some = [self.matrices[name] for name in (first, second, third, *more)]
                xs = [self.inputs(m, rows) for m in some]

                def step(asks):
                    ring.begin()
                    y = []
                    for i in 0, 1:                              # the first two products, and beside each what one of the others wants to have
                        with launched(cards):
                            if asks and i < len(some)-2:
                                self.assertTrue(some[2+i].expect(blocks))
                            y.append(some[i].step(*xs[i], narrow=i < len(some)-2))
                    return [*y, *(m.step(*x) for m, x in zip(some[2:], xs[2:]))]
                made, both = {}, {}
                for asks in True, False:
                    step(asks)
                    both[asks] = Recording(cards, lambda: made.__setitem__(asks, step(asks)))
                for _ in range(200):
                    new = bf16(self.rng.standard_normal((xs[2][0].shape[-2], xs[2][0].shape[-1]), 'f'))
                    cards.tt.copy_host_to_device_tensor(on_host(cards, [new]*cards.n), xs[2][0])
                    for recording in both.values():
                        recording.run(blocking=True)
                    for a, b in zip(made[True], made[False]):
                        for got, want in zip(get(cards, a), get(cards, b)):
                            np.testing.assert_array_equal(got, want)
                for asks, recording in both.items():
                    measure.step(cards, f'{third}, {rows} rows, {(blocks or "all") if asks else "no"} blocks from L1', lambda: recording.run(blocking=True))
                    recording.close()
        ring.close()


class Products(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = cards(trace_bytes=32 << 20)
        cls.addClassCleanup(cls.cards.close)
        cls.grid = cls.cards.grid
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        rng, cls.exact, writer = np.random.default_rng(5), {}, Writer(Path(folder.name)/'set', {})
        for name, (inputs, outputs, format) in MATRICES.items():
            w = rng.standard_normal((inputs, outputs), 'f')*4/inputs**.5        # makes products of about 4
            writer.add(name, w, format)
            cls.exact[name] = unpack(pack(w, format), format, w.shape)
        writer.close()
        cls.weights = Weights(Path(folder.name)/'set')

    def setUp(self):
        self.cards.grid = self.cards.tt.CoreCoord(self.grid.x, 2)           # 22 cores: a line of few columns has several on a core
        self.rng, self.errors = np.random.default_rng(7), []

    def tearDown(self):
        if self.errors:
            name, (error, most) = self.id().split('.')[-1], np.max(self.errors, 0)
            print(f'{name}: error/RMS up to {error:.5f}, of one number beyond rounding {most:.5f}')

    def rows(self, count, columns):
        return bf16(self.rng.standard_normal((count, columns), 'f'))

    def everywhere(self, x):
        return put(self.cards, [x]*self.cards.n)

    def product(self, x, block, i):
        """What card i has of it."""
        n, w = self.cards.n, part(self.exact[block.name], 1, 0, 1)
        p = block.parts or n
        if block.split == 'outputs':
            w = part(w, 1, i*p//n, p)
        elif block.split == 'inputs':
            x, w = part(x, 1, i*p//n, p), part(w, 0, i*p//n, p)
        return x @ w

    def swiglu(self, x, z, i):
        """silu(x q + z up) * (x up + z q)"""
        a, b, c, d = (self.product(v, Block(name), i) for v, name in ((x, 'q'), (z, 'up'), (x, 'up'), (z, 'q')))
        return silu(a+b)*(c+d)

    def compare(self, got, net, want, most=.005):
        """got: of the cards here. want(i): what card i has side by side. most: how far a single number may be off, beyond rounding."""
        for i, g in zip(here(self.cards), got, strict=True):
            g = g.reshape(-1, net.width).copy()
            for at, w in zip(net.starts, want(i), strict=True):
                y, rms = g[:, 32*at:][:, :w.shape[1]], np.sqrt(np.square(w).mean())
                # Half a step of BF16 is 1/256 of a number at most. What is more than that comes from the calculation.
                self.errors.append((np.sqrt(np.square(y-w).mean())/rms, (np.abs(y-w)-np.abs(w)/256).max()/rms))
                self.assertLess(self.errors[-1][0], .005)
                self.assertLess(self.errors[-1][1], most)
                y[:] = 0
            np.testing.assert_array_equal(g, 0)                 # what is between the products

    def test_side_by_side(self):
        row = [Block('q'), Block('k', parts=self.cards.n//2 or 1), Block('a', None), Block('g'), Block('one', None)]
        net = Matrix(self.cards, self.weights, row)
        self.assertEqual((net.at, net.width//32, net.each), {
            1: (dict(q=0, k=32, a=40, g=48, one=79), 80, 4), 2: (dict(q=0, k=16, a=21, g=30, one=46), 48, 3),
            4: (dict(q=0, k=8, a=12, g=20, one=28), 30, 2)}[self.cards.n])
        for rows in 8, 32:
            x = self.rows(rows, 256)
            on_card, before = self.everywhere(x), self.everywhere(np.ones((rows, net.width), 'f'))
            del before                                          # now ones are where the line will be
            y = net.step(on_card)
            self.assertEqual(y.memory_config(), line(self.cards, net.width, rows))
            self.compare(get(self.cards, y), net, lambda i: [self.product(x, b, i) for b in row])

    def test_bfp8(self):
        """x and y in BFP8: a product gives the next one its x."""
        up, down = Matrix(self.cards, self.weights, ['gate', 'other'], 'swiglu', steps='bfp8'), Matrix(self.cards, self.weights, Block('k', None))
        for rows in 8, 32:
            for x, net, blocks in ((self.rows(rows, 512), up, ['gate', 'other']), (self.rows(rows, 256), down, ['k'])):
                x = lines.put(self.cards, x, 'bfp8')
                given, y = lines.get(x), net.step(x)
                for i in here(self.cards):
                    got = lines.get(y, divmod(i, self.cards.shape[1]))[:, :net.width]
                    want = [self.product(given, Block(b) if net is up else Block(b, None), i) for b in blocks]
                    want = silu(want[0])*want[1] if net is up else want[0]
                    # What the format takes, and a little more for the way there
                    least = np.square(unpack(pack(want, 'bfp8'), 'bfp8', want.shape)-want).mean() if net is up else 0
                    self.assertLess(np.square(got[:, :want.shape[1]]-want).mean(), 1.1*least+.003**2*np.square(want).mean(), rows)

    def test_below_each_other(self):
        """And the inputs divided: x has all of them, or those of the card."""
        n = self.cards.n
        with self.assertRaises(ValueError):
            Matrix(self.cards, self.weights, [['q'], ['k']])
        with self.assertRaises(ValueError):
            Matrix(self.cards, self.weights, ['q', Block('a', 'inputs')])
        # The last number: of the matrices in the memory. One for both, if they have the same format and the first one ends with a whole
        # piece: 8 rows of tiles for one column on a core, 4 for two.
        cases = ((Block('a', None), Block('down', 'inputs'), False, 1), (Block('q', None), Block('up', 'inputs'), True, 1),
                 (Block('a', 'inputs'), Block('down', 'inputs'), True, 1 if n == 1 else 2), (Block('a', None), Block('odd', 'inputs'), False, 2),
                 (Block('a', None), Block('odd', 'inputs', n//2 or 1), True, 2))
        for upper, lower, whole, matrices in cases:
            net = Matrix(self.cards, self.weights, [[upper], [lower]])
            self.assertEqual((net.at, net.width), ({upper.name: 0, lower.name: 0}, MATRICES[upper.name][1]))
            self.assertEqual((net.runs[0].rows[0], len(net.runs[0].matrices)), (8 if upper.split is None else 8//n, matrices))
            for rows in 8, 32:
                x, z = self.rows(rows, 256), self.rows(rows, MATRICES[lower.name][0])
                y = net.step(self.everywhere(x), self.everywhere(z) if whole else put(self.cards, [part(z, 1, i, n) for i in range(n)]))
                self.compare(get(self.cards, y), net, lambda i: [self.product(x, upper, i)+self.product(z, lower, i)])

    def test_folds(self):
        """Several cores have a column together: a matrix with 8 rows of tiles in two parts and in four, as it is and for ahead.py."""
        self.cards.grid, block, tiles = self.grid, Block('a'), -(-MATRICES['a'][1]//(32*self.cards.n))
        for folds, deep, act, f in (2, 0, None, lambda y: y), (4, 1, 'relu2', relu2), (2, 2, 'relu2', relu2):
            net = Matrix(self.cards, self.weights, block, act, deep=deep, cores=folds*tiles)
            self.assertEqual((net.folds, net.runs[0].cores, net.runs[0].rows, net.width//32), (folds, folds*tiles, [8], tiles))
            for rows in 8, 32:
                x = self.rows(rows, 256)
                self.compare(get(self.cards, net.step(self.everywhere(x))), net, lambda i: [f(self.product(x, block, i))], .01 if act else .005)
            x = self.rows(96, 256)
            y = self.cards.read(net.chunk(self.cards.put(x[None, None], self.cards.tt.bfloat16)))
            self.compare(y, net, lambda i: [f(self.product(x, block, i))], .01 if act else .005)
        self.assertEqual([Matrix(self.cards, self.weights, block, cores=n).folds for n in (0, tiles, 3*tiles, 2*tiles+1)], [1, 1, 1, 1])

    def test_far(self):
        """The first blocks on so many cores, and those in another format behind them, a column on each: these send their outputs to the line."""
        self.cards.grid, n = self.grid, self.cards.n
        for names, cores, deep, want in ((('gate', 'down'), 16, 1, (3, 2)), (('q', 'g', 'one'), 64, 0, (1, 2)), (('q', 'g', 'one'), 16, 3, (2, 1)),
                                         (('q', 'up', 'a'), 72, 1, (1, 1))):              # and eight cores have only zeros
            row = [Block(name, None if name in ('down', 'one') else 'outputs') for name in names]
            net, inputs = Matrix(self.cards, self.weights, row, deep=deep, cores=cores//n), MATRICES[names[0]][0]
            self.assertEqual((net.each, net.folds, len(net.runs), net.runs[0].cores), (*want, 2, cores//n))
            for rows in 8, 32:
                x = self.rows(rows, inputs)
                on_card, before = self.everywhere(x), self.everywhere(np.ones((rows, net.width), 'f'))
                del before                                      # now ones are where the line will be
                self.compare(get(self.cards, net.step(on_card)), net, lambda i: [self.product(x, b, i) for b in row])
            x = self.rows(96, inputs)
            y = self.cards.read(net.chunk(self.cards.put(x[None, None], self.cards.tt.bfloat16)))
            self.compare(y, net, lambda i: [self.product(x, b, i) for b in row])

    def test_phases(self):
        """For weights in BFP4 two phases of the FPU are all four (kernels/nn_fpu.hpp): the same to the bit, with small and with large tiles."""
        for net, inputs in ((Matrix(self.cards, self.weights, [Block('q', None)]), 256),
                            (Matrix(self.cards, self.weights, [Block('gate', None), Block('other', None)], 'swiglu'), 512)):
            for rows in 8, 32:
                x = self.everywhere(self.rows(rows, inputs))
                two = get(self.cards, net.step(x))
                with patch.object(dense, 'phases', lambda fidelity, *formats: ('HiFi4', False)):
                    four = get(self.cards, net.step(x))
                np.testing.assert_array_equal(two, four)

    def test_acts(self):
        x = self.rows(32, 256)
        for act, f in ('silu', silu), ('relu2', relu2):
            net = Matrix(self.cards, self.weights, ['q', 'a'], act)
            self.compare(get(self.cards, net.step(self.everywhere(x))), net, lambda i: [f(self.product(x, Block(b), i)) for b in 'qa'])
        net = Matrix(self.cards, self.weights, ['q', 'up'], 'swiglu')
        self.assertEqual((net.at, net.width), (dict(q=0, up=0), 1024//self.cards.n))
        y = net.step(self.everywhere(x))
        self.compare(get(self.cards, y), net, lambda i: [silu(self.product(x, Block('q'), i))*self.product(x, Block('up'), i)])
        z = self.rows(32, 256)
        y = Matrix(self.cards, self.weights, [['q', 'up'], ['up', 'q']], 'swiglu').step(self.everywhere(x), self.everywhere(z))
        self.compare(get(self.cards, y), net, lambda i: [self.swiglu(x, z, i)])

    def test_pairs_on_two_cores(self):
        """24 pairs of columns on 16 cores, three columns on each: the bits are those of 12 cores with two pairs."""
        row = [Block('gate', None), Block('other', None)]
        for steps in 'bf16', 'bfp8':
            net, plain = (Matrix(self.cards, self.weights, row, 'swiglu', deep=deep, steps=steps) for deep in (True, False))
            self.assertEqual([(m.runs[0].cores, m.columns, m.each, m.width) for m in (net, plain)], [(16, 3, 2, 768), (12, 4, 2, 768)])
            for rows in 8, 32:
                x = self.rows(rows, 512)
                on_card, before = self.everywhere(x), self.everywhere(np.ones((rows, net.width), 'f'))
                del before
                with recorded(self.cards, lambda: net.step(on_card)) as (y, again):
                    want = self.lines(plain.step(on_card))
                    for _ in range(3):
                        again()
                        for got, w in zip(self.lines(y), want, strict=True):
                            np.testing.assert_array_equal(got, w, f'{rows} rows in {steps}')
                if steps == 'bf16':
                    self.compare(want, net, lambda i: [silu(self.product(x, row[0], i))*self.product(x, row[1], i)])
        many = self.cards.put(self.rows(320, 512)[None, None], self.cards.tt.bfloat16)
        for got, w in zip(self.cards.read(net.chunk(many)), self.cards.read(plain.chunk(many)), strict=True):
            np.testing.assert_array_equal(got, w)

    def lines(self, y):
        """Of a line in any format, what the cards of this host have."""
        return [lines.get(y, divmod(i, self.cards.shape[1])) for i in here(self.cards)]

    def test_trace(self):
        cards, row = self.cards, [Block('q'), Block('a', None)]
        net = Matrix(cards, self.weights, row, 'silu')
        for rows in 8, 32:
            first, second = self.rows(rows, 256), self.rows(rows, 256)
            x = self.everywhere(first)
            with recorded(cards, lambda: net.step(x)) as (y, again):
                for now in second, first:
                    cards.tt.copy_host_to_device_tensor(on_host(cards, [now]*cards.n), x)
                    again()
                    self.compare(get(cards, y), net, lambda i: [silu(self.product(now, b, i)) for b in row])

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'too large')
    def test_size(self):
        """The FFN of Glimmer: is there room for it on a card, and how long does it take?"""
        tt, cards, n = self.cards.tt, self.cards, self.cards.n
        cards.grid = self.grid
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            shapes = dict(gate=(6656, 19968), up=(6656, 19968), down=(19968, 6656))
            some = {name: large(writer, self.rng, name, *shape) for name, shape in shapes.items()}
            writer.close()
            weights = Weights(Path(folder)/'set')
            gate_up, down = Matrix(cards, weights, ['gate', 'up'], 'swiglu'), Matrix(cards, weights, Block('down', 'inputs'))

        def product(name, x, i=None):
            """With the inputs of card i, or with all."""
            columns, w = some[name]
            mine = slice(None) if i is None else columns*n//x.shape[1] == i
            return x[:, columns[mine]] @ w[mine]
        for rows in 8, 32, 2048:
            for name, net, columns, want in (
                    ('gate and up', gate_up, 6656, lambda x: lambda i: [part(silu(product('gate', x))*product('up', x), 1, i, n)]),
                    ('down', down, 19968, lambda x: lambda i: [product('down', x, i)])):
                x = np.zeros((rows, columns), 'f')
                x[:, some['down' if net is down else 'gate'][0]] = self.rows(rows, 160)
                if rows <= 32:
                    on_card = self.everywhere(x)
                    with recorded(cards, lambda: net.step(on_card)) as (y, again):
                        again()
                        took, y = again(5), get(cards, y)
                else:
                    on_card = cards.put(x[None, None], tt.bfloat16)
                    for _ in range(2):
                        tt.synchronize_device(cards.mesh)
                        start = time.monotonic()
                        y = net.chunk(on_card)
                        tt.synchronize_device(cards.mesh)
                        took = 1e6*(time.monotonic()-start)
                    y = cards.read(y)
                print(f'{n} cards, {rows} rows, {name}: {took:.0f} us')
                self.compare(y, net, want(x))

    def test_chunk(self):
        row = [Block('q'), Block('one', None), Block('a', None)]
        net = Matrix(self.cards, self.weights, row)
        for rows in 64, 96:
            x = self.rows(rows, 256)
            y = net.chunk(self.cards.put(x[None, None], self.cards.tt.bfloat16))
            self.assertEqual((tuple(y.shape), y.dtype, y.memory_config()),
                             ((1, 1, rows, net.width), self.cards.tt.bfloat16, self.cards.tt.DRAM_MEMORY_CONFIG))
            self.compare(self.cards.read(y), net, lambda i: [self.product(x, b, i) for b in row])

    def test_chunk_acts(self):
        """What is behind a product of many rows, and behind the sum of two."""
        x, z, v = self.rows(64, 256), self.rows(64, 512), self.rows(64, 480)
        on_card = [self.cards.put(a[None, None], self.cards.tt.bfloat16) for a in (x, z, v)]
        upper = Block('a', None)
        for act, f, most in (None, lambda y: y, .005), ('silu', silu, .005), ('relu2', relu2, .01):         # a square has twice the error
            net = Matrix(self.cards, self.weights, ['q', 'a'], act)
            self.compare(self.cards.read(net.chunk(on_card[0])), net, lambda i: [f(self.product(x, Block(b), i)) for b in 'qa'], most)
            for lower, w, there in ((Block('down', 'inputs'), z, on_card[1]), (Block('odd', 'inputs'), v, on_card[2]))[:1 if act else 2]:   # one matrix, two
                net = Matrix(self.cards, self.weights, [[upper], [lower]], act)
                y = net.chunk(on_card[0], there)
                self.compare(self.cards.read(y), net, lambda i: [f(self.product(x, upper, i)+self.product(w, lower, i))], most)
        net = Matrix(self.cards, self.weights, ['q', 'up'], 'swiglu')
        want = silu(self.product(x, Block('q', None), 0))*self.product(x, Block('up', None), 0)
        self.compare(self.cards.read(net.chunk(on_card[0])), net, lambda i: [part(want, 1, i, self.cards.n)])
        z = self.rows(64, 256)
        there = self.cards.put(z[None, None], self.cards.tt.bfloat16)
        y = Matrix(self.cards, self.weights, [['q', 'up'], ['up', 'q']], 'swiglu').chunk(on_card[0], there)
        self.compare(self.cards.read(y), net, lambda i: [self.swiglu(x, z, i)])


if __name__ == '__main__':
    unittest.main()
