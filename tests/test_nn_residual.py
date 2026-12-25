"""The residual of a step and its norms (nn/residual.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_residual. On a card it also
prints times."""
import os
import time
import unittest

import numpy as np

from rapidtt.nn.launch import FORMATS, Marks
from rapidtt.nn.rows import Rows, Run, line
from rapidtt.nn.weights import unpack
from tests.on_cards import cards, soil

WIDTH, BEFORE, BEHIND = 6656, 1e-5, 1e-8
FACTOR = 2*2**-11                   # what the factor of a row can be off: it has eleven bits, and the sums that it comes from not many more
BFP8 = 2**-7                        # what the packer may be off, for 1 as the largest of the 16 numbers that share an exponent: half of a step
ROUND = 2**-8+FACTOR                # and a number in BF16 behind it


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def norm(x, eps, scale):
    return x/np.sqrt(np.square(x.astype(float)).mean(-1, keepdims=True)+eps)*scale


# Where the bytes of a tile of 8 rows in BFP8 are in one of 32: the exponents of the rows in both halves, then the numbers
SMALL = np.r_[0:8, 16:24, 64:192, 320:448]


def put(cards, a, format='bf16'):
    """A line with these rows, the same on all cards."""
    tt, (rows, width) = cards.tt, a.shape
    x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), getattr(tt, FORMATS[format]), layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
    return x.to(cards.mesh, line(cards, width, rows))


def get(x, card=(0, 0)):
    """The rows of a line."""
    import ttnn as tt
    if x.dtype == tt.bfloat8_b:
        rows, width = x.shape[-2], x.shape[-1]
        got = np.asarray(x.cpu().host_buffer().get_shard(tt.MeshCoordinate(*card)).__array__()).view(np.uint8).reshape(width//32, -1)
        tiles = np.zeros((width//32, 1088), np.uint8)
        tiles[:, SMALL if rows == 8 else slice(None)] = got
        return unpack(tiles, 'bfp8', (32, width))[:rows]
    a = np.asarray(x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(*card)).__array__())
    a = a.view('<f4') if x.dtype == tt.float32 else (a.view('<u2').astype('<u4') << 16).view('<f4')
    return a.reshape(x.shape[-2], x.shape[-1])


def repeated(cards, f, many=50):
    """The time of f() in us, recorded and replayed."""
    tt = cards.tt
    f()
    trace = tt.begin_trace_capture(cards.mesh, cq_id=0)
    for _ in range(many):
        f()
    tt.end_trace_capture(cards.mesh, trace, cq_id=0)
    tt.execute_trace(cards.mesh, trace, cq_id=0, blocking=True)
    start = time.monotonic()
    for _ in range(3):
        tt.execute_trace(cards.mesh, trace, cq_id=0, blocking=True)
    us = 1e6*(time.monotonic()-start)/3/many
    tt.release_trace(cards.mesh, trace)
    return us


class Step(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=16 << 20)
        self.addCleanup(self.cards.close)

    def net(self, rng, behind=BEHIND, out='bf16'):
        from rapidtt.nn.residual import Residual
        scales = bf16(1+.3*rng.standard_normal((5, WIDTH), 'f'))
        return Residual(self.cards, scales, (BEFORE, behind), out=out), scales

    def soil(self):
        """Fill the L1 with large numbers, as the program before may have left it."""
        tt, grid = self.cards.tt, self.cards.grid
        memory = tt.create_sharded_memory_config((grid.x*grid.y, 1 << 18), tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT,
                                                 orientation=tt.ShardOrientation.ROW_MAJOR)
        self.cards.put(np.full((grid.x*grid.y, 1 << 18), np.float32(1e6).view('<u4')), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, memory=memory)

    def test_parts(self):
        rng = np.random.default_rng(0)
        self.soil()
        net, scales = self.net(rng)
        for rows in 8, 32:
            size = np.exp(2*rng.standard_normal((4, rows, 1), 'f'))
            e, *ys = bf16(rng.standard_normal((4, rows, WIDTH), 'f')*size)
            got = [get(net.begin(put(self.cards, e), 0))]
            x = norm(e, BEHIND, 1.)
            want, whole = [norm(x, BEFORE, scales[0])], abs(x)
            for i, y in enumerate(ys):
                got.append(get(net.add(put(self.cards, y), i, i+1)))
                part = norm(y, BEHIND, scales[i])
                x, whole = x+part, whole+abs(part)
                want.append(norm(x, BEFORE, scales[i+1]))
            np.testing.assert_array_less(abs(get(net.x[rows])-x), FACTOR*whole+1e-6)
            for a, b in zip(got, want):
                np.testing.assert_allclose(a, b, rtol=ROUND, atol=8*FACTOR, err_msg=rows)

    def test_bfp8(self):
        """What goes to the next product, in BFP8. The line with x for others stays in BF16."""
        rng = np.random.default_rng(3)
        self.soil()
        net, scales = self.net(rng, out='bfp8')
        for rows in 8, 32:
            x, y = bf16(rng.standard_normal((2, rows, WIDTH), 'f')*np.exp(2*rng.standard_normal((2, rows, 1), 'f')))
            got, (z, tap) = [get(net.begin(put(self.cards, x), 0))], net.add(put(self.cards, y), 0, 1, tap=True)
            got.append(get(z))
            np.testing.assert_allclose(get(tap), get(net.x[rows]), rtol=2**-7, atol=0)
            x = norm(x, BEHIND, 1.)
            want = [norm(x, BEFORE, scales[0]), norm(x+norm(y, BEHIND, scales[0]), BEFORE, scales[1])]
            for a, b in zip(got, want):
                most = np.abs(b.reshape(-1, 16)).max(1, keepdims=True)
                self.assertLess((np.abs(a-b).reshape(-1, 16)/most).max(), BFP8+8*FACTOR, rows)

    def test_no_norm_behind(self):
        """The parts are added as they are. And x itself comes back as a line."""
        rng = np.random.default_rng(1)
        self.soil()
        net, scales = self.net(rng, None)
        for rows in 8, 32:
            x, *ys = bf16(rng.standard_normal((3, rows, WIDTH), 'f')*np.exp(2*rng.standard_normal((3, rows, 1), 'f')))
            got = [get(net.begin(put(self.cards, x), 0))]
            want = [norm(x, BEFORE, scales[0])]
            for i, y in enumerate(ys):
                z, t = net.add(put(self.cards, y), None, i+1, tap=True)
                x = x+y
                got.append(get(z))
                want.append(norm(x, BEFORE, scales[i+1]))
                np.testing.assert_array_equal(get(net.x[rows]), x)
                np.testing.assert_allclose(get(t), x, rtol=2**-8, atol=0)
            for a, b in zip(got, want):
                np.testing.assert_allclose(a, b, rtol=ROUND, atol=8*FACTOR, err_msg=rows)

    def test_times(self):
        """The first rows, each times a number of its own."""
        rng = np.random.default_rng(2)
        net, scales = self.net(rng, None)
        for most, n in (8, 8), (16, 16), (32, 32):
            rows, times = Rows(self.cards, most, more=1), np.exp(rng.standard_normal((n, 1), 'f'))
            rows.send([Run(0, 0, [0]*n)], times)
            e, x = bf16(rng.standard_normal((rows.tile, WIDTH), 'f')), None
            x = e[:n]*times
            got = get(net.begin(put(self.cards, e), 2, rows, times=True))[:n]
            np.testing.assert_allclose(get(net.x[rows.tile])[:n], x, rtol=FACTOR)
            np.testing.assert_allclose(got, norm(x, BEFORE, scales[2]), rtol=ROUND)

    def test_rows(self):
        """Fewer rows than the tiles have: the others may hold anything before, and are 0 behind it."""
        rng = np.random.default_rng(4)
        self.soil()
        net, scales = self.net(rng, out='bfp8')
        for most, some in (8, (1, 4, 6, 8)), (32, (1, 15, 16, 19, 32)):
            rows = Rows(self.cards, most)
            for n in some:
                rows.send([Run(0, 0, [0]*n)])
                e, y = bf16(rng.standard_normal((2, most, WIDTH), 'f')*np.exp(2*rng.standard_normal((2, most, 1), 'f')))
                e[n:], y[n:] = np.nan, np.inf
                got = [get(net.begin(put(self.cards, e), 0, rows))]
                z, t = net.add(put(self.cards, y), 0, 1, tap=True)
                got.append(get(z))
                x = norm(e[:n], BEHIND, 1.)
                want, whole = [norm(x, BEFORE, scales[0])], abs(x)
                part = norm(y[:n], BEHIND, scales[0])
                x, whole = x+part, whole+abs(part)
                want.append(norm(x, BEFORE, scales[1]))
                np.testing.assert_array_less(abs(get(net.x[most])[:n]-x), FACTOR*whole+1e-6)
                for a, b in zip(got, want):
                    largest = np.abs(b.reshape(-1, 16)).max(1, keepdims=True)
                    self.assertLess((np.abs(a[:n]-b).reshape(-1, 16)/largest).max(), BFP8+8*FACTOR, (most, n))
                for a in (*got, get(net.x[most]), get(t)):
                    self.assertFalse(a[n:].any(), (most, n))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time(self):
        rng = np.random.default_rng(0)
        net, _ = self.net(rng, out='bfp8')
        for most, n in (8, 1), (8, 8), (32, 16), (32, 32):
            y, rows = put(self.cards, rng.standard_normal((most, WIDTH), 'f')), Rows(self.cards, most)
            rows.send([Run(0, 0, [0]*n)])
            net.begin(y, 0, rows)
            print(f'{n} of {most} rows: {repeated(self.cards, lambda: net.add(y, 1, 2)):.2f} us', flush=True)
            with Marks(self.cards) as marks:
                for _ in range(3):
                    net.add(y, 1, 2)
                print(marks.table({
                    (3, 2): 'compute begins', (3, 3): 'sums computed', (0, 5): 'mover sees them', (0, 6): 'sent to the root',
                    (1, 5): 'mover on NoC 1 sees them', (1, 6): 'sent to the root on NoC 1',
                    (0, 1): 'root: all have come', (3, 1): 'root: factors computed', (0, 2): 'root: mover sees them', (0, 3): 'root: sent',
                    (0, 7): 'factors are there', (3, 4): 'compute sees them', (3, 5): 'math is done', (4, 5): 'packed'}), flush=True)


class Chunk(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=16 << 20)
        self.addCleanup(self.cards.close)

    def residual(self, net, tall):
        """x, from the cores that have it."""
        parts, groups, turns, most = net._share(tall)
        tiles = self.cards.read(net.x)[0].view('<u2').reshape(-1, net.x.shape[-1]//512, 2, 2, 16, 16)
        x, begin = np.zeros((tall, net.width//32, 2, 2, 16, 16), '<u2'), [2*(p*(net.width//64)//parts) for p in range(parts+1)]
        for core in range(parts*groups):
            first, end = begin[core % parts], begin[core % parts+1]
            for turn, row in enumerate(range(core//parts, tall, groups)):
                x[row, first:end] = tiles[core, turn*most:][:end-first]
        return (x.astype('<u4') << 16).view('<f4').transpose(0, 2, 4, 1, 3, 5).reshape(32*tall, net.width)

    def test_parts(self):
        """Few rows that many cores share, and more rows than groups of cores. With norms behind the parts, and without."""
        from rapidtt.nn.residual import LongResidual, pieces
        c, tt, rng = self.cards, self.cards.tt, np.random.default_rng(0)
        soil(c)
        for tall, width, behind in (2, 6656, BEHIND), (2, 1280, None), (64, 128, BEHIND), (15, 6656, BEHIND):
            rows = 32*tall
            scales = bf16(1+.3*rng.standard_normal((5, width), 'f'))
            net = LongResidual(c, scales, (BEFORE, behind), rows)
            print(f'{rows} x {width}: a row on {pieces(tall, width//64, 110)} cores')
            e, *ys = bf16(rng.standard_normal((3, rows, width), 'f')*np.exp(2*rng.standard_normal((3, rows, 1), 'f')))

            def bring(x):
                return c.read(x)[0].reshape(rows, width)

            def part(y, scale):
                return y if behind is None else norm(y, BEHIND, scale)
            got, x = [bring(net.begin(c.put(e[None, None], tt.bfloat16), 0))], part(e, 1.)
            want, size = [norm(x, BEFORE, scales[0])], np.abs(x)
            sizes = [0]                                     # of all that has been added up in x, as the next product sees it
            tap = c.put(np.zeros((1, 1, rows, width), 'f'), tt.bfloat8_b)
            for i, y in enumerate(ys):
                got.append(bring(net.add(c.put(y[None, None], tt.bfloat16), i, i+1, tap if i else None)))
                y = part(y, scales[i])
                x, size = x+y, size+np.abs(y)
                want.append(norm(x, BEFORE, scales[i+1]))
                sizes.append(size/np.sqrt(np.square(x).mean(-1, keepdims=True)+BEFORE)*scales[i+1])
            # The residual is rounded to BF16 every time, and not to one side
            kept = self.residual(net, tall)
            off, most = kept-x, np.abs(kept.reshape(-1, 16)).max(1, keepdims=True)
            self.assertLess((np.abs(off)/size).max(), len(got)*2**-8+FACTOR, (rows, width))
            self.assertLess(abs((off*np.sign(x)).mean()/np.abs(x).mean()), 2**-11, (rows, width))
            self.assertLess((np.abs(bring(tap)-kept).reshape(-1, 16)/most).max(), BFP8+2**-9, (rows, width))
            chunk = Rows(c, rows)
            for count, tile in (1, 8), (rows, 32), (rows-21, 8):
                chunk.send([Run(0, 0, [0]*count)])
                row, *others = get(net.last(chunk, tile))
                np.testing.assert_array_equal(row, kept[count-1])
                self.assertFalse(np.any(others))
            for i, (a, b, s) in enumerate(zip(got, want, sizes)):
                most = np.repeat(np.abs(b.reshape(-1, 16)).max(1), 16).reshape(b.shape)
                # Each of the programs before has rounded x to BF16, and a part has had a factor of its own
                np.testing.assert_array_less(np.abs(a-b), (BFP8+FACTOR)*most+i*(2**-9+FACTOR)*s, (rows, width, i))

    def test_terms(self):
        """The norm of a sum of tensors in BFP8, an odd and an even number of them. Nothing else is kept."""
        from rapidtt.nn.residual import LongResidual
        c, tt, rng = self.cards, self.cards.tt, np.random.default_rng(1)
        soil(c)
        for tall, width, n in (2, 6656, 5), (64, 128, 4), (3, 1280, 2):
            rows = 32*tall
            scales = bf16(1+.3*rng.standard_normal((1, width), 'f'))
            net = LongResidual(c, scales, (BEFORE, None), rows, keep=False)
            ys = [c.put((rng.standard_normal((1, 1, rows, width), 'f')*np.exp(rng.standard_normal((rows, 1), 'f'))), tt.bfloat8_b) for _ in range(n)]
            got, *terms = (c.read(y)[0].reshape(rows, width) for y in (net.begin(ys, 0), *ys))
            want = norm(sum(terms), BEFORE, scales[0])
            most = np.abs(want.reshape(-1, 16)).max(1, keepdims=True)
            self.assertLess((np.abs(got-want).reshape(-1, 16)/most).max(), BFP8+2**-9, (rows, width, n))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time(self):
        from rapidtt.nn.residual import LongResidual
        c, tt = self.cards, self.cards.tt
        for rows in 480, 640, 960, 1920:                    # 1,920 on four cards, on two and on one
            net = LongResidual(c, np.ones((2, WIDTH), 'f'), (BEFORE, BEHIND), rows)
            y = c.put(np.ones((1, 1, rows, WIDTH), 'f'), tt.bfloat8_b)
            net.begin(y, 0)
            print(f'{rows} rows: {repeated(c, lambda: net.add(y, 0, 1), 20):.1f} us', flush=True)
            with Marks(c) as marks:
                net.add(y, 0, 1)
                print(marks.table({(3, i): name for i, name in enumerate(('begins', 'summed', 'the sums are here', 'factors', 'done'))}), flush=True)
            taps, ys = LongResidual(c, net, (BEFORE, None), rows, keep=False), [c.put(np.ones((1, 1, rows, WIDTH), 'f'), tt.bfloat8_b)]*5
            print(f'{rows} rows, the norm of a sum of five: {repeated(c, lambda: taps.begin(ys, 0), 20):.1f} us', flush=True)


if __name__ == '__main__':
    unittest.main()
