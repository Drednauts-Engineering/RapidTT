"""Products with the FP4 of the official releases as it is (kernels/nn_mxfp4.hpp): tools/sim 1 -m unittest tests.test_nn_mxfp4"""
import os
import unittest

import numpy as np

from rapidtt.nn.launch import Launch, Marks
from rapidtt.nn.weights import TILE_BYTES, pack, unpack
from tests.on_cards import cards

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
SHARE = np.array([.093, .180, .165, .135, .160, .132, .102, .033]*2)/2     # of these in the experts of Mistral 5 Nano
KERNEL = '../../tests/nn_mxfp4_'


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def turned(a):
    """Every tile transposed."""
    down, across = (n//32 for n in a.shape)
    return a.reshape(down, 32, across, 32).transpose(0, 3, 2, 1).reshape(a.shape)


def lines(x):
    """[8 or 32 rows, columns] as BF16 tiles of that height, the faces one behind the other."""
    rows, width = x.shape
    face = min(rows, 16)
    faces = x.reshape(rows//face, face, width//32, 2, 16).transpose(2, 0, 3, 1, 4)
    return (np.ascontiguousarray(faces, '<f4').view('<u4') >> 16).astype('<u2').reshape(width//32, -1)


def values(tiles, rows):
    """FP32 tiles of that height as [rows, columns]."""
    face = min(rows, 16)
    return tiles.view('<f4').reshape(len(tiles), rows//face, 2, face, 16).transpose(1, 3, 0, 2, 4).reshape(rows, -1)


def official(rng, inputs, outputs, exponents):
    """A matrix [inputs, outputs] as the releases have them: all values, a scale for 32 inputs of an output, and some of these without a value."""
    codes, scale = rng.choice(16, (outputs, inputs), p=SHARE), rng.integers(*exponents, (outputs, inputs//32))
    codes[(rng.random(scale.shape) < .05).repeat(32, 1)] = 0
    return (E2M1[codes]*np.exp2(scale.repeat(32, 1)-127)).T.astype('f')


class Products(unittest.TestCase):
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)

    def block(self, x, tiles, format, columns, way, units=1):
        """The products of the rows x with a matrix, on one core. Returns them, and the last tiles of B, or of W. way: NN_WAY in nn_mxfp4_compute.cpp."""
        tt, rows, p, core = self.cards.tt, len(x), Launch(self.cards), range(1)
        inner, high, each, made = len(tiles)//columns, (rows, 32), len(tiles)//units, 'bfp8' if way == 2 else 'bfp4'

        def put(a):
            return self.cards.put(a.view(np.uint32), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)

        def room(pages, bytes):
            spec = tt.TensorSpec(tt.Shape((pages, bytes//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
            return tt.allocate_tensor_on_device(spec, self.cards.mesh)
        inputs = {0: put(lines(x)), 1: put(tiles)}
        outputs = {16: room(columns, rows*128)} | ({2: room(each, TILE_BYTES[made])} if way else {})
        p.buffer(0, core, 'bf16', inner, tile=high), p.buffer(1, core, format, len(tiles)), p.buffer(2, core, made, each)
        p.buffer(16, core, 'fp32', columns, tile=high)
        for noc, tensors in (1, inputs), (0, outputs):
            p.move(KERNEL+'io', core, noc, common=[v for cb, t in tensors.items() for v in (cb, t.buffer_address(), t.shape[0], 4*t.shape[1])],
                   sheets=len(tensors), writer=noc == 0)
        p.compute(KERNEL+'compute', core, full=True, way=way, rows=rows, steps=inner//units, columns=columns, units=units)
        p.run(*inputs.values(), *outputs.values())
        got = [np.ascontiguousarray(self.cards.read(t)[0]) for t in outputs.values()]
        return values(got[0], rows), got[1].view(np.uint8) if way else None

    def check(self, inputs, outputs, units=1):
        """A matrix of so many tiles, in blocks one below the other."""
        rng = np.random.default_rng(5)
        w = official(rng, 32*inputs, 32*outputs, (100, 131))
        a, usual = pack(w, 'mxfp4'), pack(turned(w), 'bfp8')        # the values are the same
        np.testing.assert_array_equal(unpack(a, 'mxfp4', w.shape), w)
        np.testing.assert_array_equal(turned(unpack(usual, 'bfp8', w.shape)), w)
        for rows in 8, 32:
            x = bf16(rng.standard_normal((rows, 32*inputs), 'f')*np.exp(rng.standard_normal((rows, 1), 'f')))
            want = x.astype('d') @ w.astype('d')
            got, b = self.block(x, a, 'bfp4', outputs, 1, units)
            last = a[-len(b):]
            np.testing.assert_array_equal(b[:, :64], last[:, :64])
            np.testing.assert_array_equal(b[:, 64:], (last[:, 64:] << 2) & last[:, 64:] & 0x44 ^ last[:, 64:])
            other, _ = self.block(x, usual, 'bfp8', outputs, 0, units)
            loose, whole = self.block(x, a, 'bfp4', outputs, 2, units)
            np.testing.assert_array_equal(whole, usual[-len(whole):])
            less = (x.view('<u4') & 0xfffe0000).view('<f4').astype('d') @ w.astype('d')           # x without its last bit
            size = np.linalg.norm(x.astype('d'), axis=1)[:, None]*np.linalg.norm(w.astype('d'), axis=0)
            off, bar, rest = (np.sqrt(np.square((y-z)/np.where(size, size, 1)).mean()) for y, z in ((got, want), (other, want), (loose, less)))
            print(f'{inputs} x {outputs} tiles, {rows} rows: off by {off:.3g} |x| |w|, the product of TT-Metal with BFP8 by {bar:.3g}, and the one with '
                  f'W and the upper bits of x by {rest:.3g} from what it should be', flush=True)
            with self.subTest(rows=rows):
                self.assertLess(off, 1.35*bar)          # why it can be more: kernels/nn_mxfp4.hpp. test_nn_moe.py has whole experts
                self.assertLess(rest, 1.1*bar)

    def test_up(self):
        self.check(24, 4)

    def test_down(self):
        self.check(4, 24)

    def test_long(self):
        self.check(128, 1)

    def test_units(self):
        self.check(12, 8, units=3)

    def test_odd(self):
        """Tiles for two halves of DST and a part of a third."""
        self.check(10, 4)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
class Clocks(unittest.TestCase):
    kernels = [('now', KERNEL+'clock')]

    def test_clocks(self):
        """Of one core with everything in its L1, for a tile of the weights: to make its B, and to multiply with both."""
        c = cards()
        self.addCleanup(c.close)
        rng, tt = np.random.default_rng(5), c.tt
        for steps, outs in (24, 4), (24, 2), (4, 6), (4, 3), (4, 2):
            w = pack(official(rng, 32*steps, 32*outs, (118, 125)), 'mxfp4')
            for rows in 8, 32:
                if outs*rows//8 > 8 and rows == 32:
                    continue
                x = lines(bf16(rng.standard_normal((rows, 32*steps), 'f')))
                for name, kernel in self.kernels:
                    inputs = {i: c.put(a.view(np.uint32), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT) for i, a in ((0, x), (1, w))}
                    out = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((outs, rows*32)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM), c.mesh)
                    with Marks(c) as marks:
                        p, core, high = Launch(c), range(1), (rows, 32)
                        p.buffer(0, core, 'bf16', steps, tile=high), p.buffer(1, core, 'bfp4', len(w)), p.buffer(2, core, 'bfp4', len(w))
                        p.buffer(16, core, 'fp32', outs, tile=high)
                        for noc, tensors in (1, inputs), (0, {16: out}):
                            p.move(KERNEL+'io', core, noc, common=[v for cb, t in tensors.items() for v in (cb, t.buffer_address(), t.shape[0], 4*t.shape[1])],
                                   sheets=len(tensors), writer=noc == 0)
                        p.compute(kernel, core, full=True, rows=rows, steps=steps, outs=outs)
                        p.run(*inputs.values(), out)
                        at = c.read(marks.words)[0].reshape(-1, 5, 16)[0, 3].astype(int).reshape(4, 4)
                    took = np.diff(at, axis=1)[1:].mean(0)                  # the first time everything is slower
                    print(f'{name}, {rows} rows, {steps} x {outs} tiles: {took[0]/len(w):.1f} clocks for a tile B, {took[1]/len(w):.1f} for the products with '
                          f'A and B, {took[2]:.0f} to finish; {np.diff(at, axis=1).tolist()}', flush=True)


if __name__ == '__main__':
    unittest.main()
