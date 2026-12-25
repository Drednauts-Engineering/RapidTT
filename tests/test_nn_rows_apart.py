"""How an expert in mxfp4 stands in the memory when a step reads only some rows of `down` (rapidtt/nn/moe.py: rows_apart). The same in NumPy, for the tests of the kernels too. No card.

A unit has 32*COLUMNS inner values (Flash 64, Nano 128) and 110,592 bytes:
    up         55,296   96 tiles: input tile k, column c -> tile COLUMNS*k+c
    exponents   6,144   [2*COLUMNS][32*width] bytes: for inner values 16g to 16g+15, one byte per output, four SFPU vectors to a vector of words (outputs() below)
    rows       49,152   [32*COLUMNS][16*width] bytes: code of output o in the lower four bits of byte o//2 if o is even, otherwise the upper four
What a code is worth: WORTH[code] * 2**(exponent-129)."""
from ctypes import CDLL, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import moe, weights
from tools.convert import tiles

TILE, UPPER, LOWER = 576, 7680, 6144                    # bytes: of a tile, and of a unit in a bank those of `up` with the exponents, and those of the rows
WORTH = np.array([0, 1, 2, 3, 4, -.5, 6, 1.5, 0, -1, -2, -3, -4, .5, -6, -1.5], 'f')


def outputs(width):
    """Whose output each byte of the exponents belongs to. Lane (r, c) of vector k has those of the same lane of vectors 4*k to 4*k+3.
    Each vector is four rows of DST, the even columns and the odd ones in consecutive vectors."""
    pair, r, c, odd, byte = np.ogrid[:width//8, :4, :8, :2, :4]
    u = 4*(2*pair+odd)+byte
    return (16*(4*(u//2)+r)+2*c+u % 2).ravel()


def split(unit, width):
    """unit: [192, 576], the tiles of a unit in the order of moe.units() before their pages are rolled over the banks. Returns up [96, 576], exponents and rows in bytes"""
    columns = 96//width
    down = unit[96:].reshape(8, columns, width//8, TILE).transpose(1, 0, 2, 3).reshape(columns, width, TILE)
    e = down[:, :, :64].reshape(columns, width, 2, 2, 16).transpose(0, 3, 1, 2, 4).reshape(2*columns, 32*width)
    data = down[:, :, 64:].reshape(columns, width, 2, 2, 16, 8)
    codes = np.stack([data & 15, data >> 4], -1).reshape(columns, width, 2, 2, 16, 16).transpose(0, 3, 5, 1, 2, 4).reshape(32*columns, 32*width)
    return unit[:96], e[:, outputs(width)], codes[:, ::2] | codes[:, 1::2] << 4


def values(exponents, rows, width):
    """`down` of a unit in FP32, [inner values, outputs]"""
    codes = np.stack([rows & 15, rows >> 4], -1).reshape(len(rows), -1)
    e = np.empty_like(exponents)
    e[:, outputs(width)] = exponents
    return WORTH[codes]*np.exp2(np.repeat(e, 16, 0).astype('f')-129)


def in_banks(units, width, often=None):
    """[8, bytes]: an expert of [units, 192, 576], as the banks have him. often: [units, inner values of a unit] whose rows come first, as many of each unit"""
    n, row = len(units), 16*width
    out = np.zeros((8, n*(UPPER+LOWER)), np.uint8)
    often = np.ones((n, 49152//row), bool) if often is None else often
    near = often[0].sum()//8*row                        # bytes of the first rows of a unit in a bank
    for u, unit in enumerate(units):
        up, exponents, rows = split(unit, width)
        for x in range(8):
            at = out[(x+u) % 8, u*UPPER:]
            at[:6912], at[6912:7680] = up.reshape(-1)[6912*x:][:6912], exponents.reshape(-1)[768*x:][:768]
        for i, s in enumerate(np.argsort(~often[u], kind='stable')):
            at = u*near+i//8*row if i < often[u].sum() else n*near+u*(LOWER-near)+(i-often[u].sum())//8*row
            out[(i+u) % 8, n*UPPER+at:][:row] = rows[s]
    return out


def unrolled(pages):
    """[units, 192, 576] from the pages of moe.units()"""
    pages = pages.reshape(-1, 3, 8, 8*TILE)
    return np.stack([np.roll(x, -u, 1) for u, x in enumerate(pages)]).reshape(-1, 192, TILE)


class RowsApart(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(moe, 'SPARSE', False))               # whole tiles, if a test does not say otherwise

    def experts(self, width, inner, count=1, seed=0):
        """A set of weights in memory with so many experts, and their shape"""
        rng, s = np.random.default_rng(seed), moe.Shape(hidden=1024, experts=count, chosen=1, inner=inner, width=32*width, gated=False, activation='relu2')

        def some(inputs, outs):
            return tiles.mxfp4(rng.integers(0, 256, (outs, inputs//2), np.uint8), rng.integers(100, 140, (outs, inputs//32), np.uint8))
        have = {'e.up': (np.concatenate([some(32*width, inner) for _ in range(count)]), (count*32*width, inner)),
                'e.down': (np.concatenate([some(inner, 32*width) for _ in range(count)]), (count*inner, 32*width))}

        class Set:
            def format(self, name): return 'mxfp4'
            def shape(self, name): return have[name][1]
            def tiles(self, name): return have[name][0].reshape(have[name][1][0]//32, -1, TILE)
            def inner(self, part, parts): return part, parts
        return Set(), s

    def test_same_as_said(self):
        for width, inner in (48, 128), (48, 1792), (24, 256), (24, 1024):
            w, s = self.experts(width, inner, 2)
            with patch.object(moe, 'SPARSE', False):
                plain = moe.Load(w, 'e', 2, s)(range(2), 0, 1)
            with patch.object(moe, 'SPARSE', True):
                apart = moe.Load(w, 'e', 2, s)(range(2), 0, 1)
                np.testing.assert_array_equal(moe.Load(w, 'e', 2, s)(range(2), 0, 1, plain=True), plain)
            self.assertEqual(plain.shape, apart.shape)
            for a, b in zip(plain, apart):
                np.testing.assert_array_equal(b.reshape(-1, 8, 8*TILE).transpose(1, 0, 2).reshape(8, -1), in_banks(unrolled(a), width))

    def test_often(self):
        """The rows that are needed most often come first, and a card can have the part before the others alone."""
        for width, inner in (48, 1792), (24, 1024):
            w, s = self.experts(width, inner)
            plain, rng = moe.Load(w, 'e', 1, s)(range(1), 0, 1, plain=True)[0], np.random.default_rng(3)
            slots, units = s.columns*32, unrolled(plain)
            often = np.zeros((len(units), slots), bool)
            for u in often:
                u[rng.permutation(slots)[:moe.kept(s)]] = True
            got = moe.rows_apart(plain, s, np.packbits(often, -1, 'little')).reshape(-1, 8, 8*TILE).transpose(1, 0, 2).reshape(8, -1)
            np.testing.assert_array_equal(got, in_banks(units, width, often))
            often[1, np.flatnonzero(often[1])[0]] = False
            with self.assertRaises(ValueError):
                moe.rows_apart(plain, s, np.packbits(often, -1, 'little'))

    def test_two_bit_up(self):
        """Recover every exponent and code of bfp2_t from the banks. `down` must be byte for byte the same as with mxfp4 `up`."""
        def lines(up):
            # [inner, width, 2, 5]: one exponent and four bytes of codes for every 16 inputs of an output
            groups = np.concatenate([up[..., :64, None], up[..., 64:].reshape(*up.shape[:2], 64, 4)], -1)
            return groups.reshape(len(up), -1, 2, 2, 16, 5).transpose(1, 2, 4, 0, 3, 5).reshape(-1, len(up), 2, 5)

        make, apart = moe.backend().rapid_nn_units, moe.backend().rapid_nn_rows_apart
        make.argtypes = c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p, c_int64, c_void_p, c_void_p, c_uint32
        apart.argtypes = c_void_p, c_int64, c_int64, c_void_p, c_int64, c_void_p, c_uint32
        rng = np.random.default_rng(4)
        for width, count in (24, 32), (48, 56):
            w, s = self.experts(width, count*96//width*32)
            up = rng.integers(0, 256, (width, s.inner//32, 320), np.uint8)
            down = w.tiles('e.down')
            kept = moe.kept(s, 'bfp2_t')
            often = np.stack([rng.permutation(s.columns*32) < kept for _ in range(count)])
            for live in False, True:
                want = lines(up)
                if live:
                    slots = rng.permutation(s.inner).astype(np.uint16)
                    slots[::97] = 0xffff
                    there = slots != 0xffff
                    want[there], want[~there] = want[slots[there]], 0
                    four = moe.fewer_units(w.tiles('e.up'), down, s, slots)
                    two = np.empty_like(four)
                    self.assertEqual(make(up.ctypes.data, down.ctypes.data, width, s.inner, s.columns, slots.ctypes.data, count, two.ctypes.data, None, 320), 0)
                else:
                    four = moe.units(w.tiles('e.up'), down, s)[0]
                    two = moe.units(np.pad(up, ((0, 0), (0, 0), (0, 256)), constant_values=0xa5), down, s)[0]
                for first in None, often:
                    marks = None if first is None else np.packbits(first, -1, 'little')
                    ref = in_banks(unrolled(four), width, first)
                    regular = moe.rows_apart(four, s, marks).reshape(-1, 8, 4608).transpose(1, 0, 2).reshape(8, -1)
                    np.testing.assert_array_equal(regular, ref)
                    out = np.full(two.size, 0xa5, np.uint8)
                    self.assertEqual(apart(two.ctypes.data, width, count, None if marks is None else marks.ctypes.data, kept, out.ctypes.data, 320), 0)
                    self.assertTrue((out[count*24*3584:] == 0xa5).all())
                    banks = out[:count*24*3584].reshape(-1, 8, 3584).transpose(1, 0, 2).reshape(8, -1)
                    upper = banks[:, :count*4608].reshape(8, count, 4608)
                    np.testing.assert_array_equal(banks[:, count*4608:], ref[:, count*UPPER:])
                    np.testing.assert_array_equal(upper[..., 3840:], ref[:, :count*UPPER].reshape(8, count, UPPER)[..., -768:])
                    u, x = np.ogrid[:count, :8]
                    got = upper[(x+u) % 8, u, :3840].reshape(count, width, s.columns, 320).transpose(1, 0, 2, 3).reshape(up.shape)
                    np.testing.assert_array_equal(lines(got), want)

    def test_most_needed(self):
        """tools/convert/often.py marks the rows that a workload needs most often, as many of every unit as the format of `up` says, and weights.Often knows how many."""
        from tools.convert import often
        rng, s = np.random.default_rng(6), moe.Shape(hidden=1024, experts=3, chosen=1, inner=512, width=1536, gated=False, activation='relu2')
        counts = {'a': rng.permutation(3*1024).reshape(3, 1024), 'b': rng.permutation(3*1024).reshape(3, 1024)}
        for up, kept in ('mxfp4', 32), ('bfp2_t', 48):
            made = weights.Often(often.make(counts.__getitem__, ['a', 'b'], s, 2, up=up))
            self.assertEqual((made.kept, made.shares), (kept, 2))
            for name, of in counts.items():
                for share in range(2):
                    for e, bits in made.marks(name, share).items():
                        first, mine = np.unpackbits(bits, -1, bitorder='little').astype(bool), of[e, 512*share:][:512].reshape(8, 64)
                        self.assertEqual(first.sum(1).tolist(), [kept]*8)
                        for a, b in zip(first, mine):
                            self.assertGreater(b[a].min(), b[~a].max())

    @unittest.skipUnless(shutil.which('c++'), 'a C++ compiler')
    def test_in_ram(self):
        """An expert in the RAM of the host, of whom the card has the first part: the cores of a step get the other rows, and those that carry get him, wherever an address of 4 GB is in him. This is
        what cards do, and simulators do not."""
        kernels, rng = Path(moe.__file__).parents[1]/'kernels', np.random.default_rng(5)
        for (width, count), bits in ((shape, bits) for shape in ((48, 3), (24, 3)) for bits in (4, 2)):
            w, s = self.experts(width, count*96//width*32)
            plain, slots, tile, kept = moe.Load(w, 'e', 1, s)(range(1), 0, 1)[0], s.columns*32, 64+128*bits, moe.kept(s, 'mxfp4' if bits == 4 else 'bfp2_t')
            often = np.stack([rng.permutation(slots) < kept for _ in range(count)])
            marks, pages = np.packbits(often, -1, 'little'), plain
            if bits == 2:
                pages = moe.units(rng.integers(0, 256, (width, s.inner//32, tile), np.uint8), w.tiles('e.down'), s)[0]
            pages = moe.rows_apart(pages, s, marks, tile).reshape(-1, 8, 4*(tile+576))
            ram, whole = np.ascontiguousarray(pages.swapaxes(0, 1)).reshape(-1), pages.nbytes//8       # one bank behind the other, as Homes.keep() puts him there
            with tempfile.TemporaryDirectory() as folder:
                here = Path(folder)
                (here/'api/dataflow').mkdir(parents=True), (here/'api/dataflow/dataflow_api.h').touch(), (here/'nn_io.hpp').touch()
                for name in 'nn_experts_rows.hpp', 'host_read.hpp':
                    shutil.copy(kernels/name, here)
                subprocess.run(['c++', '-std=c++20', '-O1', '-Wall', '-Werror', '-Wno-unused', '-shared', '-fPIC', '-I', folder, f'-DNN_WIDTH={width}', f'-DNN_COLUMNS={s.columns}',
                                f'-DNN_KEPT={kept}', f'-DNN_UP_TILE={tile}', '-DNN_SIMULATED=0', Path(__file__).with_name('ram_rows.cpp'), '-o', here/'ram.so'], check=True)
                lib = CDLL(str(here/'ram.so'))
            lib.ram_row.argtypes = c_void_p, c_uint64, c_uint32, c_uint32, c_uint32, c_void_p, c_void_p
            lib.ram_piece.argtypes = c_void_p, c_uint64, c_uint32, c_uint32, c_uint32, c_void_p
            rows, got, first = [split(unit, width)[2] for unit in unrolled(plain)], np.empty(16384, np.uint8), count*moe.near(s, tile, kept)
            packets, reads = 0, 0
            for behind in [0, 64, *(64*rng.integers(0, ram.size//64, 60)).tolist()]:                   # so many bytes of him stand before that address
                at = (7 << 32)-behind
                for u, x in np.ndindex(count, slots):
                    n = lib.ram_row(ram.ctypes.data, at, count, u, x, marks[u].ctypes.data, got.ctypes.data)
                    self.assertEqual(n > 0, not often[u, x])
                    if n:
                        np.testing.assert_array_equal(got[:16*width], rows[u][x])
                        packets, reads = packets+n, reads+1
                for bank, piece in np.ndindex(8, -(-first//16384)):                                     # as Jobs of nn_carry.cpp
                    from_, size = bank*whole+16384*piece, min(16384, first-16384*piece)
                    n = lib.ram_piece(ram.ctypes.data, at, ram.size, from_, size, got.ctypes.data)
                    self.assertGreater(n, 0)
                    np.testing.assert_array_equal(got[:size], ram[from_:from_+size])
                    packets, reads = packets+n, reads+1
            print(f'{32*width} outputs, up in {bits} bits: {reads} reads in the RAM, {packets-reads} of them across an address of 4 GB')
            self.assertGreater(packets-reads, 10)

    def test_values(self):
        """The rows and the exponents have all of `down`."""
        for width, inner in (48, 256), (24, 512):
            w, s = self.experts(width, inner)
            units = unrolled(moe.Load(w, 'e', 1, s)(range(1), 0, 1, plain=True))
            got = np.concatenate([values(*split(u, width)[1:], width) for u in units])
            np.testing.assert_array_equal(got, weights.unpack(w.tiles('e.down').reshape(-1, TILE), 'mxfp4', (inner, 32*width)))

    def test_others_stay(self):
        """Another width, format or activation"""
        w, s = self.experts(16, 384)
        with patch.object(moe, 'SPARSE', True):
            self.assertFalse(moe.Load(w, 'e', 1, s).sparse)
            for shape, formats, yes in ((moe.Shape(1024, 8, 2, 128, 1536, False, 'relu2'), ('mxfp4', 'mxfp4'), True), (moe.Shape(1024, 8, 2, 128, 1536, False, 'relu2'), ('bfp4',), False),
                                        (moe.Shape(1024, 8, 2, 128, 1536, True, 'silu'), ('mxfp4',), False)):
                self.assertEqual(moe.sparse(shape, formats), yes)


if __name__ == '__main__':
    unittest.main()
