"""Converted weights (nn/weights.py): what the rounding does, and that n cards get the matrix between them."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.nets.ngrams import NGrams
from rapidtt.nn.weights import BITS, SET_LAYOUT, TILE_BYTES, Weights, Writer, pack, unpack
from rapidtt.ops import backend
from rapidtt.spec import CONFIG, precision
from rapidtt.v41 import bfp
from tools.convert import mistral5 as convert, tiles
from tools.convert.again import Making
from tools.convert.release import Set


class Formats(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.a = rng.standard_normal((70, 100), 'f')*np.exp(rng.standard_normal((70, 1), 'f')*4)
        self.a[3], self.a[:, 7] = 0, 0

    def test_values_that_fit_stay(self):
        for format in TILE_BYTES:
            once = unpack(pack(self.a, format), format, self.a.shape)
            np.testing.assert_array_equal(unpack(pack(once, format), format, once.shape), once, format)
        np.testing.assert_array_equal(unpack(pack(self.a, 'fp32'), 'fp32', self.a.shape), self.a)

    def test_rounding(self):
        """No code of either exponent is closer to a group of 16 than the one that pack() found."""
        for format, bits in BITS.items():
            if format == 'mxfp4':
                continue
            got = unpack(pack(self.a, format), format, self.a.shape)
            top, unit = (1 << bits-1)-1, 1 << bits-2
            group, mine = self.a[32:48, 32:48], got[32:48, 32:48]
            if format == 'bfp2_t':
                group, mine = group.T, mine.T
            for row, have in zip(group, mine):
                if not row.any():
                    continue
                e = np.floor(np.log2(np.abs(row).max()))
                errors = [np.square(np.clip(np.rint(row/2**x*unit), -top, top)/unit*2**x-row).sum() for x in (e, e+1)]
                self.assertAlmostEqual(np.square(have-row).sum(), min(errors), delta=1e-5*np.square(row).sum())
            self.assertFalse(np.signbit(got[got == 0]).any(), 'a negative zero')

    def test_mxfp4(self):
        """The FP4 of the releases stays as it is, also when tools/convert takes its codes, and the fast pack() gives the same bytes."""
        rng = np.random.default_rng(3)
        codes, exponents = rng.integers(0, 256, (96, 32), np.uint8), rng.integers(110, 130, (96, 2), np.uint8)
        a = convert.mxfp4(codes, exponents)
        self.assertEqual((a.shape, a[5, 34]), ((96, 64), (0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6)[codes[5, 17] & 15]*2.**(int(exponents[5, 1])-127)))
        np.testing.assert_array_equal(unpack(pack(a.T, 'mxfp4'), 'mxfp4', (64, 96)), a.T)
        try:
            backend()
        except OSError:
            self.skipTest('librapidtt.so')
        made = tiles.mxfp4(codes, exponents)
        np.testing.assert_array_equal(unpack(made, 'mxfp4', (64, 96)), a.T)
        other = made.copy()             # the second tile of kernels/nn_mxfp4.hpp, whose products replace those of the first
        other[:, 64:] ^= made[:, 64:] << 2 & made[:, 64:] & 0x44
        turned = a.T.reshape(2, 32, 3, 32).transpose(0, 3, 2, 1).reshape(64, 96)
        np.testing.assert_array_equal(1.375*unpack(other, 'bfp4', (64, 96))-.375*unpack(made, 'bfp4', (64, 96)), turned)
        self.assertFalse(((made[:, 64:, None] >> (0, 4) & 15) == 8).any() or ((other[:, 64:, None] >> (0, 4) & 15) == 8).any(), 'a negative zero')
        a = np.pad(self.a, ((0, 26), (0, 28)))
        for format in ('bfp2', 'bfp4', 'bfp8'):
            for x in (a, a.T):
                np.testing.assert_array_equal(tiles.pack(x, format), pack(x, format), format)

    def test_same_tiles_as_the_engine(self):
        """bfp.unpack() reads the pages of DeepSeek's experts: eight tiles and padding."""
        a = self.a[:64, :1].repeat(256, 1)*np.random.default_rng(2).standard_normal((64, 256), 'f')
        for format, page in (('bfp2', 2560), ('bfp4', 4608)):
            tiles = pack(a, format).reshape(2, 1, -1)
            pages = np.zeros((2, page), np.uint8)
            pages[:, :tiles.shape[-1]] = tiles[:, 0]
            np.testing.assert_array_equal(bfp.unpack(pages, 64, 256), unpack(tiles.reshape(16, -1), format, a.shape), format)


class Sets(unittest.TestCase):
    def test_parts(self):
        rng, folder = np.random.default_rng(1), Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        made = {f'm{i}': (rng.standard_normal(shape, 'f'), format) for i, (shape, format) in enumerate(
            (((256, 128), 'bfp4'), ((100, 200), 'bfp8'), ((64, 320), 'bfp2'), ((33, 40), 'bf16')))}
        w = Writer(folder, dict(model='toy'))
        for name, (a, format) in made.items():
            w.add(name, a, format, file=name[:1])
        w.add('scale', made['m0'][0][0], 'bf16')
        w.close()
        r = Weights(folder)
        self.assertEqual((r.about, r.shape('scale'), r.format('m1')), (dict(model='toy'), (1, 128), 'bfp8'))
        for name, (a, format) in made.items():
            whole = unpack(pack(a, format), format, a.shape)
            for split, axis in ((None, 0), ('inputs', 0), ('outputs', 1)):
                for n in (1, 2, 4):
                    parts = [r.part(name, split, i, n) for i in range(n if split else 1)]
                    self.assertEqual(len({p.shape for p in parts}), 1)
                    got = np.concatenate([unpack(p.tiles.reshape(-1, TILE_BYTES[format]), format, p.shape) for p in parts], axis)
                    np.testing.assert_array_equal(got[:a.shape[0], :a.shape[1]], whole, f'{name} {split} {n}')
                    self.assertFalse(got[a.shape[0]:].any() or got[:, a.shape[1]:].any())

    def test_wrong_tiles(self):
        w = Writer(Path(self.enterContext(tempfile.TemporaryDirectory()))/'set', {})
        with self.assertRaises(ValueError):
            w.add_tiles('m', pack(np.zeros((32, 32)), 'bfp4'), (32, 64), 'bfp4')
        w.add('m', np.zeros((32, 32)), 'bfp4')
        with self.assertRaises(ValueError):
            w.add('m', np.zeros((32, 32)), 'bfp4')


class Versions(unittest.TestCase):
    """layout and definition of a set (nn/weights.py)."""

    def folder(self, name='set'):
        return Path(self.enterContext(tempfile.TemporaryDirectory()))/name

    def made(self, definition=1, **changed):
        """A set, and its index changed afterwards. None: without the number."""
        folder = self.folder()
        w = Writer(folder, dict(model='toy'), definition)
        w.add('m', np.zeros((32, 32)), 'bfp4')
        w.close()
        index = json.loads((folder/'index.json').read_text()) | changed
        (folder/'index.json').write_text(json.dumps({k: v for k, v in index.items() if v is not None}))
        return folder

    def test_written_and_read(self):
        index = json.loads((self.made(3)/'index.json').read_text())
        self.assertEqual((index['layout'], index['definition']), (SET_LAYOUT, 3))
        Weights(self.made(3), 3)
        Weights(self.made(3))                           # no level: nobody asks

    def test_a_set_of_before_has_1(self):
        Weights(self.made(layout=None, definition=None), 1)
        with self.assertRaisesRegex(ValueError, 'has definition 1, and the level of precision is now definition 2: make the set again'):
            Weights(self.made(layout=None, definition=None), 2)

    def test_another_layout_or_definition(self):
        with self.assertRaisesRegex(ValueError, f'has layout {SET_LAYOUT+1}, and this program reads layout {SET_LAYOUT}'):
            Weights(self.made(layout=SET_LAYOUT+1))
        with self.assertRaisesRegex(ValueError, 'has definition 2'):
            Weights(self.made(2), 1)

    def test_profiles(self):
        for path in sorted((CONFIG/'precision').glob('*/*.json')):
            profile = json.loads(path.read_text())
            if 'source' not in profile:
                self.assertEqual(precision.load(path, None).definition, profile.get('definition', 1), path)
        path = self.folder('standard.json')
        path.parent.mkdir(exist_ok=True)
        for wrong in 0, '2', 1.5:
            path.write_text(json.dumps(dict(value={'*': 'bfp8'}, quality=None, definition=wrong)))
            with self.assertRaisesRegex(ValueError, 'definition is a whole number'):
                precision.load(path, None)
        path.write_text(json.dumps(dict(value={'*': 'bfp8'}, quality=None, definition=2)))
        self.assertEqual(precision.load(path, None).definition, 2)

    def test_converting(self):
        out = Set(self.folder(), dict(level='high'), self.made(), 2)
        self.assertEqual(out.index['definition'], 2)
        with self.assertRaisesRegex(ValueError, 'has layout'):
            Set(self.folder(), dict(level='high'), self.made(layout=SET_LAYOUT+1))
        folder = self.folder()
        Making(folder, dict(level='standard'), 1)       # begun, not finished
        Making(folder, dict(level='standard'), 1)
        with self.assertRaisesRegex(ValueError, 'has definition 1'):
            Making(folder, dict(level='standard'), 2)

    def test_ngrams(self):
        folder = self.folder()
        folder.mkdir()
        (folder/'ngrams.json').write_text(json.dumps(dict(layout=SET_LAYOUT+1, rows=1, width=128)))
        with self.assertRaisesRegex(ValueError, 'ngrams.json has layout'):
            NGrams(folder, SimpleNamespace(factors={0: []}))
