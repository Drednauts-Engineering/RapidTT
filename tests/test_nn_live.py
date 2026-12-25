"""Experts without the inner values that do nothing: native/live.cpp, tools/convert/live.py, and fewer_units() of rapidtt/nn/moe.py. On a host."""
from dataclasses import replace
import unittest

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.weights import Live, unpack
from tools.convert import live, tiles

SHAPE = moe.Shape(hidden=64, width=512, experts=5, chosen=2, inner=1024, gated=False, activation='relu2')      # of a host: 16 units of 2 columns


class Release:
    """Random experts. alive: [experts, inner], the inner values that do something"""
    def __init__(self, rng, width, alive):
        self.have = {}
        for e, some in enumerate(alive):
            for matrix, shape in dict(w1=(len(some), width), w2=(width, len(some))).items():
                codes = rng.integers(0, 16, shape, np.uint8)*(some if matrix == 'w2' else np.uint8(1))
                self.have[e, matrix] = codes[:, ::2] | codes[:, 1::2] << 4, rng.integers(116, 124, (shape[0], shape[1]//32), np.uint8)

    def codes(self, at, expert, matrix):
        return self.have[expert, matrix]


class Units(unittest.TestCase):
    def experts(self, alive, shares):
        """live.npz of these, and (expert, share, the tiles of up and down, their values [inner, width] both)"""
        release, shape = Release(np.random.default_rng(1), SHAPE.io, alive), replace(SHAPE, experts=len(alive))
        made, all_ = live.make(release, {'layers.4.mlp': 'layers.9.'}, shape, shares, say=lambda *_, **__: None), []
        for e in range(len(alive)):
            up, down = (release.codes(None, e, w) for w in ('w1', 'w2'))
            for share in range(shares):
                up_, down_ = tiles.mxfp4(*(np.split(x, shares)[share] for x in up)), tiles.mxfp4(*(np.split(x, shares, 1)[share] for x in down))
                values = unpack(up_, 'mxfp4', (SHAPE.io, SHAPE.inner)).T, unpack(down_, 'mxfp4', (SHAPE.inner, SHAPE.io))
                all_.append((e, share, up_.reshape(SHAPE.io//32, -1, 576), down_.reshape(SHAPE.inner//32, -1, 576), values))
        return Live(made), all_

    def test_those_that_do_something(self):
        """All of them are there, with their own row of up. Down is the same but where values share an exponent now that had two."""
        rng = np.random.default_rng(0)
        for shares in 1, 2:
            alive = rng.random((SHAPE.experts, shares*SHAPE.inner)) < np.array([1, .97, .7, .3, 0])[:, None]
            some, experts = self.experts(alive, shares)
            units = some.units('layers.4.mlp').tolist()
            self.assertEqual((units[0], units[-1], some.shares), (16, live.LEAST, shares))
            self.assertTrue(all(a >= b for a, b in zip(units, units[1:])), units)
            for e, share, up, down, (w1, w2) in experts:
                slots, mine = some.slots('layers.4.mlp', share), np.flatnonzero(alive[e][share*SHAPE.inner:][:SHAPE.inner] & w2.any(1))
                if e not in slots:
                    self.assertEqual(units[e], 16)
                    continue
                who = slots[e]
                there = np.flatnonzero(who != 0xffff)
                self.assertEqual((len(who), sorted(who[there].tolist())), (64*units[e], mine.tolist()))
                self.assertEqual(units[e], max(live.LEAST, max(-(-np.count_nonzero(x)//64) for x in np.split(alive[e], shares))))
                rounded, plain = np.zeros((2, 2))
                a, b = tiles.slot_values(moe.fewer_units(up, down, SHAPE, who, rounded), SHAPE.io//32)
                np.testing.assert_array_equal(a[there], w1[who[there]])
                self.assertFalse(np.delete(a, there, 0).any() or np.delete(b, there, 1).any(), 'nobody is there')
                off, all_ = b[:, there].T-w2[who[there]], np.square(w2).sum()
                self.assertAlmostEqual(np.count_nonzero(off)/max(np.count_nonzero(w2), 1), rounded[0], delta=1e-6)
                self.assertAlmostEqual(np.square(off).sum()/max(all_, 1e-30), rounded[1], delta=1e-6)
                # In the order of their numbers they would have less in common
                moe.fewer_units(up, down, SHAPE, np.concatenate([mine, np.full(len(who)-len(mine), 0xffff)]).astype('<u2'), plain)
                print(f'{len(mine)} of {SHAPE.inner} in {units[e]} units: {rounded[0]:.4f} of the values of down are others, an error of {rounded[1]:.1e}. In their order: '
                      f'{plain[0]:.4f}, {plain[1]:.1e}')
                self.assertTrue(rounded[1] < .8*plain[1] or not len(mine))

    def test_whole_groups(self):
        """If all 16 of a group do nothing, or none, no value changes. The units are those of units() then, if they are in the same order."""
        rng = np.random.default_rng(0)
        alive = (rng.random((3, SHAPE.inner//16)) < .5).repeat(16, 1)
        some, experts = self.experts(alive, 1)
        for e, share, up, down, (w1, w2) in experts:
            who = some.slots('layers.4.mlp', 0)[e]
            rounded = np.ones(2)
            made = moe.fewer_units(up, down, SHAPE, who, rounded)
            self.assertEqual(rounded.tolist(), [0, 0])
            np.testing.assert_array_equal(moe.fewer_units(up, down, SHAPE, np.arange(SHAPE.inner, dtype='<u2')), moe.units(up, down, SHAPE)[0])
            there = np.flatnonzero(who != 0xffff)
            for got, want in zip(tiles.slot_values(made, SHAPE.io//32), (w1, w2.T)):
                np.testing.assert_array_equal(got[there] if want is w1 else got[:, there].T, (w1 if want is w1 else w2)[who[there]])

    def test_no_room(self):
        up, down = np.zeros((16, 32, 576), np.uint8), np.zeros((32, 16, 576), np.uint8)
        with self.assertRaisesRegex(ValueError, 'has no units'):
            moe.fewer_units(up, down, SHAPE, np.full(512, 1024, '<u2'))         # there is no inner value 1024
        down[:, :, 64:] = 0x11
        down[:, :, :64] = 120
        with self.assertRaisesRegex(ValueError, 'no room in 15 units'):
            live.order(down, 15, 2)


if __name__ == '__main__':
    unittest.main()
