"""The encoders of images in NumPy: with the official weights they answer as the official code does, and with those for the cards the same."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from rapidtt.images import bf16
from rapidtt.spec import CONFIG, model
from rapidtt.vision_weights import tensors
from tests.vision_reference import Converted, Reference, Release, widen

ANSWERS = Path(__file__).with_name('fixtures')/'vision_answers.npz'
# A small encoder of every release: the file of its description, what is smaller, and grids of patches. A head is as large as in the release.
SMALL = dict(
    deepseek=('deepseek-v4.1-flash-1214', dict(layers=3, dim=128, heads=2, inner=96, projection=((64, 'gelu'), (64, None))), []),
    qwen=('qwen4-35b-a3b', dict(layers=3, dim=144, heads=2, inner=96, table=6, projection=((576, 'gelu'), (64, None))),
          [(4, 14), (10, 8)]),
    mistral=('mistral-5-nano', dict(layers=3, dim=256, heads=2, inner=96, projection=((256, None), (64, 'gelu_tanh'), (64, None))),
             [(4, 14), (10, 8)]),
    muse=('muse-glimmer-1.5', dict(layers=3, dim=192, heads=2, inner=96, table=8, window=8, whole=(1,),
                                   projection=((80, 'gelu'), (80, 'gelu'), (64, None))), [(4, 6), (12, 20)]))


def description(name):
    return model.load(CONFIG/f'models/{name}.json').vision


def small(kind):
    """(Vision, hidden, weights, grids)"""
    name, changes, grids = SMALL[kind]
    v = replace(description(name), **changes)
    hidden = v.projection[-1][0]
    return v, hidden, Release.random(v, hidden), grids


def picture(v, rows, columns, seed=0):
    """Noise of images.pixel_type()."""
    rng, shape = np.random.default_rng(seed), (rows*v.patch, columns*v.patch, 3)
    return bf16(rng.normal(0, 1, shape)) if v.scaling == 'mistral' else rng.integers(0, 256, shape, np.uint8)


def off(got, want):
    """The distance relative to the length."""
    return float(np.linalg.norm(got-want)/np.linalg.norm(want))


class Answers(unittest.TestCase):
    """tests/check_vision_release.py asks the official code and writes them down. For DeepSeek V4.1 test_vision.py runs that code itself."""
    def check(self, kind):
        v, hidden, release, grids = small(kind)
        with np.load(ANSWERS) as answers:
            for rows, columns in grids:
                pixels, name = picture(v, rows, columns), f'{kind} {rows}x{columns}'
                self.assertLess(off(Reference(release, v, rounded=False)(pixels), answers[name]), 1e-5)
                self.assertLess(off(Reference(release, v)(pixels), widen(answers[name+' bf16'])), 1e-2)

    def test_qwen4(self):
        self.check('qwen')

    def test_mistral5(self):
        self.check('mistral')

    def test_muse_glimmer(self):
        self.check('muse')


class Cards(unittest.TestCase):
    """With the weights and in the order of the cards."""
    def check(self, kind, *grids):
        v, hidden, release, _ = small(kind)
        official, card = Reference(release, v, rounded=False), Converted(tensors(v, release), v)
        for rows, columns in grids:
            pixels = picture(v, rows, columns)
            self.assertLess(off(card(pixels), official(pixels)), 1e-5)
            order = card.order(rows, columns)
            for got, want in zip(card.states(pixels, order), official.states(pixels), strict=True):
                self.assertLess(off(got, want[order]), 1e-5)

    def test_deepseek_v41(self):
        """The last cells of the second image lack patches."""
        self.check('deepseek', (3, 6), (5, 7))

    def test_qwen4(self):
        """Heads of 72 in 96. The first image has less than a tile of patches."""
        self.check('qwen', (2, 4), (10, 14))

    def test_mistral5(self):
        self.check('mistral', (2, 4), (10, 14))

    def test_muse_glimmer(self):
        """One window, and six of three sizes."""
        self.check('muse', (4, 6), (12, 20))


if __name__ == '__main__':
    unittest.main()
