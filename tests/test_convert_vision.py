"""tools/convert/vision.py: an encoder with a set of converted weights computes what the release does."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from rapidtt import vision
from rapidtt.engine import complete
from rapidtt.images import Grid
from rapidtt.nn import patches
from rapidtt.nn.weights import Weights, Writer
from rapidtt.ops import backend
from tests import small_patches, small_ttnn
from tests.test_vision import described, distance, picture
from tests.vision_reference import Reference, Release, rms, widen
from tools.convert import vision as converter
from tools.convert.vision import convert


class Sets(unittest.TestCase):
    def setUp(self):
        try:
            backend()
        except OSError:
            self.skipTest('librapidtt.so')

    def check(self, kind, grid, change=lambda release, v, pixels: None):
        for stored, limit in ('fp32', 5e-3), ('bfp8', 3e-2):        # with FP32 only embed, the angles and the result are rounded
            with (tempfile.TemporaryDirectory() as folder, described(kind, 1, {256: 9}) as v,
                  small_patches.instead(), patch.object(patches, 'FORMAT', stored)):
                release, folder, pixels = Release.random(v, v.projection[-1][0]), Path(folder), picture(grid)
                change(release, v, pixels)
                convert(folder/vision.Converted.name, v, release, {})
                made = Weights(folder/vision.Converted.name)
                self.assertEqual({name: made.format(name) for name in made.tensors}, {'vision.start': patches.FINE, **{
                    f'vision.{name}': stored for name in ('0.front', '0.back', '1.front', '1.back', 'end')}})
                Writer(folder/'standard', {}).close()                       # the set of the model stands beside it
                rows = complete(vision.Converted(small_ttnn.Cards(1), Weights(folder/'standard')).rows(grid, pixels))
                self.assertLess(distance(widen(rows), Reference(release, v, rounded=False)(pixels)).max(), limit)

    def test_qwen4(self):
        self.check('qwen', Grid(4, 14))

    def test_mistral5(self):
        self.check('mistral', Grid(4, 14))

    def test_muse_glimmer(self):
        self.check('muse', Grid(12, 20))

    def test_giants(self):
        """The last layer of the releases writes a giant into one number of every patch, and the shift of the norm behind it takes nearly all of it away
        again. What rounding does to the weights of that number must not stay."""
        def giant(down, last):
            def change(release, v, pixels):
                release[down+'.bias'][5] += 3000
                *_, x = Reference(release, v, rounded=False).states(pixels)
                release[last+'.bias'][5] = -release[last+'.weight'][5]*rms(x-x.mean(-1, keepdims=True), v.eps)[:, 5].mean()
            return change
        self.check('qwen', Grid(4, 14), giant('model.visual.blocks.1.mlp.linear_fc2', 'model.visual.merger.norm'))
        self.check('muse', Grid(12, 20), giant('model.vision_tower.layers.1.mlp.fc2', 'model.vision_tower.ln_post'))

    def test_images(self):
        """Five bits of a weight are enough, if it is rounded for what it multiplies: the errors make up for each other, in another image, too."""
        def shapes(seed, side=280):
            """Smooth ones, as the numbers beside each other in a photo."""
            rng, (y, x) = np.random.default_rng(seed), np.mgrid[:side, :side]/side
            waves = [np.sin(2*np.pi*(a*x+b*y)+c) for a, b, c in rng.uniform(-6, 6, (9, 3))]
            return (127+36*np.stack([sum(waves[i::3]) for i in range(3)], -1)).astype(np.uint8)
        nearest = patch.object(converter.Seen, 'tiles', lambda self, scale, w, bias, copies=None: (converter.five(w, 'bfp8'), bias))
        for kind, lofi in ('qwen', patches.LOFI), ('mistral', converter.LOFI), ('muse', converter.LOFI):
            with (tempfile.TemporaryDirectory() as folder, described(kind, 1, {2048: 9}) as v, small_patches.instead(),
                  patch.object(patches, 'FORMAT', 'bfp8')):
                release, folder, off = Release.random(v, v.projection[-1][0]), Path(folder), {}
                files = [folder/f'{seed}.png' for seed in range(6)]
                for seed, file in enumerate(files):
                    Image.fromarray(shapes(seed)).save(file)
                pixels = converter.pixels(v, files[0])
                want = Reference(release, v, rounded=False)(pixels)
                for name, way in ('fitted', nullcontext()), ('nearest', nearest):
                    with way:
                        convert(folder/name/vision.Converted.name, v, release, {}, files[1:], lofi)
                    Writer(folder/name/'standard', {}).close()
                    e = vision.Converted(small_ttnn.Cards(1), Weights(folder/name/'standard'))
                    self.assertEqual(e.layer.shape.lofi, tuple(lofi))
                    rows = complete(e.rows(Grid(pixels.shape[0]//v.patch, pixels.shape[1]//v.patch), pixels))
                    off[name] = np.median(distance(widen(rows), want))
                self.assertLess(off['fitted'], .7*off['nearest'], kind)


if __name__ == '__main__':
    unittest.main()
