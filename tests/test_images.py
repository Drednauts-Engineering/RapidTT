"""The grid and the tokens of an image, against the official code. That of DeepSeek V4.1 runs here. The others need PyTorch: what they answer
is in fixtures/images.json, and tests/check_image_release.py has asked them."""
from contextlib import contextmanager
import hashlib
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import image_input, images
from rapidtt.images import CELL, END, NEWLINE, START, Grid, plan
from rapidtt.spec import CONFIG, MODEL, model
from tests.srv_harness import release

V = MODEL.vision
ANSWERS = Path(__file__).with_name('fixtures')/'images.json'


@contextmanager
def active(name):
    """images.py and image_input.py for a model of config/models. Gives its Vision."""
    m = model.load(CONFIG/f'models/{name}.json')
    with patch.multiple(images, VISION=m.vision, FIRST=m.vocab), patch.object(image_input, 'VISION', m.vision):
        yield m.vision


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def sizes():
    """Width and height of images: all pairs of what is near the limits of a release, and many others."""
    near = (1, 2, 14, 15, 16, 20, 27, 28, 29, 32, 42, 48, 80, 100, 255, 256, 257, 544, 1344, 1539, 1540, 1541, 1791, 1792, 1793, 3000, 3080,
            3200, 4000, 4095, 4096, 4097, 20000)
    r = random.Random(2)
    return [*product(near, near), *(tuple(int(math.exp(r.uniform(0, math.log(20000)))) for _ in range(2)) for _ in range(20000))]


def grids(plan):
    """[images, 2]: the rows and the columns that plan(width, height) gives all sizes(), zeros for an image that it refuses."""
    def one(size):
        try:
            grid = plan(*size)
        except ValueError:
            return 0, 0
        return grid.rows, grid.columns
    return np.array([one(size) for size in sizes()], '<u2')


class ImagesTest(unittest.TestCase):
    def test_tokens(self):
        grid = Grid(7, 10)
        self.assertEqual((grid.size, grid.cells, grid.tokens), ((98, 140), (3, 4), 17))
        self.assertEqual(grid.kinds().tolist(), [START, *[CELL, CELL, CELL, CELL, NEWLINE]*3, END])

    def test_tokens_of_the_other_releases(self):
        """What they have around an image is text."""
        for name, before, between, after in (('qwen4-35b-a3b', [], [], []), ('mistral-5-nano', [], [12], [13]),
                                             ('muse-glimmer-1.5', [200080], [], [200081])):
            with active(name):
                grid, first = Grid(4, 6), images.FIRST
                self.assertEqual((grid.cells, grid.tokens, grid.kinds().tolist()), ((2, 3), 6, [CELL]*6))
                self.assertEqual(grid.ids(first), [*before, first, first+1, first+2, *between, first+3, first+4, first+5, *after])

    def test_limits(self):
        r = random.Random(1)
        for _ in range(20000):
            width, height = (int(math.exp(r.uniform(0, math.log(20000)))) for _ in range(2))
            grid = plan(width, height)
            self.assertTrue(grid.rows > 0 < grid.columns and grid.tokens <= V.tokens, (width, height, grid))
        self.assertLess(images.LIMIT+V.tokens, 1 << 31)

    def test_same_as_the_release(self):
        """Its module needs torch and Pillow, but not for the plan."""
        path = Path(release())/'inference/image_processor.py'
        mocks = {name: ModuleType(name) for name in ('torch', 'PIL')}
        mocks['torch'].Tensor, mocks['PIL'].Image, mocks['PIL'].ImageOps = object, None, None
        spec = importlib.util.spec_from_file_location('image_processor', path)
        official = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {**mocks, 'image_processor': official}):
            spec.loader.exec_module(official)
        args = NS(vision_patch_size=V.patch, vision_downsample_ratio=V.merge, vision_max_n_token=V.tokens,
                  vision_min_pixels=V.pixels, vision_max_wh_ratio=V.ratio)
        for width, height in sizes():
            rows, columns, best_height, best_width = official.plan_image_grid(width, height, args)
            grid = plan(width, height)
            self.assertEqual((grid.size, grid.cells), ((best_height, best_width), (rows, columns)), (width, height))
            self.assertEqual(grid.tokens, official.num_image_tokens(rows, columns))

    def test_same_as_the_other_releases(self):
        for name, known in json.loads(ANSWERS.read_text()).items():
            with self.subTest(name), active(name) as v:
                found = grids(plan)
                self.assertEqual(digest(found), known['grids'])
                self.assertLessEqual(max(Grid(*grid).tokens for grid in found.tolist()), v.tokens)


if __name__ == '__main__':
    unittest.main()
