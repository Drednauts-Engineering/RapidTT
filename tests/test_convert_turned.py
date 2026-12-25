"""tools/convert/turned.py: the copy of the head for turned inputs, in a set that is there and in a new one."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import Weights, Writer
from tools.convert import turned
from tools.convert.release import Converter, Set

INPUTS, WORDS = 128, 320


class Turned(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(turned, 'UPPER', 32))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng = np.random.default_rng(3)
        axes = np.linalg.qr(rng.standard_normal((INPUTS, INPUTS)))[0].astype('f')
        self.rows = (rng.standard_normal((4096, INPUTS), 'f')*np.where(np.arange(INPUTS) < 20, 1, .03)) @ axes.T         # they have 20 directions, and little else
        self.head = rng.standard_normal((INPUTS, WORDS), 'f')
        self.moment = turned.second(self.rows).astype('f')

    def look(self, weights):
        turn, first, rest = (weights.values(name) for name in turned.NAMES)
        self.assertEqual([weights.format(name) for name in turned.NAMES], ['bfp8', 'bfp4', 'bfp2'])
        self.assertEqual([x.shape for x in (turn, first, rest)], [(INPUTS, INPUTS), (32, WORDS), (INPUTS-32, WORDS)])
        self.assertLess(np.abs(turn.T @ turn-np.eye(INPUTS)).max(), .02)
        x = self.rows @ turn
        self.assertGreater(np.square(x[:, :20]).sum(), .99*np.square(x).sum())                                           # what matters comes first
        want, got = self.rows @ self.head, x[:, :32] @ first + x[:, 32:] @ rest
        self.assertLess(np.square(got-want).mean(), .03*np.square(want).mean())          # four bits alone are off by .14 of the numbers
        place = (got > np.take_along_axis(got, want.argmax(1)[:, None], 1)).sum(1)                                       # the word that the head likes best
        self.assertLess(place.max(), 16)

    def test_add(self):
        """Nothing else in the set changes, and only once."""
        writer = Writer(self.folder/'set', dict(model='toy'), definition=3)
        writer.add('head', self.head, 'bfp8', 'ends'), writer.add('norm', np.ones(INPUTS, 'f'), 'bf16', 'ends')
        writer.close()
        files, index = {p.name: p.read_bytes() for p in (self.folder/'set').iterdir()}, Weights(self.folder/'set').tensors
        turned.add(self.folder/'set', self.moment)
        weights = Weights(self.folder/'set', definition=3)
        self.look(weights)
        self.assertEqual({p.name for p in (self.folder/'set').iterdir()}, {*files, 'head-turned.bin'})
        self.assertEqual((self.folder/'set/ends.bin').read_bytes(), files['ends.bin'])
        self.assertEqual({k: v for k, v in weights.tensors.items() if k not in turned.NAMES}, index)
        with self.assertRaisesRegex(ValueError, 'already'):
            turned.add(self.folder/'set', self.moment)

    def converter(self, name, moments, **options):
        return Converter(None, Set(self.folder/name, dict(level=name), **options), SimpleNamespace(of=turned.FORMATS.get), moments)

    def test_write(self):
        """With a calibration, without one, and beside a set that has them."""
        c = self.converter('one', SimpleNamespace(moment=lambda name: self.moment if name == 'head' else None))
        turned.write(c, self.head)
        c.out.close()
        self.look(Weights(self.folder/'one'))
        c = self.converter('nearest', ())
        turned.write(c, self.head)
        c.out.close()
        self.assertFalse({*Weights(self.folder/'nearest').tensors} & {*turned.NAMES})
        c = self.converter('two', (), beside=self.folder/'one')
        turned.write(c, self.head)
        c.out.close()
        self.assertEqual({*Weights(self.folder/'two').tensors}, {*turned.NAMES})
        self.assertIn('../one/head-turned.bin', (self.folder/'two/links').read_text())


if __name__ == '__main__':
    unittest.main()
