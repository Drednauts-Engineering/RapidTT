"""tools/convert/moments.py on a card. With a small random model the moments are those of what the matrices multiply in NumPy
(nn_glimmer.py).

Release makes them for the release, and then the set in 4 bits, on a host that has the set `high` (docs/build.md):

    bin/rapidtt python -m tests.on_cards tests.test_convert_moments.Release.test_moments
    bin/rapidtt python -m tests.on_cards tests.test_convert_moments.Release.test_set --cards 2
"""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import Weights
from rapidtt.spec import MACHINE
from tests import nn_glimmer as ours, on_cards
from tools.convert import fit, glimmer_layers, moments


class Tap(np.ndarray):
    """A matrix that keeps what it was multiplied with."""
    def __rmatmul__(self, x):
        x = bits(x, 8) if self.rounded else x
        self.seen.append(x)
        y = x @ np.asarray(self)
        return bits(y, 11) if self.rounded else y


def bits(x, n):
    mantissa, exponent = np.frexp(x)
    return np.ldexp(np.rint(mantissa*2**n)/2**n, exponent)


def seen_by(model, w, texts, rounded=False):
    """{matrix: its inputs} for all rows of all texts. rounded: every matrix gets them in BF16, and a sum keeps 11 bits, as on a card."""
    taps = {name: a.astype('d') for name, a in w.items()}
    taps |= {name: a.view(Tap) for name, a in taps.items() if name == 'head' or '.' in name and 'norm' not in name}
    for a in taps.values():
        if isinstance(a, Tap):
            a.seen, a.rounded = [], rounded
    for text in texts:
        ours.forward(model, taps, text)
    return {name: np.concatenate(a.seen) for name, a in taps.items() if isinstance(a, Tap)}


class Small(unittest.TestCase):
    def test_moments(self):
        c = on_cards.cards()
        self.addCleanup(c.close)
        model, rng, folder = ours.small(), np.random.default_rng(1), Path(self.enterContext(tempfile.TemporaryDirectory()))
        w, sizes = ours.write(folder/'set', ours.weights(model)), (50, 30, 64, 20, 9, 5, 40)
        texts = [rng.integers(0, model.vocab, n) for n in sizes]
        counts = rng.integers(0, 3, sum(sizes)).astype('f')
        calls, about = 1, dict(tokens=7)
        with patch.multiple(moments, ROWS=64, TOGETHER=2), patch.object(glimmer_layers, 'ROWS', 64):
            self.assertEqual(moments.packed(sizes), [[2], [0, 4, 5], [6, 3], [1]])

            def layers():
                return glimmer_layers.Glimmer(c, Weights(folder/'set'), model, np.concatenate(texts), np.cumsum(sizes), counts)
            while not moments.collect(layers(), folder/'moments', about, 0):            # a call for every layer, as if each were a run of its own
                calls += 1
            self.assertEqual(calls, model.depth+1)
            self.assertTrue(moments.collect(layers(), folder/'moments', about, 0))
            with self.assertRaises(ValueError):
                moments.collect(layers(), folder/'moments', dict(tokens=8), 0)
            last = moments.behind(layers(), folder/'moments')
        inputs, off = seen_by(model, w, texts), {}
        far = lambda got, want: np.linalg.norm(got-want)/np.linalg.norm(want)
        noise, off['what the head multiplies'] = far(seen_by(model, w, texts, True)['head'], inputs['head']), far(last, inputs['head'])
        files = fit.Moments(folder/'moments').files
        self.assertEqual(files.keys(), inputs.keys())
        for name, x in inputs.items():
            scaled = x*np.sqrt(counts/np.square(x).mean(-1))[:, None]
            off[name] = far(np.load(folder/'moments'/files[name]), scaled.T @ scaled)
        for name, x in off.items():
            print(f'{name}: off by {x:.4f}')
        # The card also rounds in the attention and in the norms. The smallest mistake, a window that hides one position too many from the
        # last row of a text, takes the last value .09 away, and texts that see each other .49.
        print(f'the rounding before and behind the matrices alone takes the last value {noise:.4f} away')
        self.assertLess(max(off.values()), 3*noise)


@unittest.skipIf(on_cards.JOB is None, 'a host with cards')
class Release(unittest.TestCase):
    """Four minutes of work on the release. Every one goes on where the last one stopped, and says whether it was the last."""
    HOME = MACHINE.weights/'muse-glimmer-1.5'

    def test_moments(self):
        """From the set `high` and texts.npz, which has the ids, ends, counts and names of the texts to fit to. When it is done, what the
        head multiplies for three short texts of the answers must be what the official code has there."""
        c = on_cards.cards()
        self.addCleanup(c.close)
        texts, answers = (dict(np.load(self.HOME/name)) for name in ('texts.npz', 'answers/texts.npz'))
        n, mine = len(texts['ids']), int(answers['ends'][2])        # these go along and do not count
        about = dict(texts={str(k): int(sum(texts['names'] == k)) for k in np.unique(texts['names'])}, tokens=int(texts['counts'].sum()),
                     sha256=sha256(texts['ids'].tobytes()).hexdigest(), weights='high', rows='all of the same size')
        both = (texts['ids'], answers['ids'][:mine]), (texts['ends'], n+answers['ends'][:3]), (texts['counts'], np.zeros(mine))
        layers = glimmer_layers.Glimmer(c, Weights(self.HOME/'high'), ours.OFFICIAL, *map(np.concatenate, both))
        if not moments.collect(layers, self.HOME/'moments', about, 4):
            return print('not done yet: run it again', flush=True)
        kept = answers['kept'] < mine
        got, want = moments.behind(layers, self.HOME/'moments')[n+answers['kept'][kept]], answers['rows'][kept]
        off = np.linalg.norm(got-want, axis=1)/np.linalg.norm(want, axis=1)
        print(f'done. What the head multiplies is off by {np.median(off):.4f}, at most {off.max():.4f}', flush=True)
        self.assertLess(np.median(off), .1)

    def test_set(self):
        """The set `standard.new` in 4 bits, from `high` and the moments. That takes the whole processor of the host and no card, but nobody
        else could measure anything meanwhile: it should have all cards of the host."""
        command = ['nice', './python', '-B', '-u', '-m', 'tools.convert.again', *(str(self.HOME/name) for name in ('high', 'standard.new')),
                   '--moments', str(self.HOME/'moments'), '--minutes', '4']
        self.assertIn(subprocess.run(command, env=dict(os.environ, OMP_NUM_THREADS='6')).returncode, (0, 75))


if __name__ == '__main__':
    unittest.main()
