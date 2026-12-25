"""The convolutions of DFlash-2 (nn/conv.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_conv. On a card it also prints times."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn.launch import Marks
from rapidtt.nn.rows import Rows, Run
from rapidtt.nn.weights import Weights, Writer
from tests.on_cards import cards
from tests.test_nn_residual import bf16, get, put, repeated


def convolve(x, base, change, first):
    """x: [rows, hidden]. base: [2, hidden], change: [rows, 2, groups]. first: which rows have none before them."""
    kernels = base+np.repeat(change, x.shape[1]//change.shape[2], 2)
    before = np.where(np.array(first)[:, None], 0, np.roll(x, 1, 0))
    return kernels[:, 0]*x+kernels[:, 1]*before


class Step(unittest.TestCase):
    def setUp(self):
        from rapidtt.nn.conv import Conv
        self.cards = c = cards(trace_bytes=16 << 20)
        self.addCleanup(c.close)
        self.rng = rng = np.random.default_rng(0)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        w, self.base = Writer(folder, {}), {}
        for hidden in 6656, 256:
            self.base[hidden] = bf16(rng.standard_normal((4, hidden), 'f'))
            w.add(f'c{hidden}.base', self.base[hidden], 'bf16')
            w.add(f'c{hidden}.kernel', rng.standard_normal((hidden, hidden//4), 'f')/hidden**.5, 'bf16')
        w.close()
        self.conv = {hidden: Conv(c, Weights(folder), f'c{hidden}') for hidden in self.base}

    def test_both_sides(self):
        rng, c = self.rng, self.cards
        for hidden, base in self.base.items():
            for most, runs in (8, (8,)), (8, (3, 1, 2)), (32, (16,)), (32, (4,)*8), (32, (1, 20)):
                rows, n = Rows(c, most), sum(runs)
                rows.send([Run(i, 100*i, [7]*k) for i, k in enumerate(runs)])
                first = np.isin(np.arange(n), np.cumsum((0, *runs)))
                conv, x = self.conv[hidden], bf16(rng.standard_normal((rows.tile, hidden), 'f'))
                change = conv.change(put(c, bf16(rng.standard_normal(x.shape, 'f'))))
                changes = get(change)[:n, :hidden//4].reshape(n, 2, 2, -1)      # as the cards have multiplied it
                for side in 0, 1:
                    with self.subTest(hidden=hidden, runs=runs, side=side):
                        got = get(conv.step(put(c, x), change, side, rows))[:n]
                        want = convolve(x[:n], base[2*side:][:2], changes[:, side], first)
                        self.assertGreater((got == bf16(want)).mean(), .99)     # the cards round a half up, bf16() to the even number
                        np.testing.assert_allclose(got, want, rtol=2**-8, atol=1e-4)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time(self):
        for most in 8, 32:
            rows, x, conv = Rows(self.cards, most), put(self.cards, np.ones((most, 6656), 'f')), self.conv[6656]
            rows.send([Run(0, 5, [7]*most)])
            change = conv.change(x)
            print(f'{most} rows: {repeated(self.cards, lambda: conv.step(x, change, 0, rows)):.1f} us', flush=True)
            with Marks(self.cards) as marks:
                for _ in range(3):
                    conv.step(x, change, 0, rows)
                print(marks.table({(0, 1): 'all asked for', (0, 2): 'it is there', (0, 3): 'first rows cleared',
                                   (3, 1): 'compute begins', (4, 2): 'packed'}), flush=True)


if __name__ == '__main__':
    unittest.main()
