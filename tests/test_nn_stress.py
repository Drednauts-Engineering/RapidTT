"""Does a card stop if a program of a chunk or of an image runs again and again? One did, once in some 10,000 times (docs/engine.md, 5), and no test of its results showed it.

    bin/rapidtt python -m tests.on_cards tests.test_nn_stress.Stress.test_lookup

The programs are those of the tests of speed, in the sizes of the models, on one card. Instead of a few times, each runs for SECONDS."""
import os
import time
import unittest
from unittest import mock

from tests import on_cards
from tools import measure

SECONDS = float(os.environ.get('RAPIDTT_STRESS_SECONDS', 12))


def again(cards, name, run, times=32, warm=8, **needs):
    """In the place of measure.step()"""
    begin, n = time.monotonic(), 0
    while time.monotonic() < begin+SECONDS:
        for _ in range(16):
            run()
        cards.tt.synchronize_device(cards.mesh)         # it says so if the card does not answer any more
        n += 16
    print(f'{time.strftime("%T")} {n} times {name}, {1e6*(time.monotonic()-begin)/n:.0f} us each', flush=True)


class Stress(unittest.TestCase):
    def setUp(self):
        if on_cards.JOB is None:
            self.skipTest('only a real card can stop')

    def go(self, *names):
        for name in names:
            with mock.patch.object(measure, 'step', again):
                result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
            self.assertTrue(result.testsRun and result.wasSuccessful(), name)

    def test_lookup(self):
        self.go('test_nn_lookup.Speed.test_chunk')

    def test_delta(self):
        self.go('test_nn_delta.Speed.test_chunk', 'test_nn_gated_chunk.Speed.test_times')

    def test_experts(self):
        self.go('test_nn_moe.Speed.test_chunks', 'test_nn_moe.Speed.test_chunks_of_nano', 'test_nn_moe.Speed.test_choices_of_nano')

    def test_others(self):
        self.go('test_nn_embed.Speed.test_times', 'test_nn_entry.Speed.test_times', 'test_nn_ngrams.Speed.test_times', 'test_nn_chunk.Speed.test_ways')

    def test_images(self):
        self.go('test_nn_patches.Ledger')


if __name__ == '__main__':
    unittest.main()
