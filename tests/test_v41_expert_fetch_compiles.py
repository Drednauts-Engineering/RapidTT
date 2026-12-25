"""The kernels on the borrowed cores that a server of DeepSeek V4.1 starts (v41_expert_fetch.cpp, v41_chunk_weight_feed.cpp) compile, with the arguments that it gives them. The tests that run them
need the RAM of a host, so on a card that computes nothing they end before there is a kernel:

    tools/sim 0 -m unittest tests.test_v41_expert_fetch_compiles          # seconds. What it says about the card means nothing, but every line of the compiler does"""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import aside
from rapidtt.v41 import expert_fetch, chunk_weight_feed


class Memory:
    """What DMASegments would have in the RAM of the host."""
    def __init__(self, tt, card, lengths, *_):
        self.table = np.zeros((len(lengths), 16), '<u4')

    def add(self, *_):
        pass

    def close(self):
        pass


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'needs TT-NN: tools/sim 0')
class Compiles(unittest.TestCase):
    def setUp(self):
        import ttnn as tt
        self.tt, self.card = tt, tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        self.addCleanup(tt.close_mesh_device, self.card)
        self.addCleanup(self.stop)
        self.started = []
        start = aside.Aside.start

        def started(one, kernels):
            """Only the end of the kernels, which a card that computes nothing never says, may be missing."""
            start(one, kernels)
            self.started.append(kernels)
        self.enterContext(patch.object(aside.Aside, 'start', started))

    def stop(self):
        with patch.object(aside, 'PATIENCE', 0):
            try:
                aside.close_all()
            except RuntimeError:
                pass
            aside.OPEN.clear()

    def test_fetch(self):
        expert_fetch.Fetch(self.tt, self.card, SimpleNamespace(buffer_address=lambda: 1 << 20), 3)
        self.assertEqual(len(self.started), 1)

    def test_stage(self):
        with patch.object(chunk_weight_feed, 'DMASegments', Memory):
            chunk_weight_feed.Stage(self.tt, self.card, [np.zeros((160, 1024), '<u4'), np.zeros((4, 5120), '<u4')])
        self.assertEqual(len(self.started), 1)


if __name__ == '__main__':
    unittest.main()
