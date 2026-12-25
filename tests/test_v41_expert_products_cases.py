"""The kernels of the experts in the cases of tests/test_v41_expert_products.py that need more: the real movers and the compute kernel on three threads
(tests/tfmt_ep_host.cpp). Compact, native and PCIe jobs in one queue, X that arrives before and after the second mover polls for it, a grid
whose second root also sends a slice (8 x 10), and the early Down of card 1 with its two waves of signals."""
import unittest
from pathlib import Path

import numpy as np

from rapidtt.v41 import expert_products
from tests import test_v41_expert_products as fast


def ti(kind, row=0):
    """One compact job. kind: 0 on the card, 1 over PCIe, 2 over PCIe into a compact home, 3 and 4 broken."""
    return 1, 1, kind, 1, [row], [0x3f800000]


ONE = [0x3f800000]
MIXED = [(4, 4, 0, 2, [0, 1], [0x3f800000, 0x3f000000]), (2, 2, 0, 2, [1, 2], [0x3f800000, 0x3f000000]), ti(0, 2),
         (4, 4, 0, 2, [3, 4], [0x7fc00000, 0x3f800000]), ti(0, 4), (2, 2, 0, 1, [5], ONE), ti(2, 0), ti(1, 3), ti(4, 5)]
HOT = [(4, 4, 0, 3, [0, 1, 2], ONE*3), (2, 2, 0, 3, [1, 2, 3], ONE*3), (1, 1, 0, 2, [2, 3], ONE*2), (4, 4, 0, 2, [3, 4], ONE*2),
       (1, 1, 0, 2, [4, 5], ONE*2), (2, 2, 0, 2, [0, 5], ONE*2), (1, 1, 0, 2, [1, 4], ONE*2), (1, 1, 0, 2, [0, 3], ONE*2)]
NATIVE = [(4, 4, 0, 3, [0, 1, 2], ONE*3), (2, 2, 0, 3, [1, 2, 3], ONE*3), (2, 4, 0, 2, [2, 3], ONE*2), (4, 2, 0, 2, [3, 4], ONE*2),
          (2, 2, 0, 2, [4, 5], ONE*2), (2, 2, 0, 2, [0, 5], ONE*2)]


class HostCases(fast.HostModel):
    warm, fills = 2, True

    def test_queues_of_every_kind(self):
        for self.options in ((), ('-DTEST_X_EARLY=1',)):
            self.run_model(6, [], cold=True)
            self.run_model(6, [ti(1, 0), ti(2, 1)], cold=True)
            self.run_model(6, MIXED, cold=True)
            for jobs in ([], [ti(0)], HOT[:1], HOT, NATIVE):        # one job: 38 workers of Gate have no stripe
                self.run_model(6, jobs, cold=False)
            self.run_model(8, HOT + [ti(0, 6), ti(0, 7)], cold=False)
        self.options = ()
        self.run_model(1, [(4, 4, 0, 1, [0], ONE), ti(0, 0)], cold=False)

    def test_the_second_root_sends_a_slice(self):
        self.workers, self.middle = 80, 0
        self.run_model(6, [HOT[0], HOT[1], HOT[4]], cold=False)
        self.run_model(6, HOT[:1], cold=False)

    def test_early_down(self):
        for jobs in ([], HOT[:1], HOT[:2], HOT, NATIVE):
            self.run_model(6, jobs, cold=False, early=True)


if __name__ == '__main__':
    unittest.main()
