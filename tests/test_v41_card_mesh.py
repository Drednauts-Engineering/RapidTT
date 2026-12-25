"""The ring of the workers' kernel configurations (card_mesh.py)."""
import unittest

from rapidtt.v41 import card_mesh


class KernelRing(unittest.TestCase):
    def test_leaves_the_margin_of_the_hot_vectors(self):
        # Card 0 of rank 1 had 1,180,352 B free with the ring of TT-Metal, and l1_gammas needs 1,153,728.
        self.assertGreaterEqual(1180352 - card_mesh.KERNEL_RING - 1153728, 6000)


if __name__ == '__main__':
    unittest.main()
