"""What stays free on the cards before the experts are placed, and what the engine asks the pair for."""
from unittest import TestCase

from rapidtt.v41.kv_plan import replica_bytes, scan_bytes
from tests.fake_engine import budget


class WidthTests(TestCase):
    def test_the_engine_reserves_before_the_experts_are_placed(self):
        # 520 MiB for the planes of rank 1, 768 for a step and 128 for decoded rows. Card 0 also holds the KV planes of
        # rank 0 and its quarter of the index tiles, card 1 those of both ranks and its quarter.
        self.assertEqual(budget('--rank', '1'), ((1416 << 20) + replica_bytes(0) + scan_bytes(1, 0),
                                                 (224 << 20) + replica_bytes(0) + replica_bytes(1) + scan_bytes(1, 1)))


if __name__ == '__main__':
    import unittest
    unittest.main()
