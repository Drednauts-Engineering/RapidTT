"""The lanes of the chunks between two cards, the size of their FIFOs, and the deadline of a transfer (chunk_exchange.py). CPU only."""
from types import SimpleNamespace as NS
import unittest

import numpy as np


class Lanes(unittest.TestCase):
    def test_col10_lanes_and_fifo_defaults(self):
        from rapidtt.v41 import chunk_send, chunk_fifos, chunk_run
        # All chain lanes strictly in column 10 (disjoint from chunk_matrix x <= 9) and pairwise disjoint.
        all_lanes = list(chunk_send.WIDE) + list(chunk_send.LOCAL)
        flat = [xy for lane in all_lanes for xy in lane]
        self.assertEqual(len(flat), 8)
        self.assertEqual(len(set(flat)), 8, 'wire lanes must be pairwise disjoint')
        self.assertTrue(all(x == 10 for x, _ in flat), f'all chain lanes must be in column 10: {flat}')
        self.assertEqual(chunk_send.LOCAL[1], ((10, 8), (10, 9)),)
        # 128 KiB: the circular buffers of every program fit into the 1,015,808 B that are left.
        self.assertEqual(chunk_fifos.SIZE, 131072)
        self.assertEqual(chunk_run.cb_guard(), 1_015_808)

    def test_deadline(self):
        """It fits into an argument, and comes before the host gives up the card (card_mesh.py: 30 s), also with a clock of 1,000 MHz."""
        from rapidtt.v41 import chunk_exchange
        self.assertLess(chunk_exchange.DEADLINE, 1 << 32)
        self.assertLess(chunk_exchange.DEADLINE*1024/1e9, 28)

    def test_overdue(self):
        """The host says which card has not got a transfer in time, and on which lane. A card without transfers is never late."""
        from rapidtt.v41.chunk_exchange import overdue
        page = np.zeros((2, 16), 'I')
        cards = [NS(rank=1, card=c, weights=w) for c, w in enumerate(({}, {'links.board': NS(cpu=lambda: NS(to_numpy=lambda: page))}))]
        overdue(cards)
        page[1, :3] = 0x55445058, 5, 7
        with self.assertRaisesRegex(RuntimeError, r'card D: a transfer .* did not end in time: \[\[0, 0, .*\], \[1430540376, 5, 7, '):
            overdue(cards)


if __name__ == '__main__':
    unittest.main()
