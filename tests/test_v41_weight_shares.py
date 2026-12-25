"""weight_shares.distribute with the chunked prefill: its images first, and the first large frames behind barriers."""
from hashlib import sha256
import io
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import weight_shares
from rapidtt.v41.fabric import MAX_PAGES


class Fence(unittest.TestCase):
    def setUp(self):
        self.log = log = []
        fence = dict(synchronize_device=lambda card: log.append('drain'), distributed_context_barrier=lambda: log.append('meet'))
        moves = NS(send_async=lambda buf, socket: log.append(('send', buf, socket)),
                   recv_async=lambda buf, socket: log.append(('recv', buf, socket)))

        class Link:
            rank, device, sockets, pages, transfers = 0, 'card', ('s0', 's1'), 0, 0
            tt = NS(experimental=moves, **fence)

            def transfer(self, sender, pages, buf):
                log.append((sender, pages, buf))
        self.link = Link()

    def test_received_pages_start_on_a_word_boundary(self):
        # A fabric frame need not start at a multiple of four. TT-NN borrows both uint32 pages and FP32 embeddings.
        pages = np.arange(2*1152, dtype='<u4')
        for offset in (0, 2):
            with self.subTest(offset=offset):
                data = np.empty(offset+pages.nbytes, np.uint8)[offset:]
                data[:] = pages.view('B')
                frames = iter((sha256(pages).digest(), memoryview(data)))
                self.link.recv = lambda *args: next(frames)
                got = weight_shares._exchange(self.link, 1, 'head', pages.size, None)
                np.testing.assert_array_equal(got, pages)
                self.assertTrue(got.reshape(-1, 1152).flags.aligned)
                self.assertTrue(got.view('f').reshape(-1, 256).flags.aligned)
                self.assertEqual(np.shares_memory(got, data), offset == 0)

    def test_first_full_frame_of_each_direction_is_fenced(self):
        def images(dev, link):
            link.transfer(0, 1, 'hello')
            link.transfer(0, MAX_PAGES, 'a')
            link.transfer(1, MAX_PAGES, 'b')
            return 'images'

        def scatter(dev, link):
            link.transfer(0, MAX_PAGES, 'c')
            link.transfer(1, MAX_PAGES, 'd')
        with (patch('rapidtt.v41.chunk_weights.bootstrap', images), patch('rapidtt.v41.chunk_weights.into_ram', lambda dev, found: self.log.append(found)),
              patch.object(weight_shares, '_scatter', scatter), patch('sys.stderr', io.StringIO())):
            weight_shares.distribute(NS(chunked=True), self.link)
        fence = ['drain', 'meet']
        self.assertEqual(self.log, [(0, 1, 'hello'), *fence, ('send', 'a', 's0'), *fence, *fence, ('recv', 'b', 's1'), *fence,
                                    (0, MAX_PAGES, 'c'), (1, MAX_PAGES, 'd'), 'images'])
        self.assertEqual((self.link.pages, self.link.transfers), (2*MAX_PAGES, 2))
        self.assertNotIn('transfer', vars(self.link))            # the prefill uses the link's own
        self.log.clear()
        with (patch('rapidtt.v41.chunk_weights.bootstrap', side_effect=AssertionError), patch.object(weight_shares, '_scatter', scatter)):
            weight_shares.distribute(NS(chunked=False), self.link)
        self.assertEqual(self.log, [(0, MAX_PAGES, 'c'), (1, MAX_PAGES, 'd')])

    def test_the_fence_is_removed_after_a_failure(self):
        with (patch('rapidtt.v41.chunk_weights.bootstrap', side_effect=OSError('disk')), self.assertRaisesRegex(OSError, 'disk')):
            weight_shares.distribute(NS(chunked=True), self.link)
        self.assertNotIn('transfer', vars(self.link))


if __name__ == '__main__':
    unittest.main()
