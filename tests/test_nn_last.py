"""The last row of a chunk as a line (nn/last.py): tools/sim 1 -m unittest tests.test_nn_last"""
import unittest

import numpy as np

from tests.nn_plain import read
from tests.on_cards import cards, soil


class Last(unittest.TestCase):
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)
        soil(self.cards)

    def test_last(self):
        from rapidtt.nn.last import last
        from rapidtt.nn.rows import Rows, Run
        c, tt, rng = self.cards, self.cards.tt, np.random.default_rng(1)
        most, chunk = 128, Rows(c, 128)
        for width in 256, 3616:                                         # a tile for each of 8 cores; two for each of 57, but the last one has one
            a = rng.standard_normal((1, 1, most, width), 'f')*np.exp(rng.standard_normal((1, 1, most, 1), 'f')*4)
            a[..., 3], a[..., 40:60] = 0, -1e-30
            for format in tt.float32, tt.bfloat16, tt.bfloat8_b:
                whole = c.put(a, format)
                want = c.read(whole)[0][0, 0]
                ways = [whole]+([c.put(want[None, None], format, split=2)] if c.n > 1 else [])          # every card with its own rows
                for y in ways:
                    for count in 1, 16, 17, 32, 50, 64, 97, 128:
                        chunk.send([Run(1, 64, [7]*count)])
                        for tile in 8, 32:
                            for got in read(c, last(c, y, chunk, tile)):
                                row = want[count-1].view('<u4')
                                nearest = ((row+0x7fff+(row >> 16 & 1)) >> 16 << 16).astype('<u4').view('<f4')
                                with self.subTest(format=str(format), divided=y is not whole, width=width, count=count, tile=tile):
                                    np.testing.assert_array_equal(got[0, 0], nearest)
                                    self.assertFalse(got[0, 1:].any())

    def test_end(self):
        """The 32 rows with the last one, of several tensors, and the last one of these."""
        from rapidtt.nn.last import end, last
        from rapidtt.nn.rows import Rows, Run
        c, tt, rng = self.cards, self.cards.tt, np.random.default_rng(2)
        most, chunk, mine = 256, Rows(c, 256), 256//c.n
        shapes = (4, 512, tt.bfloat16), (1, 3616, tt.bfloat8_b), (1, 32, tt.float32)
        whole = [rng.standard_normal((1, n, most, width), 'f') for n, width, _ in shapes]
        some = [c.put(a, format, split=2) if c.n > 1 else c.put(a, format) for a, (_, _, format) in zip(whole, shapes)]
        small = [c.put(np.full((1, n, 32, width), 9, 'f'), format) for n, width, format in shapes]
        for count in 1, 32, 33, 100, 128, 129, 250, 256:
            chunk.send([Run(1, 64, [7]*count)])
            c.tt.copy(c.put(np.full((1, 4, 32, 512), 9, 'f'), tt.bfloat16), small[0])
            end(c, chunk, list(zip(some, small)))
            first = (count-1)//32*32
            for i, (y, (_, _, format)) in enumerate(zip(small, shapes)):
                want = c.read(c.put(whole[i][:, :, first:first+32], format))[0]
                for card, got in enumerate(c.read(y), c.first):
                    if card == (count-1)//mine:
                        np.testing.assert_array_equal(got, want)
                    elif i == 0:
                        self.assertTrue((got == 9).all())
            for got in read(c, last(c, small[2], chunk, 8, mine)):
                np.testing.assert_allclose(got[0, 0], whole[2][0, 0, count-1], rtol=2**-8)


if __name__ == '__main__':
    unittest.main()
