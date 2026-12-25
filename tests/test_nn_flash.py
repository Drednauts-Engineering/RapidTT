"""What the host computes for the steps of nn/flash.py, against NumPy. No cards."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.nn.flash import Flash


class Host(unittest.TestCase):
    def test_walk(self):
        """The first of the largest sums wins, block by block, and rows behind the blocks do not count."""
        rng, vocab, rank = np.random.default_rng(0), 5000, 48
        flash = NS(spec=NS(rank=rank), before=rng.standard_normal((vocab, rank)).astype('f'), after=rng.standard_normal((vocab, rank)).astype('f'))
        for blocks, depth, rows in (1, 15, 32), (2, 15, 32), (4, 7, 32), (3, 7, 32), (8, 3, 32), (1, 7, 8):
            tokens, words = rng.integers(0, vocab, blocks).tolist(), rng.integers(0, vocab, (rows, 16)).astype('<u4')
            logits, gates = 9*rng.standard_normal((rows, 16)).astype('f'), rng.standard_normal((rows, 64)).astype('<f4').view('<u4') >> 16 << 16
            want = []
            for b, last in enumerate(tokens):
                for row in range(b*(depth+1)+1, (b+1)*(depth+1)):
                    sums = logits[row]+flash.after[words[row]] @ (flash.before[last]*gates.view('<f4')[row, :rank])
                    last = int(words[row][sums.argmax()])
                    want.append(last)
            got = Flash.walk(flash, tokens, depth, words[None, None], logits[None, None], (gates >> 16).astype('<u2')[None, None])
            self.assertEqual(sum(got, []), want)
        words[1, 3] = vocab
        with self.assertRaises(ValueError):
            Flash.walk(flash, tokens, depth, words, logits, (gates >> 16).astype('<u2'))


if __name__ == '__main__':
    unittest.main()
