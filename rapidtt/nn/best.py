"""The best words of every row, chosen in the program of the product that makes the logits. kernels/nn_pick.hpp says how.

    best = Best(cards, 16, on_card, words)      # the first on_card outputs of card i are the words from i*on_card on, of `words` in all
    lists = product(cards, [x], ..., best=best)
    tokens, logits = best.of_all(lists)
"""
import numpy as np

from .launch import Launch


class Best:
    def __init__(self, cards, k, on_card, words, first=0, gap=0, reach=0., rows=None):
        """reach: of a card, leave out the words whose logit is that much less than that of its first one. With a list of all others from every core, a card needs 50 us more for eight rows of
        65,536 words than the products take, and without 5. rows: the Rows of the step, if it has fewer than a tile."""
        self.cards, self.k, self.on_card, self.words = cards, k, on_card, words
        self.first, self.gap, self.reach, self.rows = first, gap, reach if k > 1 else 0., rows

    def _tensor(self, rows, columns, format='uint32'):
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, 1, rows, columns)), getattr(tt, format), tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    def begin(self, p, rows, each, cores):
        """What the program p of dense.product() needs more. Returns what comes out of it instead of a line: for every row a list of the k
        best words of this card, uint32 [1, 1, rows, 2k] in rows, before each word its key, which is larger if it is better. If one word of
        the only card is wanted, it is just that word, [1, 1, rows, 1]. each: columns of a core. cores: those that have some."""
        self.homes, size = min(rows, len(p.all)), -(-self.k//2)*16                          # bytes of a list in L1
        most = -(-rows//self.homes)                     # rows that a core has to finish
        half = -(-rows//8)*16                           # what a core tells the root on a NoC: kernels/nn_pick_io.hpp
        p.buffer(17, p.all, 'uint32', 1, page=most*(cores*size+-(-size//64)*64)+64+bool(self.reach)*2*(128+cores*half))
        if self.reach:
            p.buffer(16, range(cores), 'uint32', each, page=128*rows, tile=(rows, 32))
            p.buffer(18, range(cores), 'uint32', 1, page=(4*-(-each//2)*8+size)*rows+2*half)
            for _ in range(2):
                p.semaphore()
        elif self.k == 1:
            p.buffer(16, range(cores), 'uint32', 2, page=64*rows, tile=(rows, 16))
        else:
            p.buffer(16, range(cores), 'uint32', min(each, 8), page=128*rows, tile=(rows, 32))
            p.buffer(18, range(cores), 'uint32', 1, page=size*rows)
        p.semaphore()
        return self._tensor(rows, 1 if self.k == self.cards.n == 1 else 2*self.k)

    @property
    def constants(self):
        keep = dict(prefix=self.first, gap=self.gap) if self.gap else {}
        if self.reach:
            keep['bar'] = int(np.float32(self.reach).view('<u4'))
        return dict(k=self.k, words=self.on_card, vocabulary=self.words, **keep)

    @property
    def table(self):
        """What the kernels get if there is a reach: the table that begins with the number of the rows of the step, or 0"""
        return [self.rows.table.buffer_address() if self.rows else 0] if self.reach else []

    def room(self, rows, each):
        """Bytes of L1 that a core needs for the words of 32 rows and more besides what dense.py always leaves"""
        return 192*each*rows if self.reach else 0

    def of_all(self, lists):
        """The best of the lists of all cards: the words, uint32 [1, 1, rows, k] in rows, and their logits in FP32 if k > 1. The same on all
        cards."""
        cards, rows = self.cards, lists.shape[-2]
        words, logits = self._tensor(rows, self.k), self._tensor(rows, self.k, 'float32') if self.k > 1 else None
        p, page, half = Launch(cards), -(-self.k//8)*64, -(-self.k//16)*64                  # bytes of a list, and of its words
        shared = min(rows, 512//page*8)                 # rows of a core. What it sends to the other cards counts in tiles of eight rows in BF16
        each, cores = -(-shared*page//512), -(-rows//shared)
        p.buffer(4, p.all, 'uint32', 1, page=512*each+2*half*shared)
        common = [t.buffer_address() if t else 0 for t in (lists, words, logits)]
        cards.exchange.bring(p, cores, each, 'nn_pick_all', common, line_in=4, shared=shared, rows=rows, k=self.k)
        p.run(lists, *([logits] if logits else ()), words)
        return words, logits
