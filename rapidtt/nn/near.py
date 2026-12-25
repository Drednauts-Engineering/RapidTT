"""The best word of every row in two steps: first which words can be the best ones, by a copy of the matrix in fewer bits, and then all of these again by the matrix itself. For head.py. again.py does the
same for so many words of a row at most. But a row for which the model has no idea can have hundreds that are nearly as good as the first one, and there 64 were too few (measured: of 3,200 rows of eight
texts one lost its word, behind a number in a log).

    near = Near(cards, words, vocabulary, reach, rows)          # as best.Best, for a product with the copy
    lists = product(cards, [x], ..., best=near)
    y = near.again(x, lists, head)                              # as best.py gives it for one word: [1, 1, rows, 1], or [1, 1, rows, 2] for Best.of_all()

How often a core has to read a column of tiles for that depends on the texts. The words that are less than 5 behind the first one are 25 of a row, but half of the rows have 5 or fewer.
"""
import numpy as np

from .dense import FIDELITY
from .launch import Launch
from .moe import empty_table
from .weights import TILE_BYTES


class Near:
    k = 2                                   # more than one word is wanted (kernels/nn_pick.hpp)

    def __init__(self, cards, on_card, words, reach, rows=None):
        """on_card: words of a card, words: of all of them. reach: a word whose logit by the copy is that much less than that of the first one of all cards is not looked at again. rows: the Rows of the
        step, if it has fewer than a tile"""
        self.cards, self.on_card, self.words, self.reach, self.rows, self.peaks = cards, on_card, words, reach, rows, None

    def _pages(self, count, words):
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, 1, count, words)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM)
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    def begin(self, p, rows, each, cores):
        """What the program p of dense.product() needs more. Returns what comes out of it instead of a line: the best number of this card for every row. each: columns of a core. cores: those that have some.
        What again() has to know of all others stays in the L1 of the cores until then."""
        self.homes, half = 1, -(-rows//8)*16            # half: what a core tells the root on a NoC (kernels/nn_pick_io.hpp)
        p.buffer(17, p.all, 'uint32', 1, page=2*128+2*cores*half+64+64*rows)
        p.buffer(16, range(cores), 'uint32', each, page=128*rows, tile=(rows, 32))
        self.peaks = empty_table(self.cards, (4*-(-each//2)*8*rows+2*half)//4)
        p.shard(18, self.peaks, range(cores))
        for _ in range(3):
            p.semaphore()
        return self._pages(rows, 2)

    @property
    def constants(self):
        return dict(k=self.k, words=self.on_card, vocabulary=self.words, bar=int(np.float32(self.reach).view('<u4')), late=1)

    @property
    def table(self):
        """What the kernels get: the table that begins with the number of the rows of the step, or 0"""
        return [self.rows.table.buffer_address() if self.rows else 0]

    def room(self, rows, each):
        """Bytes of L1 that a core needs for the words of 32 rows and more besides what dense.py always leaves"""
        return 128*each*rows

    def _bars(self, lists):
        """For every row how large the number of a word has to be, on all cards the same"""
        cards, rows, p = self.cards, lists.shape[-2], Launch(self.cards)
        y, each = self._pages(1, 32), -(-rows//8)
        p.buffer(4, p.all, 'uint32', 1, page=512*each+128)
        common = [lists.buffer_address(), y.buffer_address(), int(np.float32(self.reach).view('<u4'))]
        cards.exchange.bring(p, 1, each, 'nn_pick_all', common, line_in=4, shared=rows, rows=rows, k=1, bars=1)
        p.run(lists, y)
        return y

    def again(self, x, lists, head):
        """x: the line that the head reads. lists: what begin() gives. head: the Head whose words these are. The copy has them at the same places."""
        cards, bars, (run,), p, tall, shard = self.cards, self._bars(lists), head.runs, Launch(self.cards), x.shape[-2], x.memory_config().shard_spec
        (high, columns), (format,), (inputs,), peaks = head.piece, run.formats, run.rows, self.peaks
        every, half, busy, homes = len(p.all), -(-inputs//2), range(run.cores), min(tall, len(p.all))
        for side, count in enumerate((half, inputs-half)):
            p.buffer(side, p.all, 'bf16', max(count, 1), tile=(tall, 32))
            p.buffer(2+side, busy, format, 2*max(count, 1))
        p.buffer(4, p.all, 'uint32', 1, page=2*128+16*tall)
        p.buffer(5, p.all, 'uint32', 1, page=64)
        p.buffer(6, p.all, 'uint32', 1, page=-(-tall//homes)*(16*run.cores+2*64))
        p.shard(7, peaks, busy)
        p.buffer(16, busy, 'fp32', 2, tile=(tall, 32))
        for _ in range(3):
            p.semaphore()
        y = self._pages(tall, 1 if cards.n == 1 else 2)
        line = dict(each0=shard.shape[1]//32, each1=0, whole0=0, whole1=0, root=every-1, last=every-1)
        shape = dict(inputs=1, rows0=inputs, rows1=0, portion=half, each=head.each, columns=columns, block=high, act=0, cards=cards.n, k=1, tile=64*tall, rows=tall, all=every, words=head.words,
                     vocabulary=head.vocabulary, span=run.cores, prefix=head.first, gap=head.gap)
        shape.update(head.order.constants if head.order else {})
        common = [t.buffer_address() for t in (cards.number, x, bars, run.matrices[0], y)]
        for noc in (0, 1):
            p.move('nn_near_io', p.all, noc, common=common, size=TILE_BYTES[format], **line, **shape)
        p.compute('nn_near_compute', busy, fidelity=FIDELITY, full=True, **shape)
        p.run(x, bars, run.matrices[0], peaks, y)
        return y
