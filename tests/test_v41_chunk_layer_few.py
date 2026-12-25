"""What a chunk of the prefill on one or two cards sends (rapidtt/v41/chunk_layer_few.py), without cards."""
from types import SimpleNamespace as NS
import unittest

from rapidtt.spec import MODEL
from rapidtt.v41 import chunk_layer_few, chunk_run, chunk_records
from rapidtt.v41.chunk_layer_few import BLOCK, M, N

SLAB, POOL, FEW, BOTH = (True, False, False), (False, True, False), (False, False, True), (True, True, False)


def controls(first, fill=None, slot=0):
    return chunk_run.controls(NS(_e=NS(context=MODEL.context)), [5]*(first+N), first, slot=slot, fill=fill)


class Ways(unittest.TestCase):
    """The attention of a block has two ways to its records, and one of its own for the first rows of a text (FEW). The host leaves out the programs of those that
    the cards would not take."""
    def test_which(self):
        for first, fill, ratio, want in ((0, None, 1, [FEW]+[SLAB]*7), (0, None, 2, [FEW]*2+[SLAB]*6), (0, 700, 1, [FEW, POOL]),
                                         (1024, 512, 2, [SLAB]), (992, 512, 2, [POOL]), (16384, 1500, 1, [SLAB]*2+[POOL]), (16384, None, 2, [SLAB]*8),
                                         (61440, None, 1, [SLAB]*8), (61472, None, 1, [SLAB]*7+[BOTH]), (65536, None, 1, [BOTH]*8), (65536, 4000, 1, [BOTH]*7+[POOL]),
                                         (65536, None, 2, [SLAB]*8), (126976, None, 2, [SLAB]*8), (131072, None, 2, [BOTH]*8)):
            with self.subTest(first=first, fill=fill, ratio=ratio):
                blocks = -(-(fill or N)//BLOCK)
                self.assertEqual(chunk_records.ways(controls(first, fill)[:BLOCK*blocks], ratio), tuple(want))

    def test_front(self):
        """A layer with one program before eight blocks, four for each of them, whose second to fourth are those of chunk_records.attend, one for the rows of each part,
        and one behind the experts. These layers have no programs of their own for FEW: it takes the pool."""
        rows = object.__new__(chunk_layer_few.Rows)
        order = [('weights', 0), *((what, b) for b in range(8) for what in ('Q_b', 'slab', 'pool', 'pool too')), *(('rows', k) for k in range(4)), ('tail', 0)]
        rows.chunk, rows.layer, rows.ep, rows.cut, rows.order, rows.after = NS(compiled=False), 3, [], {}, order, len(order)-1
        rows.sections = [(0, False, 0, 1), *((BLOCK*b, False, 1+4*b, 5+4*b) for b in range(8)), *((M*k, False, 33+k, 34+k) for k in range(4)), (0, False, 37, 38)]
        rows.attends = [(b, (range(2+4*b, 3+4*b), range(3+4*b, 5+4*b))) for b in range(8)]
        ratio = MODEL.layers[3].mixer.lookup.ratio
        self.assertEqual(rows.front(N, controls(0)).order+rows.tail.order, order)              # the first chunk of all compiles them
        rows.chunk.compiled = True
        for first, live in (0, N), (16384, N), (65536*ratio, N), (8192, 1100):
            with self.subTest(first=first, live=live):
                ctrl, blocks = controls(first, None if live == N else live), -(-live//BLOCK)
                front = rows.front(live, ctrl).order
                want = [('weights', 0)]
                for b, (slab, pool, few) in enumerate(chunk_records.ways(ctrl[:BLOCK*blocks], ratio)):
                    want += [('Q_b', b), *[('slab', b)]*slab, *[('pool', b), ('pool too', b)]*(pool or few)]
                self.assertEqual(front, want+[('rows', k) for k in range(-(-live//M))])
                self.assertEqual(rows.tail.order, [('tail', 0)])
                self.assertIs(rows.front(live, ctrl).order, front)


if __name__ == '__main__':
    unittest.main()
