"""The attention of a block over the records that its queries have chosen (rapidtt/v41/chunk_heads_slab.py). A part of 16 heads has the same bits whether the program computes
it alone or with others. They are those of the programs before it, which took the queries from v41_chunk_rope_32.

    tools/sim 1 -m unittest tests.test_v41_chunk_heads_slab                                 # tools/sim 0 only compiles
    python3 -B -m tools.measure --cards 1 --test tests.test_v41_chunk_heads_slab            # and where the time goes"""
from copy import copy
import hashlib
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tools import measure
from rapidtt.v41 import chunk_heads_slab
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.chunk_views import Device, Panel
from rapidtt.v41.chunk_heads import mailbox
from rapidtt.spec import HUB, MODEL
from tests.on_cards import cards, soil
from tests.v41_small import read, write

ROWS, PANELS, KEEP = 512, 16, 512
RECORDS = 4096                          # in the slab. A real one has room for 65,536
SLOTS, SLOT = 2, 1                      # of how many sequences which one it is


def chosen(rng, others=60, visible=(RECORDS,)*ROWS):
    """Records in ascending order [row, KEEP], of the first `visible` ones. Rows that follow each other choose many of the same ones, as in a text: so many are
    others. Nobody writes down what a row takes that sees no more than it can take: there are random bits."""
    out, taken = rng.integers(1 << 32, size=(ROWS, KEEP), dtype='I'), rng.choice(visible[0], KEEP, replace=False)
    for row, most in zip(out, visible):
        taken = taken.copy()
        new = np.setdiff1d(rng.choice(most, others, replace=False), taken)
        taken[rng.choice(KEEP, len(new), replace=False)] = new
        if most > KEEP:
            row[:] = np.sort(taken)
    return out


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a card')
class Heads(unittest.TestCase):
    LAYER, START = 20, 16384            # START: the first row
    # What earlier programs left for the four parts. They had other kernels (on a card)
    KNOWN = ['42d7290f86e69398', '61f64f9c8620b525', '7dc6ab1cf17c73d7', 'e8b613ed310eb522']

    def setUp(self):
        START, RATIO = self.START, MODEL.layers[self.LAYER].mixer.lookup.ratio
        self.rng = rng = np.random.default_rng(1223)
        sinks = rng.standard_normal(64, 'f')
        self.cards = c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)
        dev = NS(tt=c.tt, cards=[c.mesh], weight=lambda name: sinks, weight_pages=None)
        self.g = g = Graph(Storage(dev, 0, SLOTS), HUB, ROWS, [])
        self.addCleanup(g.close)
        g.layer, g.tt = self.LAYER, Device(g.tt)
        normal = lambda *shape: rng.standard_normal(shape, 'f')                             # noqa: E731
        rows = normal(127+ROWS, 512)                                        # of the window: START-127 and so on
        ring, holds = normal(SLOTS, 160, 512), normal(PANELS-1, 160, 512)
        for j in range(PANELS):
            for row in range(START+32*j-127, START+32*j+32):
                (holds[j] if j < PANELS-1 else ring[SLOT])[row % 160] = rows[row-START+127]
        ctrl = np.zeros((ROWS, 256), 'I')
        ctrl[:, 0], ctrl[:, 1] = np.arange(START, START+ROWS), SLOT
        angles = normal(ROWS, 32)*3
        phases = np.stack([np.cos(angles), np.sin(angles)], -1).reshape(ROWS, 64)
        ratios = np.repeat(np.exp(normal(ROWS, 1)), 64, 1)
        self.meta = g.const(np.array([[1, RECORDS, SLOT, START//RATIO]+[0]*12], 'I'))
        self.slab = g.bf16(RECORDS, 512)
        write(self.slab, (normal(RECORDS, 512).view('I') >> 16).astype('u2'))
        ctrl, holds, ring, selected, coeffs = (g.const(x) for x in (ctrl, holds.reshape(-1, 512), ring.reshape(-1, 512), self.choose(), np.hstack([phases, ratios])))
        self.same = [(Panel(ctrl, j, PANELS), Panel(holds, j, PANELS-1) if j < PANELS-1 else ring, Panel(selected, j, PANELS), Panel(coeffs, j, PANELS))
                     for j in range(PANELS)]
        self.selected, self.coeffs = selected, coeffs
        self.queries = [normal(ROWS, 16*512) for _ in range(4)]             # of Q_b: a row for each, with its 16 heads
        self.plane = NS(shape=(MODEL.context, 96))

    def choose(self, others=60):
        ratio = MODEL.layers[self.LAYER].mixer.lookup.ratio
        return chosen(self.rng, others, [min(RECORDS, (self.START+row+1)//ratio) for row in range(ROWS)])

    def terms(self, part, heads, behind=0):
        """behind: numbers in a row of the queries behind those of the heads."""
        out, queries = [], self.g.const(np.pad(self.queries[part], ((0, 0), (0, behind)), constant_values=np.nan))
        for j, (ctrl, window, selected, coeffs) in enumerate(self.same):
            c = copy(self.g)
            c.ctrl, c.part = ctrl, part
            out.append((c, Panel(queries, j, PANELS), window, self.plane, selected, coeffs, heads[j]))
        return out

    def outputs(self):
        return [self.g.bf16(16*512//32, 1024) for _ in range(PANELS)]

    def run_(self, parts):
        """The programs, and the words of what they leave [part, panel, page, 512]."""
        copies = [self.g.empty(16*512//32*PANELS, 512) for _ in parts]          # the host does not read BF16
        for heads, words in zip(parts, copies):
            for j, t in enumerate(heads):
                self.g.copy(t, Panel(words, j, PANELS))
        for fn, tensors, desc in self.g.ops:
            fn(tensors, desc)
        self.g.ops.clear()
        self.assertFalse(read(mailbox(self.g)).any())       # what the next program counts from
        return [read(words).reshape(PANELS, -1, 512).copy() for words in copies]

    @unittest.skipUnless(measure.PASS == 'time', 'once is enough')
    def test_parts_together(self):
        soil(self.cards)
        want = {}
        for parts, behind in ((0, 1, 2, 3), 0), ((0,), 1024), ((2, 1), 0):
            with self.subTest(parts):
                got = [self.outputs() for _ in parts]
                chunk_heads_slab.append([self.terms(part, heads, behind) for part, heads in zip(parts, got)], self.slab, self.meta)
                for part, words in zip(parts, self.run_(got)):
                    for j in range(PANELS):
                        np.testing.assert_array_equal(words[j], want.setdefault(part, words)[j], f'part {part}, panel {j}')
        self.assertEqual([hashlib.sha1(np.ascontiguousarray(want[part])).hexdigest()[:16] for part in range(4)], self.KNOWN)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'only cards know the time')
    def test_times(self):
        """Where the time of the program goes for so many parts. If all rows choose the same records the cores that compute wait for nobody."""
        for others, parts in (60, 1), (60, 2), (60, 4), (0, 4):
            write(self.selected, self.choose(others))
            chunk_heads_slab.append([self.terms(part, self.outputs()) for part in range(parts)], self.slab, self.meta)
            (run, tensors, desc), = self.g.ops
            self.g.ops.clear()
            measure.program(self.cards, f'{parts} parts, {others} other records in the next row', lambda: run(tensors, desc), times=100)


class FirstOfItsKind(Heads):
    """The first block of a text that chooses its records, in a layer with a record for every other row: its first row sees 512 records."""
    LAYER, START = next(l for l, layer in enumerate(MODEL.layers) if layer.mixer.lookup and layer.mixer.lookup.ratio == 2), 1024
    KNOWN = ['82ce2e497207a983', 'e4e50ab89e0555d8', '45887a3de4421110', 'b4a00efa34ba446e']
    test_times = None


if __name__ == '__main__':
    unittest.main()
