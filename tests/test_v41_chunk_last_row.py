"""The logits behind a prompt from its last chunk (rapidtt/v41/chunk_last_row.py): who takes the row, and how it gets out of the chunk.

    tools/sim 1 -m unittest tests.test_v41_chunk_last_row.Pick
    cd "$(python3 -B tools/layout.py 1x2)" && tools/sim 2 -m unittest tests.test_v41_chunk_last_row.Place                # or 2x1, or 1x1 with one card
The numbers themselves need the weights: tests/test_v41_prefill_cards.py."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import chunk_layer_few, kv_plan, parallel
from rapidtt.v41.chunk_last_row import LastRow, pick
from rapidtt.v41.chunk_layer_few import M, Chunk
from rapidtt.v41.chunk_views import Panel
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.prefill import BLOCK, N, Prefill
from rapidtt.v41.step_commands import Commands
from tests import on_cards, v41_small
from tests.test_v41_chunk_exchange_cards import open_links
from tests.test_v41_chunk_records_pick import controls, records
from tests.v41_small import read, write


class Who(unittest.TestCase):
    def plan(self, tokens, start=0, last=True, context=1 << 20):
        return Prefill.plan_chunks(NS(model=NS(context=context), last_row=object() if last else None), tokens, start)

    def test_which_chunk_has_the_last_row(self):
        """The last one, if it computes a block for it anyway. It gets no block and no chunk of its own."""
        for tokens, start, want in ((301, 0, [(0, 301)]), (BLOCK+1, 0, [(0, BLOCK)]), (BLOCK+2, 0, [(0, BLOCK+2)]), (N, 0, [(0, None)]), (N+1, 0, [(0, None)]),
                                    (N+700, 0, [(0, None), (N, 700)]), (N+700, 256, [(256, None), (256+N, 444)]), (2*N, 32, [(32, None), (32+N, N-32)]), (100, 0, []),
                                    (N+BLOCK, 0, [(0, None), (N, BLOCK)])):
            with self.subTest(tokens=tokens, start=start):
                self.assertEqual(self.plan(tokens, start), want)
                without = [(first, n) for first, n in self.plan(tokens, start, last=False)]
                self.assertEqual(sum(n or N for _, n in without), tokens-1-start if want else 0)
        self.assertEqual(self.plan(2001, context=2000), [(0, 2000)])            # there is no such position

    def test_whose_step_it_is(self):
        a, b, last = object(), object(), object.__new__(LastRow)
        last.forget()
        step = lambda seq=a, at=300, token=7, predict=True, rows=1: last.takes([seq], [at]*rows, [[5, 6, token]]*rows, predict)
        self.assertFalse(step())
        last.offer(a, 300, 7, 300)
        self.assertTrue(step())
        for what in dict(seq=b), dict(at=301), dict(token=8), dict(predict=False), dict(rows=2):
            with self.subTest(**what):
                self.assertFalse(step(**what))
        last.offer(None, 300, 7, 300)           # nobody has the slot any more
        self.assertFalse(step())
        last.offer(a, 300, 7, 300)
        last.forget()
        self.assertFalse(step())


class Pick(unittest.TestCase):
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        on_cards.soil(self.cards)

    def graph(self):
        storage = Storage(NS(tt=self.cards.tt, cards=[self.cards.mesh]), 0, kv_plan.SLOTS)
        self.addCleanup(storage.close)
        g = Graph(storage, 0, 1, [])
        self.addCleanup(g.close)
        return g

    def test_rows(self):
        """Of the tables of a chunk: a row in one page, a row in five of them, and the same in a part of the table."""
        g, rng = self.graph(), np.random.default_rng(3)
        streams, inputs, chosen = g.empty(24, MODEL.streams_dim), g.empty(240, 512), g.empty(40, MODEL.index.keep)      # the same pages as in BF16
        tables = [rng.integers(0, 1 << 32, tuple(t.shape), '<u4') for t in (streams, inputs, chosen)]
        for t, words in zip((streams, inputs, chosen), tables):
            write(t, words)
        rows = tables[1].reshape(48, -1)
        for what, src, page, dst, want in ((('streams', 13), streams, 13, g.empty(1, MODEL.streams_dim), tables[0][13]),
                                           (('inputs', 7), inputs, 35, g.empty(1, MODEL.hidden//2), rows[7]),
                                           (('inputs of the second half', 9), Panel(inputs, 1, 2), 45, g.empty(1, MODEL.hidden//2), rows[33]),
                                           (('records', 39), chosen, 39, g.empty(1, MODEL.index.keep), tables[2][39])):
            with self.subTest(what=what):
                pick(g, src, page, dst)
                (run, tensors, desc), = g.ops
                run(tensors, desc)
                g.ops.clear()
                np.testing.assert_array_equal(read(dst).ravel(), want)


@unittest.skipIf(LAYOUT.shards == LAYOUT.parts, 'chunk_layer_few.py is for one or two cards')
@v41_small.all_cards
class Place(unittest.TestCase):
    """From the chunk into the buffers of a step, on all cards of the layout, over the wires of the prefill."""
    BLOCKS = 0, 6                       # their last rows are in the first part of the chunk and in the last one, so not on the same card of two

    def test_behind_65536_records(self):
        """The last row of a prompt can be the last one of a block, and there v41_chunk_records_compact.cpp has put places in the slab in the stead of the records.
        A step gets their numbers."""
        rng, start, rows = np.random.default_rng(36), 16*N, [BLOCK*b+BLOCK-1 for b in self.BLOCKS]
        chunks = Prefill.plan_chunks(NS(model=NS(context=1 << 20), last_row=object()), start+BLOCK, 0)
        self.assertEqual(chunks[-1], (start, BLOCK))            # with its last row
        self.own = {b: records(rng, start+BLOCK*b, 30000) for b in self.BLOCKS}
        self.streams, self.inputs = ({row: rng.integers(0, 1 << 32, (1, words), '<u4') for row in rows} for words in (MODEL.streams_dim, MODEL.hidden//2))
        engines = self.enterContext(v41_small.ranks(()))
        pins = open_links(engines)
        self.addCleanup(pins.clear)
        made = [self.made(e, start) for e in engines]
        for row in rows:
            for chunk, group in made:                           # of both hosts, before anything is read
                Chunk.place(chunk, group, row)
            for chunk, group in made:
                for q in parallel.cards(group):
                    with self.subTest(row=row, rank=q.rank, card=q.card):
                        np.testing.assert_array_equal(read(q.locals['attn.selected'])[0], self.own[row//BLOCK][-1])
                if group.g.rank == LAYOUT.head_rank:
                    np.testing.assert_array_equal(read(group.h), self.streams[row])
                    np.testing.assert_array_equal(read(group.activation), self.inputs[row])

    def made(self, e, start):
        """What Chunk.place() reads of a chunk on the cards of a host, and the buffers of a step for one row."""
        rank, hub = e.storage.rank, LAYOUT.shard(LAYOUT.head_rank, HUB)
        base, step = ([Graph(e.storage, card, n, []) for card in range(LAYOUT.cards)] for n in (N, 1))
        for q in (*base, *step):
            self.addCleanup(q.close)
        chunk = NS(base=base, compiled=True, selection=[q.empty(N, MODEL.index.keep) for q in base], packet=[q.empty(N*MODEL.hidden//1024, 512) for q in base],
                   records=[(q.empty(64, 16), q.empty(512, 1024)) for q in base])
        last = object.__new__(chunk_layer_few.Rows)                 # as Rows.__init__() has it
        last.hub, last.leaf = hub, 1-hub
        last.cards = [card if of == rank else None for of, card in (divmod(i, LAYOUT.cards) for i in (hub, 1-hub))]
        last.edges = chunk_layer_few.Links(e, chunk) if LAYOUT.shards > 1 else None
        last.t = [NS(part=part, h=q.empty(M, MODEL.streams_dim)) for q in base for part in LAYOUT.parts_of(rank, q.card)]
        chunk.cache = {MODEL.depth-1: last}
        for q, g, selection, packet, (meta, inverse) in zip(base, step, chunk.selection, chunk.packet, chunk.records):
            for row in self.streams:
                v41_small.rows(g, packet, 5*row, 5, self.inputs[row].reshape(5, 512))
                if t := last.part(row//M):
                    if row//M in LAYOUT.parts_of(rank, q.card):
                        v41_small.rows(g, t.h, row % M, 1, self.streams[row])
            ctrl, maps, merged = q.empty(BLOCK, 256), q.empty(1024, 1024), q.empty(32, 2064)
            for b, own in self.own.items():
                write(ctrl, controls(start+BLOCK*b, slot=0))
                v41_small.rows(g, selection, BLOCK*b, BLOCK, own)
                part = [Panel(t, b, N//BLOCK) for t in (selection, meta, inverse)]
                for i in range(3):      # as chunk_records.prepare() does it for a layer with a lookup
                    q.op('v41_chunk_records_compact', [ctrl, part[0], maps, merged, *part[1:]], (1,), work=32, scratch=305152, defines={'RECORDS_PASS': i})
                Commands([q], q.order).submit()
                q.order.clear()
                q.ops.clear()
                self.assertTrue((v41_small.rows(g, selection, BLOCK*b, BLOCK) != own).any())
        g, p = (*step, None)[:2]
        return chunk, NS(g=g, peer=p, h=g.empty(1, MODEL.streams_dim), activation=g.empty(1, MODEL.hidden//2))


if __name__ == '__main__':
    unittest.main()
