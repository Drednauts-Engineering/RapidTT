"""The last projection before and after the cut (one card), and the whole Markov scores page (all cards).

    bin/rapidtt python -m tests.on_cards tests.test_v41_draft_vocabulary.Projection
    tools/sim 4 -m unittest tests.test_v41_draft_vocabulary.Chain
"""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT
from rapidtt.v41 import draft_head as words, draft_graph, expert_products, parallel
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.step_commands import Commands
from rapidtt.v41.weight_stream import place
from tests import on_cards, v41_small
from tests.test_v41_expert_products_early import check


class Projection(unittest.TestCase):
    def test_columns(self):
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        tt, card = cards.tt, cards.mesh
        store = Storage(NS(tt=tt, cards=[card]), LAYOUT.draft_rank, 1)
        self.addCleanup(store.close)
        g = Graph(store, HUB, words.STEPS, [])
        self.addCleanup(g.close)
        x = g.bf16(g.batch, words.K)
        v41_small.write(x, (np.random.default_rng(7).standard_normal(tuple(x.shape), 'f').view('I') >> 16).astype('H'))
        n = words.STRIPES[HUB]
        pages = v41_small.pages('draft', n*32, words.K, 4)

        def one(first, width, name):
            w = place(tt, card, parallel.slice_pages(pages, n*32, words.K, first, width))
            spec = NS(columns=[width*32], head=[w.buffer_address()])
            g.ops.clear()
            out, = words.logits([g], spec, [x])
            return check(cards, g, out, name)

        old = one(0, n, 'draft.head before')
        new = np.column_stack((one(0, n//2, 'draft.head after'), one(n//2, n//2, None)))
        if 'TT_METAL_MOCK_CLUSTER_DESC_PATH' not in os.environ:
            self.assertTrue(old.any() and np.isfinite(old.view('f')).all())
            np.testing.assert_array_equal(old, new)


@v41_small.all_cards
class Chain(unittest.TestCase):
    def test_all_scores(self):
        with v41_small.ranks([]) as engines:
            self.compare(engines)

    def compare(self, engines):
        rng = np.random.default_rng(7)
        pages = v41_small.pages('markov', words.VOCAB, words.RANK, 4)
        values = rng.standard_normal((words.STEPS, words.VOCAB), 'f')
        embedding = rng.standard_normal((words.VOCAB, words.RANK), 'f')
        embedding[:4] = 0                       # behind these tokens the scores are what the projection says
        values[0, [2, 32642, 65281, 98514]] = 100  # one equal maximum on each shard
        for e in engines:
            dev = e.storage.dev
            dev.expert_set = NS(mid=[])
            for card in dev.cards:
                mid = expert_products.allocate_mid(dev.tt, card)
                dev.weights.append(mid)
                dev.expert_set.mid.append(mid.buffer_address())
            draft_graph.reserve_l1(dev)
            dev.owner = dev
            dev.weight = lambda name: embedding
            # The projection itself is checked on a single card. Test the same partition here with a smaller K.
            dev.stored = lambda name: pages

        def inputs(cards, split, xs):
            out = []
            for q, first, width in zip(cards, split.offsets, split.columns, strict=True):
                out.append(q.const(values[:q.batch, first:first+width]))
            return out

        def run(both, count, steps):
            cmds, outputs, frames, copied = [], [], {}, []

            for e in reversed(engines if both else engines[-1:]):
                store, dev = e.storage, e.storage.dev
                with patch.object(words, 'K', words.RANK):
                    split = words.Split(dev, store.rank if both else None, frames if store.rank == 0 and both else None)
                    if both:
                        plan = words.Words(store, e.edges, split, frames.get(words.EMBED))
                        frames.update(split.away)
                rows = count*steps
                controls = np.zeros((rows, 256) if count == 1 else (count, 16), 'I')
                if count > 1:
                    controls[1:, 0] = np.arange(1, count)
                seeds = [place(dev.tt, c, controls) for c in dev.cards]
                if both:
                    xs = [place(dev.tt, c, np.full((rows, words.K//2), 71, 'I')) for c in dev.cards]
                    def injection(qs, split, rows):
                        if split.rank == 0:
                            for q, x in zip(qs, rows):
                                copied.append(q.empty(q.batch, words.K//2))
                                q.copy(x, copied[-1])
                        return inputs(qs, split, rows)
                    with patch.object(words, 'logits', injection):
                        outputs.append(plan.build(count, steps, xs, seeds))
                    cmds.append(plan.commands[count, steps])
                else:
                    order = []
                    qs = [Graph(store, c, rows, order) for c in range(LAYOUT.cards)]
                    for q, token in zip(qs, seeds, strict=True):
                        q.draft_box, q.draft_mid = dev.draft_l1[q.card]
                        q.ctrl = token
                    scores = inputs(qs, split, None)
                    outputs.append(words.chain(qs, e.edges, split, scores, draft_graph.TOKEN_AT) if count == 1 else
                                   words.chains(qs, e.edges, split, scores, seeds, count, steps))
                    cmds.append(Commands(qs, order))
            try:
                for cmd in cmds:
                    cmd.submit()
                result = [v41_small.read(t).copy() for t in outputs]
                if 'TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ:
                    return
                if both:
                    for cmd in cmds:
                        cmd.capture()
                    for cmd in cmds:
                        cmd.submit()
                    for e, cmd in zip(reversed(engines), cmds, strict=True):
                        self.assertFalse(e.edges.direct.faults(cmd.transfers))
                    for t in copied:
                        np.testing.assert_array_equal(v41_small.read(t), 71)
                    for t in outputs:
                        np.testing.assert_array_equal(v41_small.read(t), result[0])
                return result[0]
            finally:
                for cmd in cmds:
                    cmd.close()
                    for q in cmd.queues:
                        q.close()
                    cmd.order.clear()

        for count, steps in ((1, words.STEPS), (4, 1), (2, 2)):
            if steps == 2:
                values[1, 32641] = np.nan              # poison wins over all finite scores
            want = run(False, count, steps)
            if want is not None and count > 1:      # behind the five IDs, the best two scores of every step
                np.testing.assert_array_equal(want[:, 5:7].view('f'), np.sort(values[:count*steps:steps])[:, :-3:-1])
            if LAYOUT.ranks > 1:
                got = run(True, count, steps)
                if want is not None:
                    self.assertEqual(want[0, 0], 2)
                    np.testing.assert_array_equal(got, want)
