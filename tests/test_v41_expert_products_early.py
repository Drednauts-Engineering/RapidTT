"""One card: the first projection of a layer and the options of the draft. Compare all output bits.

    bin/rapidtt python -m tests.on_cards tests.test_v41_expert_products_early
    tools/sim 1 -m unittest tests.test_v41_expert_products_early  # correctness only
"""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import draft_experts, draft_graph, kv_plan, expert_products
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import EXPERT, allocate_expert_mailbox, place
from tests import v41_draft_random, on_cards, v41_small
from tests.v41_expert_card import Card, NOBODY, TOP_K, for_the_simulator
from tools import measure

ROWS, TOP, HIDDEN, INNER = MODEL.draft.block, draft_experts.TOP, MODEL.hidden, MODEL.moe.inner
EXPERTS = 5
SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires cards or tools/sim')
class Draft(unittest.TestCase):
    def setUp(self):
        if SIMULATED:
            for_the_simulator(self)
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        tt, card = self.tt, self.card = self.cards.tt, self.cards.mesh
        self.box, self.middle = allocate_expert_mailbox(tt, card), expert_products.allocate_mid(tt, card)
        shapes = ((INNER, HIDDEN),)*2+((HIDDEN, INNER),)
        self.keep = [[place(tt, card, v41_draft_random.pages(np.random.default_rng((e, i)), shape, 2)) for i, shape in enumerate(shapes)] for e in range(EXPERTS)]
        self.storage = Storage(NS(tt=tt, cards=[card]*2, expert_mailboxes=[self.box]*2), 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)

    def made(self):
        """The graph for a draft block, its input and its result."""
        g = Graph(self.storage, HUB, ROWS, [])
        self.addCleanup(g.close)
        g.draft_box, g.draft_mid = self.box.buffer_address(), self.middle.buffer_address()
        bank = np.zeros((draft_experts.EXPERTS, draft_experts.BANK), np.uint32)
        bank[:, 3] = draft_experts.REMOTE
        for e, home in enumerate(self.keep):
            bank[e] = *(t.buffer_address() for t in home), 2 | 2 << 8
        routes, slots = np.zeros((ROWS, 32), np.uint32), ROWS*TOP
        picks = np.arange(slots).reshape(ROWS, TOP) % EXPERTS
        routes[:, :TOP] = np.sort(picks, 1)
        self.assertTrue(all(len(set(r)) == TOP for r in routes[:, :TOP].tolist()))
        routes[:, TOP:2*TOP] = np.random.default_rng(EXPERTS).uniform(.1, 1, (ROWS, TOP)).astype('f').view('I')
        x, mid, y = g.bf16(ROWS, HIDDEN), g.buffer('mid', slots, INNER, self.tt.bfloat16), g.temp('routed', slots, HIDDEN)
        jobs, rowmap = g.temp('jobs', slots, 80), g.temp('map', ROWS, 16)
        fn, tensors, desc = draft_experts.jobs(g, g.const(routes), g.const(bank.reshape(1, -1)), x, mid, y, jobs, rowmap)
        fn(tensors, desc)
        for dims, src, dst in zip(EXPERT, (x, mid), (mid, y), strict=True):
            g.append(self.tt.generic_op, *draft_graph.routed(g, dims, src, dst, jobs, slots, receiving=LAYOUT.cards > 1 and dst is y))
        v41_small.write(x, v41_draft_random.numbers('x').standard_normal((ROWS, HIDDEN), 'f').view('<u2')[:, 1::2])
        return g, y

    def test_options(self):
        results = []
        for options in (), expert_products._VARIANT:
            with patch.object(expert_products, '_VARIANT', options):
                g, y = self.made()
            v41_small.write(y, np.full((ROWS*TOP, HIDDEN), 0x7fc00000, '<u4'))
            results.append(check(self.cards, g, y, 'draft, 5 BFP2' if options else None))
        self.assertTrue(np.isfinite(results[0].view('f')).all() and results[0].any())
        np.testing.assert_array_equal(*results)


def check(cards, g, output, name):
    def run():
        for fn, tensors, desc in g.ops:
            fn(tensors, desc)
    if name and not SIMULATED:
        measure.program(cards, name, run)
    else:
        run()
    return v41_small.read(output).copy()


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires cards or tools/sim')
class Target(unittest.TestCase):
    def test_first_projection(self):
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        experts = [2*LAYOUT.ranks*i for i in range(1, 7)]
        card = Card(self, {0: dict.fromkeys(experts, 'compact'), 1: dict.fromkeys(experts, 'bfp2')}, mesh=cards.mesh)
        ids = np.full((6, TOP_K), NOBODY)
        for i, eid in enumerate(experts):
            ids[i, 0], ids[(i+1) % 6, 1] = eid, eid
        rng = np.random.default_rng(6)
        data = rng.standard_normal((6, HIDDEN), 'f'), ids, rng.uniform(.05, .9, ids.shape).astype('f')
        # Use the original schedule on a native copy of exactly the same matrices.
        kernel = card.tt.KernelDescriptor

        def before(*args, **kwargs):
            if 'defines' in kwargs:
                kwargs['defines'] = [(k, v) for k, v in kwargs['defines'] if k != 'EP_SOON']
            return kernel(*args, **kwargs)

        with patch.object(card.tt, 'KernelDescriptor', before):
            native = card.run(1, *data)[:, :2]
        self.assertTrue(np.isfinite(native.view('f')).all() and native.any())
        g, places, y = card.step(0, *data)
        got = check(cards, g, y, 'hub, 6 compact')
        np.testing.assert_array_equal(got[v41_small.read(places)[:, :2]], native)
        g.close()


if __name__ == '__main__':
    unittest.main()
