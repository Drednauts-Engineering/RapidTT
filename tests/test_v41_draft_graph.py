"""The graphs of the draft model on its cards, as the engine builds them (tests/v41_draft.py)."""
from collections import Counter
from types import SimpleNamespace as NS
import unittest

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import draft_head, draft_graph, weight_stream
from tests import v41_transfers
from tests.v41_draft import build, cores, programs, proposal

SHAPES = [(k, depth) for k in range(2, 8) for depth in range(1, 6) if k*depth <= 8]     # of a launch for several sequences


@unittest.skipIf(LAYOUT.cards == 1, 'a card alone waits for nobody')
class QueueTests(unittest.TestCase):
    """The cards wait for each other. Without a single free page in a socket, both queues must still come to their end."""
    def met(self, queue):
        return [t for p in queue for t in p.meets]

    def test_one_sequence(self):
        queues = proposal()
        hub, leaf = queues
        self.assertEqual(self.met(queues[hub]), self.met(queues[leaf]))
        layers, steps = len(MODEL.draft.layers), MODEL.draft.block
        down = layers*(160 + 17 + 25) + 25                  # 2 KiB pages: window, Q_a, router; then the head's input
        up = layers*(25 + 50 + 150)                         # O_b, the shared expert, the routed ones
        total = Counter()
        for *way, n in self.met(queues[hub]):
            total[tuple(way)] += n
        self.assertEqual(total, {(hub, leaf, 2048): down*2048, (leaf, hub, 2048): up*2048,
                                 (hub, leaf, 128): (layers*steps + steps)*128, (leaf, hub, 128): steps*128})    # routes of a row; best of a step
        v41_transfers.check([queues]*3)

    def test_several_sequences(self):
        d = build(self)
        pinned = len(d.dev.owner.pinned)
        for shape in SHAPES:
            with self.subTest(sequences_and_depth=shape):
                graphs = d._graphs(*shape)
                self.assertEqual(len(d.dev.owner.pinned), pinned)       # the weights are there already
                queues = v41_transfers.programs(d, graphs.order, graphs.transfers)
                self.assertEqual(*map(self.met, queues.values()))
                self.assertGreater(v41_transfers.check([queues]*3), 100)
                self.assertEqual(graphs.output.shape, (shape[0], 16))
        self.assertEqual(len({id(st) for st in d.multi.values()}), len(SHAPES))


class ProgramTests(unittest.TestCase):
    @unittest.skipIf(LAYOUT.cards > 1, 'two cards send and receive')
    def test_a_card_alone_sends_nothing(self):
        d = build(self)
        for graphs in (d.graphs, *(d._graphs(*shape).graphs for shape in SHAPES)):
            g, = graphs
            self.assertTrue(all(fn is g.tt.generic_op and not desc.semaphores for fn, _, desc in g.ops))
            self.assertFalse([name for _, _, desc in g.ops for k in desc.kernels for name, _ in k.defines if 'FABRIC' in name])
            self.assertNotIn('v41_draft_wire', [name for name, _, _ in programs(g)])

    def test_what_shares_a_launch_has_cores_and_l1_of_its_own(self):
        d = build(self)
        shared = Counter()
        for q in (*d.graphs, *(q for shape in SHAPES[:3] for q in d._graphs(*shape).graphs)):
            for name, _, desc in programs(q):
                groups = {frozenset(cores(k)) for k in desc.kernels}
                self.assertEqual(sum(map(len, groups)), len(frozenset().union(*groups)), name)
                self.assertTrue(all(0 <= x < 11 and 0 <= y < 10 for group in groups for x, y in group), name)
                for group in groups:
                    ids = [i for cb in desc.cbs if group & cores(NS(core_ranges=cb.cores)) for i in cb.ids]
                    self.assertEqual(len(ids), len(set(ids)), name)
                self.assertLessEqual(sum(cb.size for cb in desc.cbs), weight_stream.EXPERT_CB_BYTES, name)
                if q in d.graphs and len(desc.kernels) > 3:
                    shared[q.card, name, len(groups)] += 1
        layers = len(MODEL.draft.layers)
        self.assertEqual(shared, {(HUB, 'v41_draft_markov_io', 2): 1} if LAYOUT.cards == 1 else {      # the core that chooses
            (HUB, 'v41_fpu_products_io', 3): 2*layers,            # the gates with the rows of the window, or with the hub's jobs
            (HUB, 'v41_draft_router_io', 3): layers,         # the router and its choice with the experts' input
            (HUB, 'v41_draft_inputs_io', 2): layers,     # the phases with Q_a
            (HUB, 'v41_expert_products_io', 2): layers,                # Down with the results of the leaf
            (LEAF, 'v41_weight_stream_io', 2): layers,                # Down of the shared expert with the leaf's jobs
            (LEAF, 'v41_expert_products_io', 2): layers,               # Down with the rows of the shared expert
            (HUB, 'v41_draft_markov_io', 3): 1, (LEAF, 'v41_draft_markov_io', 3): 1})     # both directions of the links

    def test_other_formats_are_refused(self):
        d = build(self)
        formats = dict(draft_graph.FORMATS)
        self.addCleanup(draft_graph.FORMATS.update, formats)
        draft_graph.FORMATS['attention'] = 8
        with self.assertRaisesRegex(ValueError, 'BFP4 matrices'):
            draft_graph.build(d, d.table)

    def test_l1_is_reserved_before_the_first_trace(self):
        from tests.test_v41_input_cast_mailbox import card, fake_tt
        middles = [0x2000, 0x3000][:LAYOUT.cards]
        dev = NS(tt=fake_tt()[0], cards=[card() for _ in middles], weights=[], expert_set=NS(mid=middles))
        draft_graph.reserve_l1(dev)
        self.assertEqual(dev.draft_l1, [(0x1f000, middle) for middle in middles])
        self.assertEqual(len(dev.weights), len(middles))
        dev.tt = fake_tt(traces=4096)[0]
        with self.assertRaisesRegex(ValueError, 'before the first trace'):
            draft_graph.reserve_l1(dev)


class HeadTests(unittest.TestCase):
    def test_columns(self):
        """Every core scans the same number of columns, and no core of a link scans."""
        self.assertEqual(sum(draft_head.STRIPES)*32, MODEL.vocab)
        d = build(self)
        self.assertEqual(d.output.shape, (1, draft_head.OUT_WORDS))
        first = 0
        for q in d.graphs:
            (_, defines, desc), = [p for p in programs(q) if p[0] == 'v41_draft_markov_io']
            width = d.split.columns[q.card]
            self.assertEqual([int(defines['SAMPLE_'+k]) for k in ('WIDTH', 'OFFSET', 'PARTS')], [width, first, width//draft_head.SPAN])
            self.assertEqual(width % draft_head.SPAN, 0)
            self.assertEqual(len(cores(desc.kernels[0])), width//draft_head.SPAN)
            self.assertEqual(cores(*desc.kernels[3:]), set(draft_head.SYNC_CORES[:LAYOUT.cards]))
            first += width

    def test_pinned_columns(self):
        d = build(self)
        self.assertEqual(len(set(d.split.head+d.split.markov)), 2*LAYOUT.cards)
        pinned = [(card, shape[0]) for card, shape in d.dev.owner.pinned]
        for blocks in (MODEL.hidden//256 | 1, MODEL.draft.markov_rank//256 | 1):
            for card, stripes in enumerate(draft_head.STRIPES):
                self.assertIn((card, stripes*blocks), pinned)


if __name__ == '__main__':
    unittest.main()
