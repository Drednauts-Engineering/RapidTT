"""draft_graph.reservation is set by hand. Here the same bytes are counted from the shapes of the model and the formats of the
draft's weights, so that a change of either is noticed."""
import unittest
from unittest.mock import patch

from rapidtt.spec import HUB, LAYOUT, MODEL, PRECISION, kernels
from rapidtt.v41 import draft_experts, draft_head, draft_graph
from rapidtt.v41.draft_formats import FORMATS
from tests import v41_draft
from tests.fake_engine import budget


def size(n, k, part):
    """Bytes of an [n, k] matrix in the format of this part."""
    return v41_draft.pages(n, k, FORMATS[part]).nbytes


def pinned():
    """Bytes of the weights and constants of the graphs, for each card."""
    m, d = MODEL, MODEL.draft
    a, moe, layers = d.layers[0].mixer, d.layers[0].ffn, len(d.layers)
    out = a.out_groups*a.out_rank
    expert = 2*size(moe.inner, m.hidden, 'experts') + size(m.hidden, moe.inner, 'experts')
    # Each card: half of Q_b, O_a and O_b, or both halves; the attention sinks; its slices of the head and of the Markov head;
    # the Markov embedding and a Hadamard tile (BF16).
    half = (size(a.heads*a.head_dim//2, a.q_rank, 'attention') + size(out//2, a.heads//a.out_groups*a.head_dim, 'attention')
            + size(m.hidden//2, out, 'attention'))
    cards = [layers*(2//LAYOUT.cards*half + 4*a.heads) + size(32*stripes, m.hidden, 'head') + size(32*stripes, d.markov_rank, 'head')
             + 2*m.vocab*d.markov_rank + 2*32*32 for stripes in draft_head.STRIPES]
    # The hub: Q_a with KV and the other experts; for the target's graphs the KV of the windows and main_proj.
    hub = layers*(size(a.q_rank+a.kv_dim, m.hidden, 'attention') + (moe.experts-draft_experts.LEAF_EXPERTS)*expert)
    hub += size(layers*a.kv_dim, m.hidden, 'seed') + len(d.taps)*size(m.hidden, m.hidden, 'main')
    # Two HC projections in BF16. FP32: a scale and a base of each, the router with its bias, three norms; the norms of
    # main_proj and of the head.
    hub += 2*layers*2*m.hc.gates*m.streams_dim
    hub += 4*layers*(2*(16+32) + moe.experts*(m.hidden+1) + 2*m.hidden + a.kv_dim)
    hub += 4*2*m.hidden
    # The two staged rows of the embedding (BF16). In the L1 of every core a mailbox line, and what the HC products use, which a target lends.
    cards[HUB] += hub + 2*2*m.hidden + 110*(64+8384)
    # The last card: the shared expert, and as a leaf its experts.
    cards[-1] += layers*(2*size(moe.inner, m.hidden, 'shared') + size(m.hidden, moe.inner, 'shared') + draft_experts.LEAF_EXPERTS*expert)
    return cards


class ReservationTest(unittest.TestCase):
    def test_what_the_graphs_pin(self):
        # Those of two cards as in the log of the engine
        self.assertEqual(pinned(), [5257337728] if LAYOUT.cards == 1 else [2971032448, 2352499456])
        self.assertEqual(v41_draft.build(self).dev.bytes, pinned())

    @unittest.skipUnless(LAYOUT.shards == 4, 'the leaf projects only on four cards')
    def test_shared_head_and_leaf_taps(self):
        d = v41_draft.build(self, shared=True)
        want = [n - moved for n, moved in zip(pinned(), draft_head.moved(), strict=True)]
        want[1] += len(MODEL.draft.taps)*size(MODEL.hidden, MODEL.hidden, 'main') + MODEL.hidden*4
        self.assertEqual(d.dev.bytes, want)
        for tap in MODEL.draft.taps:
            self.assertIn((1, f'main.{tap}'), d.dev.addresses)
        self.assertLessEqual(want[1] + 60*(1 << 20), draft_graph.reservation(LAYOUT.draft_rank)[1])

    def test_what_is_left_for_graph_buffers(self):
        self.assertEqual([r-p for r, p in zip(draft_graph.reservation(), pinned(), strict=True)],
                         [262366336] if LAYOUT.cards == 1 else [233415808, 63419648])

    def test_the_experts_of_the_target_leave_it_free(self):
        try:
            kernels.check(MODEL, LAYOUT, PRECISION)
        except ValueError as exc:
            self.skipTest(f'the target does not run on {LAYOUT.name}: {exc}')
        for rank in range(LAYOUT.ranks):
            with patch('rapidtt.v41.draft_graph.reserve_l1'):
                alone, drafts = (budget('--rank', str(rank), *more) for more in ((), ('--dspark',)))
            with self.subTest(rank=rank):
                self.assertEqual([b-a for a, b in zip(alone, drafts)],
                                 list(draft_graph.reservation(rank)))


if __name__ == '__main__':
    unittest.main()
