"""Where the gates of the residual streams are computed: on the owner of the layer with 4 to 8 rows, else on its peer."""
from unittest import TestCase
from unittest.mock import patch

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import hyper_order
from rapidtt.v41.direct_wire import BESIDE
from rapidtt.v41.executor import Group
from tests import v41_draft
from tests.v41_graph import Census, engine
from tests.v41_transfers import CARD, KIND, PIECE, PIECES, sends, waits


class NearTests(TestCase):
    def setUp(self):
        for module in ('executor', 'draft'):
            self.enterContext(patch(f'rapidtt.v41.{module}.Graph', Census))

    def test_pending_work_is_group_local(self):
        e = engine(1)
        a, b = Group(e, 6, []), Group(e, 6, [])
        with self.assertRaisesRegex(ValueError, 'layer owner'):
            hyper_order.launch(a, 'blk.0.')
        a.g.layer = a.peer.layer = 20
        b.g.layer = b.peer.layer = 21
        hyper_order.launch(a, 'blk.20.')
        hyper_order.begin_ffn(b, 'blk.21.')
        self.assertFalse(a.g.order or b.g.order)
        hyper_order.join(a)
        hyper_order.end_ffn(b)
        self.assertIsNot(a.gates, b.gates)
        self.assertIsNot(a.h, b.h)
        for group, key in ((a, 'blk.20.hc_attn_'), (b, 'blk.21.hc_ffn_')):
            (_, (h, fn, _, scale, base, gates), _), = group.g.ops
            self.assertIs(fn, group.g.weights['vec_mfpu', key+'fn.weight'])
            self.assertIs(scale, group.g.weights[key+'scale.weight'])
            self.assertIs(base, group.g.weights[key+'base.weight'])
            self.assertIs(h, group.h)
            self.assertIs(gates, group.gates)
        a.h.buffer_page_size = lambda: 2048
        with self.assertRaisesRegex(ValueError, 'invalid local edge'):
            hyper_order.launch(a, 'blk.20.')
        hyper_order.launch(b, 'blk.21.')
        b.gates.buffer_page_size = lambda: 64
        with self.assertRaisesRegex(ValueError, 'invalid local gate return'):
            hyper_order.join(b)

    def test_few_rows_send_state_and_gates(self):
        for batch in (1, 2, 3):
            with self.subTest(batch=batch):
                e = engine(1)
                group = Group(e, batch, [])
                g, p = group.g, group.peer
                g.layer = p.layer = 20
                hyper_order.launch(group, 'blk.20.')
                hyper_order.join(group)
                (side, args), = sends(g.ops[0][2])
                self.assertEqual((side, args[CARD], args[PIECES]), (BESIDE, LEAF, 40*batch))
                self.assertEqual(list(waits(p.ops[0][2])), [args[KIND]])
                (side, args), = sends(p.ops[-1][2])
                self.assertEqual((side, args[CARD], args[PIECE], args[PIECES]), (BESIDE, HUB, 128, batch))
                self.assertEqual(list(waits(g.ops[-1][2])), [args[KIND]])
                self.assertIs(g.ops[-1][1][-1], group.gates)

    def test_the_draft_has_weights_and_buffers_of_its_own(self):
        e = v41_draft.attach(engine(LAYOUT.draft_rank))
        group = Group(e, 6, [])
        for layer in MODEL.draft.taps:
            group.begin_layer(layer)
            group.distribute(1)
            group.experts()
            group.finish_layer(1)
        group.head(True)
        g, taps = group.g, group.features
        self.assertIs(taps.order, g.order)
        self.assertIs(taps.ctrl, g.ctrl)
        self.assertIsNot(taps.weights, g.weights)
        self.assertFalse(set(taps.locals) & set(g.locals))
        for i in range(len(MODEL.draft.layers)):
            self.assertIs(taps.pages[f'draft.kv.{i}'], e.draft.storage.pages[0][f'draft.kv.{i}'])
