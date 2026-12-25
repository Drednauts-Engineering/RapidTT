"""Single-user graph verification with real Executor cursors and a host-only step."""
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.link import HELLO, Link
from rapidtt.lookup import accepted, graph_greedy, propose
from rapidtt.run import generate
from rapidtt.v41.draft_tree import EOS
from rapidtt.v41.greedy import VOCAB
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import bare, drafts


class Peer(Link):
    def send(self, kind, *args):
        if kind != HELLO:
            raise AssertionError('only the device step may exchange predictions')
        self.dest = BytesIO()
        super().send(kind, *args)
        self.source = BytesIO(self.dest.getvalue())


class Plans:
    drafted = True

    def __init__(self):
        self.positions, self.histories, self.full = [], [], []
        self.transitions = {}

    def get(self, engine, key, build):
        n, predict = key[:2]
        if not predict or not 1 <= n <= engine.micro:
            raise AssertionError('expected one causal prediction group')
        return self

    def settle(self):
        pass

    def stage(self, engine, histories, positions, slots):
        self.positions.append(positions)
        self.histories.append(histories)

    def execute(self, engine, full):
        self.full.append(full)
        ids = [self.transitions.get(h[-1], h[-1]+1) for h in self.histories[-1]]
        engine.last_ids = ids
        if not full:
            return ids
        if engine.link.rank:
            logits = np.zeros((len(ids), VOCAB), np.float32)
            logits[np.arange(len(ids)), ids] = 1
            return logits


def engine(rank=1, micro=4, positions=512):
    return bare(Peer(rank, None, None), Plans(), positions=positions, micro=micro)


class GraphLookupTests(TestCase):
    def test_history_lookup_rollback_and_block_cost(self):
        e, s = engine(), Sequence()
        e.reserve([s])
        s.tokens = [0, 3, 4, 5]
        last, metrics = [3], {}
        clock = 0

        def charge(fn, cost):
            def call(*args):
                nonlocal clock
                clock += cost
                return fn(*args)
            return call

        # The history offers [4,5,3]. The third prediction corrects it to 6.
        with (patch('rapidtt.lookup.time.monotonic', lambda: clock),
              patch('rapidtt.lookup.propose', charge(propose, 1)),
              patch.object(e.plans, 'execute', charge(e.plans.execute, 2)),
              patch('rapidtt.lookup.accepted', charge(accepted, 3))):
            rows = graph_greedy(e, [s], last, 4, 3, (), metrics, False)
            costs = []
            for row, ids, logits, seconds in rows:
                self.assertEqual(row, [0])
                self.assertEqual(ids, [4+len(costs)])
                self.assertEqual(logits.shape, (1, VOCAB))
                self.assertEqual(logits.argmax(axis=1).tolist(), ids)
                if not costs:
                    self.assertEqual(last, [6])
                costs.append(dict(metrics, seconds=seconds))
        self.assertEqual(e.plans.positions, [[4, 5, 6, 7], [7]])
        self.assertEqual(e.plans.histories[-1], [[3, 4, 5, 6]])
        self.assertEqual(s.tokens, [0, 3, 4, 5, 3, 4, 5, 6])
        self.assertEqual(last, [7])
        self.assertEqual([m['block_offset'] for m in costs], [0, 1, 2, 0])
        self.assertEqual([m['seconds'] for m in costs], [2, 2, 2, 6])
        self.assertEqual([m['block_emitted'] for m in costs], [3, 3, 3, 1])
        self.assertEqual([m['proposed'] for m in costs], [3, 3, 3, 0])
        self.assertEqual([m['wire_bytes'] > 0 for m in costs], [True, False, False, True])
        self.assertEqual(sum(m['wire_bytes'] for m in costs), e.link.sent+e.link.received)
        for m in costs:
            self.assertEqual(m['block_seconds'], 6)
            self.assertEqual(m['emitted_by_row'], [m['block_emitted']])
            self.assertEqual(m['block_rows'], [0])
            self.assertEqual(m['per_row_tps'], m['block_emitted']/6)
            self.assertEqual(m['step_tps'], m['per_row_tps'])

    def test_first_mismatch_then_eos_both_ranks(self):
        for rank, ids_only in ((0, False), (0, True), (1, True)):
            with self.subTest(rank=rank, ids_only=ids_only):
                e, s, last = engine(rank, micro=3), Sequence(), [3]
                e.plans.transitions[5] = 1
                hint = [3, 8, 9, 10, 4, 5, 6, 7]
                out = list(graph_greedy(e, [s], last, 6, 127, hint, None, ids_only))
                self.assertEqual([(ids, logits) for _, ids, logits, _ in out],
                                 [([4], None), ([5], None), ([1], None)])
                self.assertEqual(e.plans.full, [not ids_only]*2)
                self.assertEqual(e.plans.positions, [[0, 1, 2], [1, 2, 3]])
                self.assertEqual(e.plans.histories[1][0], [3, 4])
                self.assertEqual(s.tokens, [3, 4, 5])
                self.assertEqual(last, [1])

    def test_microbatch_and_input_context_limits(self):
        for micro, context in ((1, 512), (32, 2048)):
            e, s = engine(micro=micro, positions=context), Sequence()
            e.reserve([s])
            s.tokens = [0]*(context-33)
            out = graph_greedy(e, [s], [3], 33, 127, range(3, 64), None, True)
            self.assertEqual([ids[0] for _, ids, _, _ in out], list(range(4, 37)))
            self.assertEqual(len(s.tokens), context)
            self.assertEqual(len(e.plans.positions[0]), micro)
            self.assertEqual(e.plans.positions[-1], [context-1])
            with self.assertRaises(ValueError):
                next(graph_greedy(e, [s], [36], 1, 3, (), None, True))

    def test_proposed_eos_does_not_stage_unused_rows(self):
        e, s = engine(), Sequence()
        e.plans.transitions[4] = 1
        out = graph_greedy(e, [s], [3], 4, 3, [3, 4, 1, 8], None, True)
        self.assertEqual([ids[0] for _, ids, _, _ in out], [4, 1])
        self.assertEqual(e.plans.positions, [[0, 1]])

    def test_missing_engram_aborts_before_emitting(self):
        e, s, last = engine(rank=0), Sequence(), [3]

        def stage(engine, histories, positions, slots):
            if [3, 8] in histories:
                raise FileNotFoundError('missing per_layer_token_embd.weight')

        e.plans.stage = stage
        with self.assertRaises(FileNotFoundError):
            next(graph_greedy(e, [s], last, 2, 1, [3, 8], None, True))
        self.assertTrue(e.failed and s.failed)
        self.assertEqual(s.tokens, [])
        self.assertEqual(last, [3])

    def test_bad_prediction_even_after_mismatch_aborts_block(self):
        e, s = engine(), Sequence()
        e.plans.transitions[8] = -1
        with self.assertRaises(FloatingPointError):
            next(graph_greedy(e, [s], [3], 2, 1, [3, 8], None, True))
        self.assertEqual(s.tokens, [])

    def test_draft_sees_only_committed_target_inputs(self):
        e, s = engine(micro=6), Sequence()
        drafts(e, dspark=True)
        # Inputs 3 -> 4 -> 5 -> ... -> 12. The draft tail
        # after 5 must never seed the next proposal, even in the same slot.
        calls = []
        def propose_from_target(position, token):
            calls.append((position, token, s.tokens.copy()))
            return [5, 109, 110, 111, 112] if position == 1 else [7, 8, 9, 10, 11]
        e.draft = SimpleNamespace(propose=propose_from_target, launch=lambda pos, token, **_: None)
        outputs = list(graph_greedy(e, [s], [3], 9, 5, (), None, True))
        self.assertEqual([row[1][0] for row in outputs], list(range(4, 13)))
        self.assertEqual(calls, [(1, 4, [3]), (3, 6, [3, 4, 5])])
        self.assertEqual(e.plans.positions, [[0], list(range(1, 7)), list(range(3, 9))])
        self.assertEqual(s.tokens, list(range(3, 12)))

    def test_neural_tail_and_false_draft_eos_both_ranks(self):
        wire = BytesIO()
        for rank in (1, 0):
            e, s, metrics = engine(rank, micro=8, positions=LONG_CONTEXT), Sequence(), {}
            drafts(e, dspark=True, cold=True)
            # Replay only staging frames. Proposals come from each local hub.
            # Link.recv checks the step, kind, tag and width of every frame.
            if rank:
                e.link = Link(rank, None, wire)
                send = e.link.send
                def transmit(kind, *args):
                    start = wire.tell()
                    send(kind, *args)
                    if kind == HELLO:
                        e.link.source = BytesIO(wire.getvalue()[start:])
                e.link.send = transmit
            else:
                wire.seek(0)
                e.link = Link(rank, wire, BytesIO())
            e.link.tt, e.draft = Mock(), Mock() if rank else None
            e.reserve([s])
            a = LONG_CONTEXT-10
            s.tokens = [0]*(a-1) + [3]
            last = [4]
            proposals = [[5, 99, 99, 99, 99], [7, 1, 99, 99, 99], [99]*5]
            if rank:
                e.draft.propose.side_effect = proposals
            else:
                e.draft_words = Mock()
                e.draft_words.read.side_effect = [np.asarray([row], '<i4') for row in proposals]
            e.plans.transitions[12] = 1  # Stop before exhausting the B1 tail.
            blocks, output = [], []
            for _, ids, logits, _ in graph_greedy(e, [s], last, 10, 5, (), metrics, False):
                output.extend(ids)
                if rank:
                    self.assertEqual(logits.argmax(axis=1).tolist(), ids)
                else:
                    self.assertIsNone(logits)
                if not metrics['block_offset']:
                    blocks.append((metrics['proposed'], metrics['block_emitted']))
            self.assertEqual(output, list(range(5, 13))+[1])
            self.assertEqual(blocks, [(5, 2), (0, 1), (0, 1), (5, 1)] + [(0, 1)]*4)
            self.assertEqual(s.tokens[a-1:], list(range(3, 13)))
            self.assertEqual((len(s.tokens), last), (LONG_CONTEXT-1, [1]))
            self.assertEqual(e.plans.positions[-5:], [list(range(a+4, a+10))] + [[i] for i in range(a+5, a+9)])
            self.assertNotIn(1, (h[-1] for group in e.plans.histories for h in group))
            e.link.tt.distributed_context_barrier.assert_called_once_with()
            if rank:
                self.assertEqual([c.args for c in e.draft.propose.call_args_list], [(a, 4), (a+2, 6), (a+4, 8)])
            else:
                self.assertEqual(e.draft_words.read.call_count, 3)
                self.assertEqual(wire.read(), b'')

    def test_neural_short_budget_or_micro_never_enters_proposal(self):
        for micro, count in ((8, 5), (4, 7)):
            e, s = engine(micro=micro), Sequence()
            drafts(e, dspark=True)
            e.reserve([s])
            s.tokens = [0]*(e.slot_positions-count)
            e.draft_proposal = Mock(side_effect=AssertionError('incomplete verifier block'))
            rows = graph_greedy(e, [s], [3], count, 5, (), None, True)
            self.assertEqual([ids[0] for _, ids, _, _ in rows], list(range(4, 4+count)))
            self.assertEqual(e.plans.positions, [[p] for p in range(e.slot_positions-count, e.slot_positions)])
            self.assertEqual(len(s.tokens), e.slot_positions)

    def test_long_draft_reject_then_reuse_and_final_prediction(self):
        e, s = engine(micro=8, positions=LONG_CONTEXT), Sequence()
        drafts(e, dspark=True, cold=True)
        e.link.tt = Mock()
        e.reserve([s])
        s.tokens = [0]*(LONG_CONTEXT-8)
        blocks, metrics = [], {}
        e.draft = Mock()
        e.draft.propose.side_effect = [[4, 100, 101, 102, 103], [6, 7, 8, 9, 10]]
        output = []
        with patch('rapidtt.lookup.propose', side_effect=AssertionError('no suffix lookup')):
            for _, ids, logits, _ in graph_greedy(e, [s], [3], 8, 5, (), metrics, False):
                output.extend(ids)
                self.assertEqual(logits.argmax(axis=1).tolist(), ids)
                if not metrics['block_offset']:
                    blocks.append((metrics['proposed'], metrics['block_emitted']))
        self.assertEqual(output, list(range(4, 12)))
        self.assertEqual(s.tokens[-8:], list(range(3, 11)))
        self.assertEqual(len(s.tokens), LONG_CONTEXT)
        self.assertEqual(e.input_rows, 12)
        self.assertEqual(blocks, [(5, 2), (5, 6)])
        self.assertEqual([c.args for c in e.draft.propose.call_args_list],
                         [(LONG_CONTEXT-8, 3), (LONG_CONTEXT-6, 5)])
        self.assertEqual(e.plans.positions[-1], list(range(LONG_CONTEXT-6, LONG_CONTEXT)))
        e.link.tt.distributed_context_barrier.assert_called_once_with()
        self.assertEqual(e.link.step, 2)

    def test_draft_peer_and_first_call_failure(self):
        for rank in (0, 1):
            e = engine(rank=rank, micro=8, positions=LONG_CONTEXT)
            drafts(e, dspark=True, cold=True)
            e.draft, e.link = Mock(), Mock(rank=rank)
            if not rank:
                e.draft_words = Mock()
                e.draft_words.read.return_value = np.full((1, 5), -1, '<i4')
            e.draft.propose.side_effect = RuntimeError('draft failed')
            self.assertEqual(e.draft_proposal(0, 3, 2), [])
            self.assertEqual(e.draft_proposal(2, 3, 0), [])
            e.link.tt.distributed_context_barrier.assert_not_called()
            with self.assertRaises(RuntimeError if rank else FloatingPointError):
                e.draft_proposal(2, 3, 2)
            e.link.tt.distributed_context_barrier.assert_called_once_with()
            e.link.send.assert_not_called()
            e.link.recv.assert_not_called()
            if not rank:
                e.draft.propose.assert_not_called()

    def test_the_proposals_that_a_step_has_rows_for(self):
        """Those that are most likely right, by the scores in the pages that both hosts have, whoever they are of. Never one without the one before it, and none from an EOS on. Behind five
        rows each has to be worth its own. Far into a text two people have four rows each."""
        sure, unsure, none, far = 20., .1, float('nan'), 1 << 16
        self.enterContext(patch('rapidtt.v41.draft_tree.WORTH', .2))        # as on four cards
        for depth, room, margins, eos, want, *at in (
                (2, 4, [[sure, sure], [sure, unsure], [unsure, sure], [sure, sure]], None, [2, 1, 0, 1]),
                (2, 5, [[sure, sure], [sure, unsure], [unsure, sure], [sure, sure]], None, [2, 1, 0, 2]),
                (1, 3, [[unsure], [sure], [3.], [sure], [1.]], None, [0, 1, 1, 1, 0]),
                (4, 6, [[sure]*4, [unsure]*4], None, [4, 1]),
                (4, 6, [[sure]*4, [unsure]*4], None, [3, 3], far),
                (4, 6, [[sure]*4, [unsure]*4], (1, 0), [3, 0], far),
                (2, 5, [[unsure]*2]*3, None, [1, 1, 1]),
                (2, 4, [[sure, sure], [sure, sure], [sure, sure], [unsure, unsure]], (0, 1), [1, 2, 1, 0]),
                (2, 4, [[sure, sure], [sure, sure], [unsure, unsure], [unsure, unsure]], (0, 0), [0, 2, 1, 1]),
                (1, 2, [[none], [unsure], [sure]], None, [1, 0, 1])):
            with self.subTest(depth=depth, room=room, margins=margins):
                e, k = engine(rank=0, micro=len(margins)+room), len(margins)
                drafts(e, dspark=True)
                pages = np.zeros((k, 16), '<i4')
                pages[:, :depth] = ids = 100+np.arange(k*depth).reshape(k, depth)
                pages[:, 5:5+2*depth:2].view('<f4')[:] = np.array(margins)-7
                pages[:, 6:6+2*depth:2].view('<f4')[:] = -7
                if eos:
                    pages[eos] = ids[eos] = EOS
                e.draft_words = Mock()
                e.draft_words.read.return_value = pages
                self.assertEqual(e.draft_multi([(i, *(at or [1]), 42) for i in range(k)], depth), [row[:n].tolist() for row, n in zip(ids, want)])
                e.draft_words.read.assert_called_once_with(k, depth)
        e.draft_words.read.return_value = np.full((3, 16), -1, '<i4')
        with self.assertRaisesRegex(FloatingPointError, 'invalid multi-slot'):
            e.draft_multi([(i, 1, 42) for i in range(3)], 1)

    def test_generate_defaults_to_dspark_on_bos_and_retires_each_request(self):
        e = engine(micro=8, positions=LONG_CONTEXT)
        drafts(e, dspark=True)
        e.draft = Mock()
        e.draft.propose.return_value = [5, 6, 7, 8, 9]
        send = e.link.send
        e.link.send = lambda kind, *args: send(kind, *args) if kind == HELLO else None
        with (patch.object(e.link, 'hello') as hello,
              patch('rapidtt.lookup.propose', side_effect=AssertionError('no lookup'))):
            for count in (7, 1):
                stream = list(generate(e, [[3]], count, ids_only=True))
                self.assertEqual([tokens[0] for _, tokens, _, _ in stream], list(range(4, 4+count)))
                self.assertFalse(e.slots)
                self.assertEqual(hello.call_args.args[-2:], (5, ()))
            self.assertEqual(e.plans.positions, [[0], list(range(1, 7)), [0]])
            e.draft.propose.assert_called_once_with(1, 4)
            with self.assertRaises(ValueError):
                list(generate(e, [[3]], 2, hint=[4], ids_only=True))
            with self.assertRaises(ValueError):
                list(generate(e, [[3]], 2, lookahead=6, ids_only=True))

    def test_bad_inputs_never_reach_the_graph(self):
        e, s = engine(), Sequence()
        for seqs, last, hint in (([s, Sequence()], [3, 4], ()), ([s], [-1], ()),
                                 ([s], [3], [3, VOCAB])):
            with self.assertRaises(ValueError):
                next(graph_greedy(e, seqs, last, 2, 1, hint, None, True))
        self.assertEqual(e.plans.positions, [])
