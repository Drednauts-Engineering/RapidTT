"""Causal lookup on the production driver and Executor, with host-only predictions."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rapidtt.lookup import Copies, graph_greedy
from rapidtt.run import generate
from rapidtt.v41.executor import Group, controls
from rapidtt.v41.graph import Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.reference_model import Sequence
from tests import test_v41_weight_stream
from tests.test_lookup import engine
from tests.test_v41_compressor_inputs import Plan


class CopiesTests(TestCase):
    def slow(self, text, last, limit):
        """The same by looking everywhere: the longest run, and of equally long ones the newest."""
        whole, best, place = [*text, last], 0, 0
        for end in range(len(text), 0, -1):
            n = 0
            while n < min(end, Copies.MOST) and text[end-1-n] == whole[-1-n]:
                n += 1
            if n > best:
                best, place = n, end
        if best < Copies.LEAST:
            return [], 0
        for i in range(limit):                                          # behind the end of the text its own words go on
            whole.append(whole[place+i])
        return whole[len(text)+1:], best

    def test_as_the_slow_search(self):
        """The text comes in pieces of any size, short ones by tokens and long ones at once."""
        rng = np.random.default_rng(1225)
        for case in range(60):
            text = rng.integers(0, 50, rng.integers(5, 900)).tolist()
            for _ in range(rng.integers(4)):
                at = int(rng.integers(len(text)))
                text += text[at:at+int(rng.integers(1, 300))]
            pieces, whole, at = Copies(), Copies(), 0
            whole.add(text)
            while at < len(text):
                n = int(rng.choice([1, 2, 7, 8, 9, 300, 700]))
                pieces.add(text[at:at+n])
                at += n
            self.assertEqual((pieces.before, pieces.newest, pieces.number), (whole.before, whole.newest, whole.number))
            for last in int(rng.integers(50)), text[int(rng.integers(len(text)))]:
                with self.subTest(case=case, last=last):
                    self.assertEqual(pieces.propose(last, 9), self.slow(text, last, 9))

    def test_a_file_again(self):
        """Who writes a text again gets it, seven tokens at a time, from the ninth token on. A changed word costs eight tokens."""
        file = np.random.default_rng(7).integers(0, 9000, 200).tolist()
        answer, copies, said = [*file[:100], 9999, *file[101:]], Copies(), []
        copies.add([*range(20000, 20500), *file, 30000])
        for i, token in enumerate(answer[:-7]):
            drafts, same = copies.propose(token, 7)
            said.append(drafts == file[i+1:i+8])
            self.assertEqual(len(drafts), 7 if same else 0)
            copies.add([token])
        self.assertEqual([i for i, right in enumerate(said) if not right], [*range(7), *range(100, 108)])

    def test_other_texts(self):
        """Nothing goes on from one text to the next, but what the others say is there to be copied."""
        a, b = (list(range(k, k+30)) for k in (100, 200))
        copies = Copies([a, b])
        copies.add([1, 2, 3, *a[:9]])
        self.assertEqual(copies.propose(a[9], 5), (a[10:15], 10))
        copies.add(a[9:28])
        self.assertEqual(copies.propose(a[28], 5), ([a[29]], 29))
        self.assertEqual(Copies().propose(5, 7), ([], 0))


class PrefixLookupTests(TestCase):
    def test_distant_prefix_at_context_end(self):
        e, s = engine(micro=8, positions=LONG_CONTEXT), Sequence()
        e.reserve([s])
        # The only matching continuation is at the start of a nearly full slot.
        s.tokens = list(range(2, 28)) + [500]*(LONG_CONTEXT-26-2-16) + [9, 10]
        # Capture the controls of rank 1 at each submitted width.
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        dev = SimpleNamespace(tt=tt, cards=[card, card])
        e.storage = Storage(dev, e.link.rank, 1)
        e.storage.context = e.context
        e.edges = e.engram = e.draft = e.coverage = None
        rows, stage = [], e.plans.stage

        def capture(model, histories, positions, slots):
            with patch('rapidtt.v41.executor.Graph', Plan):
                group = Group(model, len(positions), [])
            hold = []
            group.stage(model, histories, positions, slots, hold)
            rows.append(hold[0])
            stage(model, histories, positions, slots)

        e.plans.stage = capture
        metrics, blocks, ids = {}, [], []
        for _, tokens, logits, _ in graph_greedy(e, [s], [11], 16, 7, (), metrics, True):
            ids.extend(tokens)
            self.assertIsNone(logits)
            if not metrics['block_offset']:
                blocks.append((metrics['proposed'], metrics['block_emitted']))
        self.assertEqual(ids, list(range(12, 28)))
        self.assertEqual(blocks, [(7, 8), (7, 8)])
        self.assertEqual((e.input_rows, len(s.tokens)), (16, LONG_CONTEXT))
        self.assertEqual(s.tokens[-16:], list(range(11, 27)))
        self.assertEqual(len(rows), 2)
        for i, ctrl in enumerate(rows):
            start = LONG_CONTEXT - 16 + 8*i
            self.assertEqual(ctrl[:, 0].tolist(), list(range(start, start+8)))
            self.assertEqual(ctrl[:, 1].tolist(), [0]*8)
            self.assertEqual([r.visible for r in plan(20, 8).rows(ctrl)],
                             list(range(start+1, start+9)))

    def test_generated_repeats_without_hint_and_fresh_request(self):
        e = engine(micro=8)
        e.plans.transitions[14] = 11
        # One input token. Every repeat here comes from this request's own output.
        with patch.object(e.link, 'hello'):
            serial = list(generate(e, [[11]], 20))
            e.plans.positions.clear()
            actual = list(generate(e, [[11]], 20, lookahead=7))
            self.assertEqual([len(p) for p in e.plans.positions], [1, 1, 1, 1, 5, 8, 3])
            for expected, observed in zip(serial, actual, strict=True):
                self.assertEqual(expected[:2], observed[:2])
                np.testing.assert_array_equal(expected[2], observed[2])
            self.assertFalse(e.slots)
            e.plans.positions.clear()
            out = list(generate(e, [[11]], 4, lookahead=7, ids_only=True))
            self.assertEqual([(ids, logits) for _, ids, logits, _ in out],
                             [([t], None) for t in (12, 13, 14, 11)])
            self.assertEqual(e.plans.positions, [[0], [1], [2], [3]])

    def test_longer_hint_match_avoids_ambiguous_short_suffix(self):
        e, s = engine(micro=8), Sequence()
        e.reserve([s])
        s.tokens = list(range(2, 18))
        hint = list(range(2, 27)) + list(range(3, 19)) + list(range(500, 507))
        out = list(graph_greedy(e, [s], [18], 8, 7, hint, None, True))
        self.assertEqual([ids[0] for _, ids, _, _ in out], list(range(19, 27)))
        self.assertEqual(e.plans.positions, [list(range(16, 24))])

    def test_reject_distant_tail_and_resume_at_pair_carry(self):
        e, s = engine(micro=8, positions=LONG_CONTEXT), Sequence()
        e.reserve([s])
        s.tokens = [2, 3, 4, 5, 6, 7, 100, 9] + [500]*9991 + [2, 3]
        start = len(s.tokens)
        e.plans.transitions[5] = 100
        out = list(graph_greedy(e, [s], [4], 7, 7, (), None, False))
        self.assertEqual([ids[0] for _, ids, _, _ in out], [5, 100, 101, 102, 103, 104, 105])
        for _, ids, logits, _ in out:
            self.assertEqual(logits.argmax(axis=1).tolist(), ids)
        # The rejected tail also contains 100. It must not become a recent match.
        first, *rest = e.plans.positions
        self.assertEqual(first, list(range(start, start+7)))
        self.assertEqual(rest, [[p] for p in range(start+2, start+7)])
        self.assertEqual(e.plans.histories[1], [[3, 4, 5, 100]])
        self.assertEqual(s.tokens[start:], [4, 5, 100, 101, 102, 103, 104])
        before = plan(2, 7).rows(controls(first, [0]*7, e.context))
        after = plan(2, 1).rows(controls(rest[0], [0], e.context))
        self.assertIsNotNone(before[1].write_partial)
        self.assertEqual(after[0].read_partial, before[1].write_partial)
