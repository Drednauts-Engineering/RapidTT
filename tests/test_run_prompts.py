"""Greedy native graph scheduling with real Executor cursors and a CPU plan."""
from unittest import TestCase
from unittest.mock import Mock, patch

from rapidtt import run
from rapidtt.run import generate
from rapidtt.v41.greedy import VOCAB
from tests.fake_engine import drafts, no_cards
from tests.test_lookup import Plans, engine


class PromptPlans(Plans):
    def get(self, engine, key, build):
        self.predict = key[1]
        return self

    def execute(self, engine, full):
        if self.predict:
            return super().execute(engine, full)
        engine.last_ids = []


def native(rank=1, micro=4, positions=2048):
    e = engine(rank, micro, positions)
    e.engram, e.plans = None, PromptPlans()
    e.link.hello = Mock()  # The loopback peer echoes only the per-step signatures.
    return e


class PrefillTailTests(TestCase):
    def test_default_session_uses_only_real_prompt_rows(self):
        for n, groups in ((43, [8, 7, 7, 7, 7, 7]), (46, [8, 8, 8, 8, 7, 7]),
                          (47, [8, 8, 8, 8, 8, 7]), (49, [8]*6+[1]), (13, [8, 5])):
            for rank in (0, 1):
                with self.subTest(n=n, rank=rank):
                    e, metrics = native(rank, 8), {}
                    prefetched = []
                    e.prefetch = lambda _, a, b: prefetched.extend(range(a, b))
                    out = list(generate(e, [list(range(n))], 2, chunk=16, metrics=metrics,
                                        ids_only=True, reuse_prefill=True))
                    self.assertEqual([r[1] for r in out], [[n], [n+1]])
                    self.assertEqual(list(map(len, e.plans.positions)), groups+[1])
                    self.assertEqual([p for g in e.plans.positions for p in g], list(range(n+1)))
                    self.assertEqual(e.plans.histories[-1], [[n-3, n-2, n-1, n]])
                    self.assertEqual(metrics['prefill_tokens'], n-groups[-1])
                    self.assertEqual(prefetched, list(range(prefetched[0], n)))
                    self.assertEqual(e.plans.full, [False, False])
                    self.assertFalse(e.slots)

    def test_lookup_keeps_its_seed_and_plain_logits_do_not_expand(self):
        for neural, balanced, groups in ((True, True, [7]*6+[1]), (True, False, [8]*5+[2, 1]),
                                         (False, True, [8]*5+[3])):
            e = native(micro=8)
            drafts(e, dspark=neural)
            e.draft = Mock()
            out, = generate(e, [list(range(43))], 1, chunk=16, reuse_prefill=balanced)
            self.assertEqual(out[1], [43])
            self.assertEqual(out[2].shape, (1, VOCAB))
            self.assertEqual(list(map(len, e.plans.positions)), groups)
            self.assertEqual(e.link.hello.call_args.args[3], 0 if neural and balanced else 16)
            self.assertEqual(e.plans.full, [True])
            e.draft.propose.assert_not_called()

    def test_an_explicit_chunk_even_at_its_default_disables_balancing(self):
        for flags, chunk in (([], 16), (['--chunk', '16'], 16), (['--chunk', '5'], 5)):
            with (self.subTest(flags=flags), no_cards('--rank', '1', '--session', '--graph', *flags),
                  patch('rapidtt.run.session', return_value=[([[0]], 1)]),
                  patch('rapidtt.run.generate', return_value=()) as steps):
                run.main()
                self.assertEqual(steps.call_args.kwargs['reuse_prefill'], not flags)
                self.assertEqual(steps.call_args.args[3], chunk)

    def test_only_last_prediction_is_emitted_on_both_ranks(self):
        for rank, ids_only in ((0, False), (1, False), (0, True), (1, True)):
            with self.subTest(rank=rank, ids_only=ids_only):
                e, metrics = native(rank), {}
                # BOS predicts EOS in the fixture. Only the last row can stop generation.
                out = generate(e, [[0, 9, 10]], 2, chunk=4, metrics=metrics, ids_only=ids_only)
                wire = 0
                for token in (11, 12):
                    active, ids, logits, _ = next(out)
                    self.assertEqual((active, ids), ([0], [token]))
                    if rank and not ids_only:
                        self.assertEqual(logits.shape, (1, VOCAB))
                        self.assertEqual(logits[0, token], 1)
                    else:
                        self.assertIsNone(logits)
                    wire += metrics['wire_bytes']
                self.assertEqual(e.plans.positions, [[0, 1, 2], [3]])
                self.assertEqual(e.plans.histories[-1], [[0, 9, 10, 11]])
                self.assertEqual(e.plans.full, [not ids_only]*2)
                self.assertEqual(wire, e.link.sent+e.link.received)
                self.assertEqual(metrics['prefill_tokens'], 0)
                self.assertIsNone(metrics['prefill_tps'])
                self.assertEqual(list(out), [])
                self.assertFalse(e.slots)

    def test_nested_chunk_and_micro_tail_cost_is_counted_once(self):
        e, metrics = native(micro=4, positions=12), {}
        prompt = list(range(12))
        # Each submitted step costs one tick, including the shared last group.
        with patch('rapidtt.run.time.monotonic', lambda: e.link.step):
            row, = generate(e, [prompt], 1, chunk=6, metrics=metrics, ids_only=True)
        self.assertEqual(row[:3], ([0], [12], None))
        self.assertEqual(e.plans.positions, [list(range(4)), [4, 5], list(range(6, 10)), [10, 11]])
        self.assertEqual(e.input_rows, len(prompt))
        self.assertEqual((metrics['prefill_tokens'], metrics['prefill_seconds'], row[3]), (10, 3, 1))
        self.assertEqual(metrics['prefill_seconds']+row[3], e.link.step)
        with self.assertRaises(ValueError):
            next(generate(e, [prompt], 2, chunk=6, ids_only=True))

    def test_full_groups_and_bos_keep_separate_decode(self):
        for micro, chunk, prompt in ((4, 4, [0]), (4, 2, [0, 2, 3]), (2, 4, [0, 2, 3])):
            with self.subTest(micro=micro, chunk=chunk, prompt=prompt):
                e = native(micro=micro)
                list(generate(e, [prompt], 1, chunk=chunk, ids_only=True))
                self.assertEqual(e.plans.positions[-1], [len(prompt)-1])
        e = native()
        list(generate(e, [[0, 2, 3]], 1, chunk=4, lookahead=1, ids_only=True))
        self.assertEqual(e.plans.positions, [[0, 1], [2]])
        with self.assertRaisesRegex(ValueError, 'one sequence'):
            next(generate(native(), [[0, 2], [3, 4]], 1, chunk=4, ids_only=True))

    def test_eos_and_consumer_close_retire_the_shared_slot(self):
        for eos in (True, False):
            e = native()
            e.plans.transitions[4] = 1 if eos else 5
            out = generate(e, [[0, 4]], 3, chunk=2, ids_only=True)
            self.assertEqual(next(out)[1], [1 if eos else 5])
            live, = e.slots
            if eos:
                self.assertEqual(list(out), [])
            else:
                out.close()
            self.assertEqual(live.tokens, [0, 4])
            self.assertFalse(e.slots)

    def test_invalid_inputs_and_failed_shared_step_do_not_emit(self):
        for prompt in ([0, -1, 4], [0, 4, VOCAB]):
            e = native()
            with self.assertRaises(ValueError):
                next(generate(e, [prompt], 1, chunk=4, ids_only=True))
            self.assertEqual(e.plans.positions, [])
        e = native()
        e.plans.transitions[2] = -1
        with self.assertRaises(FloatingPointError):
            next(generate(e, [[0, 2, 3]], 1, chunk=4, ids_only=True))
        self.assertFalse(e.slots)
        e = native()
        with patch.object(e.plans, 'stage', side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                next(generate(e, [[0, 2, 3]], 1, chunk=4, ids_only=True))
        self.assertTrue(e.failed)
        self.assertFalse(e.slots)
