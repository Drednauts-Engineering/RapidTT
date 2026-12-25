"""Blocks with proposals of a draft model (lookup.graph_greedy): whatever it proposes, the tokens are those of plain greedy decoding.

The verifier is the stand-in of tests/test_lookup.py, whose next token is a function of the last one, and the draft model a
script."""
import random
import unittest
from unittest.mock import Mock, patch

from rapidtt.lookup import graph_greedy
from rapidtt.v41.greedy import VOCAB
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import drafts
from tests.test_lookup import Peer, engine


class Drafter:
    """Its block i has ns[i % len(ns)] right proposals, then wrong ones."""
    def __init__(self, ns, transitions):
        self.ns, self.transitions, self.calls = list(ns), transitions, []

    def __call__(self, pos, token, limit=5):
        right = self.ns[len(self.calls) % len(self.ns)]
        self.calls.append((pos, token))
        out = []
        for k in range(limit):
            token = self.transitions.get(token, token+1)
            out.append(token if k < right else 2+(token+500) % (VOCAB-3))
        return out


class Noisy:
    """Each proposal is right with probability p, and any token otherwise."""
    def __init__(self, p, transitions, tokens, seed):
        self.p, self.transitions, self.tokens, self.rng = p, transitions, tokens, random.Random(seed)

    def __call__(self, pos, token, limit=5):
        out = []
        for _ in range(limit):
            token = self.transitions.get(token, token+1)
            out.append(token if self.rng.random() < self.p else self.rng.choice(self.tokens))
        return out


def run(drafter, transitions, *, count, prompt=(0,), last=3):
    """One request: its tokens, the rows of every step and what was drafted ahead."""
    e, s = engine(micro=8, positions=LONG_CONTEXT), Sequence()
    drafts(e, dspark=True)
    e.reserve([s])
    s.tokens = list(prompt)
    e.plans.transitions.update(transitions)
    e.draft_proposal, e.draft_ahead = Mock(side_effect=drafter), Mock()
    out = [t for _, ids, _, _ in graph_greedy(e, [s], [last], count, 5, (), {}, True) for t in ids]
    return out, [len(p) for p in e.plans.positions], e.draft_ahead.call_args_list


def greedy(last, count, transitions):
    out = []
    while len(out) < count and 1 not in out:                # 1 ends the text
        last = transitions.get(last, last+1)
        out.append(last)
    return out


class Blocks(unittest.TestCase):
    def test_a_block_has_the_last_token_and_five_proposals(self):
        drafter = Drafter([0], {})
        out, rows, ahead = run(drafter, {}, count=40)
        self.assertEqual(out, greedy(3, 40, {}))
        self.assertEqual(set(rows), {1, 6})
        self.assertEqual(len(drafter.calls), rows.count(6))
        self.assertEqual(len(ahead), len(drafter.calls)-1)          # all but the first one were drafted ahead

    def test_no_draft_for_the_last_tokens(self):
        drafter = Drafter([5], {})
        self.assertEqual(run(drafter, {}, count=5)[1], [1]*5)
        self.assertEqual(drafter.calls, [])

    def test_the_text_ends_where_the_model_says_it(self):
        drafter = Drafter([5], {20: 1})
        self.assertEqual(run(drafter, {20: 1}, count=30)[0], greedy(3, 30, {20: 1}))

    def test_any_model_any_prompt_any_proposals(self):
        rng, seen = random.Random(20261215), set()
        for case in range(300):
            tokens = range(2, 2+rng.choice([6, 12, 40]))
            transitions = {t: rng.choice(tokens) for t in tokens}
            prompt = [0, *(rng.choice(tokens) for _ in range(rng.randrange(1, 60)))]
            last, count, p = rng.choice(tokens), rng.randrange(1, 100), rng.choice([.05, .3, .6, .9, 1.])
            with self.subTest(case=case, p=p):
                out, rows, _ = run(Noisy(p, transitions, tokens, case), transitions, count=count, prompt=prompt, last=last)
                self.assertEqual(out, greedy(last, count, transitions))
            seen.update(rows)
        self.assertEqual(seen, {1, 6})


class Settings(unittest.TestCase):
    """The ranks compare their settings before the first step."""
    def setUp(self):
        from tests.test_v41_draft import StartTests
        StartTests.setUp(self)

    def executor(self, said=None, **options):
        """A rank, and what it said. said: what the other one says, if that is not the same."""
        from rapidtt.v41.executor import Executor
        link = Peer(1, None, None)
        link.tt, link.device, link.drained = self.owner.tt, self.owner.cards[0], Mock()
        send, recv, first = link.send, link.recv, []
        link.send = lambda kind, tag, n, data: (first.append(bytes(data)), send(kind, tag, n, data))
        link.recv = lambda kind, tag, n, size: said if said and tag == 41 else recv(kind, tag, n, size)
        self.enterContext(patch('rapidtt.v41.executor.Edges'))
        self.enterContext(patch('rapidtt.v41.l1_gammas.install'))
        self.enterContext(patch('rapidtt.v41.executor.coverage', return_value=None))
        self.enterContext(patch('rapidtt.v41.draft.Draft'))
        return Executor(self.owner.store, link, self.owner, **options), first[0]

    def test_ranks_with_different_tree_policies_do_not_start(self):
        from rapidtt.v41 import draft_tree
        with patch.object(draft_tree, 'settings', return_value=draft_tree.Settings(True, sha256='a')):
            _, first = self.executor(draft=True)
        with (patch.object(draft_tree, 'settings', return_value=draft_tree.Settings(True, sha256='b')),
              self.assertRaisesRegex(RuntimeError, 'different settings')):
            self.executor(first, draft=True)

    def test_ranks_with_different_settings_do_not_start(self):
        e, same = self.executor(draft=True)
        self.assertTrue(e.dspark)
        self.executor(same, draft=True)
        _, other = self.executor(draft=True, ids_only=False)
        with self.assertRaisesRegex(RuntimeError, 'different settings'):
            self.executor(other, draft=True)


if __name__ == '__main__':
    unittest.main()
