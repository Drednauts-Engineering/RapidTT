"""The draft model on one card proposes what it does on two, to the last bit of every score. With random weights, on simulated
cards or on real ones. Two cards write their answers into a folder, and one card compares its own:

    export RAPIDTT_DRAFT_ANSWERS=$PWD/build/small
    cd "$(python3 -B tools/layout.py 1x2)" && tools/sim 2 -m unittest tests.test_v41_draft_cards
    cd "$(python3 -B tools/layout.py 1x1)" && tools/sim 1 -m unittest tests.test_v41_draft_cards
"""
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from rapidtt.v41 import draft_head, kv_plan
from rapidtt.v41.draft_graph import TOKEN_AT
from rapidtt.v41.draft_tree import parse_pairs, parse_pairs_top3
from rapidtt.v41.graph import Graph
from tests import v41_draft_random
from tests.test_v41_draft_graph import SHAPES
from tests.v41_draft_random import ZERO, numbers

STEPS, VOCAB, LAYERS, SLOTS, RING, NONE = MODEL.draft.block, MODEL.vocab, len(MODEL.draft.layers), 8, 160, 0xffffffff


def key(bits):
    """What orders the bits of FP32 scores. Both zeros are equal."""
    bits = np.asarray(bits, np.int64)
    return np.where(bits >> 31, -(bits & 0x7fffffff), bits)


def best_three(page):
    """[steps, 3, (ID, bits of the score)] of a page of draft_head.chain. parse_pairs() gives only their differences."""
    def better(a, b):
        return min((a, b), key=lambda pair: (-key(pair[0]), pair[1]))[::-1]
    return np.array([[better(a[:2], b[:2]), better(c[:2], d[:2]), a[2:4][::-1]] for a, b, c, d in page[32:].reshape(STEPS, 4, 32)])


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires cards or tools/sim')
class CardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kv_plan.configure(SLOTS, 131072)
        cls.addClassCleanup(kv_plan.configure, 1)
        cls.d = v41_draft_random.build(NS(addCleanup=cls.addClassCleanup, enterContext=cls.enterClassContext))

    def setUp(self):
        self.windows = numbers('windows').standard_normal((LAYERS, SLOTS*RING, 512), np.float32)
        v41_draft_random.write_windows(self.d, self.windows)
        self.d.invalidate_ring()

    def change(self, slot, positions):
        """New rows in the windows of a slot, as a step of the target writes them."""
        rows = slot*RING + np.array(positions) % RING
        self.windows[:, rows] = numbers('new', slot, *positions).standard_normal((LAYERS, len(rows), 512), np.float32)
        v41_draft_random.write_windows(self.d, self.windows)
        self.d.mark_ring_dirty(positions, slot)

    def of_two_cards(self, name, mine):
        """The answers of two cards to the same questions. If these are two, they write them."""
        folder = os.getenv('RAPIDTT_DRAFT_ANSWERS')
        if folder is None:
            self.skipTest('RAPIDTT_DRAFT_ANSWERS names no folder')
        file = Path(folder)/f'draft-{name}.npz'
        if LAYOUT.cards > 1:
            np.savez(file, **mine)
        with np.load(file) as saved:
            self.assertEqual(list(saved), list(mine))
            return dict(saved)

    def test_one_sequence(self):
        d, pages = self.d, {}

        def propose(slot, pos, token):
            page = d.propose(pos, token, slot).view(np.uint32).copy()
            pages[f'{len(pages)}: slot {slot} position {pos} token {token}'] = page
            return page
        propose(0, 1, 1000)                             # one row in the window
        propose(0, 40, 77)
        propose(3, 130, 129279)
        propose(3, 158, 5)                              # the block crosses the end of the ring
        self.change(3, [158, 159, 160])
        propose(3, 161, 5)
        d.launch(100003, 640, 7)
        before = propose(7, 100003, 640)
        d.launch(100003, 640, 7)
        self.change(7, [100002, 99999])                 # the launch has read the old rows
        self.assertFalse(np.array_equal(before, propose(7, 100003, 640)))
        for case, want in self.of_two_cards('one', pages).items():
            with self.subTest(case):
                np.testing.assert_array_equal(pages[case][:STEPS], want[:STEPS])
                np.testing.assert_array_equal(best_three(pages[case]), best_three(want))
                for parse in parse_pairs, parse_pairs_top3:
                    self.assertEqual(parse(pages[case]), parse(want))

    def test_several_sequences(self):
        """Every number of rows and of proposals in a launch, twice: the second one is a replay for other sequences."""
        seeds, ids = [(6, 1, 9), (0, 40, 77), (2, 5000, 640), (5, 158, 1), (1, 161, 129279), (3, 130, 5), (7, 100003, 640)], {}
        for k, depth in SHAPES:
            for first in 0, 3:
                ids[f'{k} times {depth} from {first}'] = np.array(self.d.propose_multi((seeds*2)[first:first+k], depth))
        for case, want in self.of_two_cards('several', ids).items():
            with self.subTest(case):
                np.testing.assert_array_equal(ids[case], want)

    def test_chain(self):
        """Ties, and numbers that are not finite. The tokens of these chains have embeddings of zeros: the logits are the scores."""
        d, order = self.d, []
        graphs = [Graph(d.storage, card, STEPS, order) for card in range(LAYOUT.cards)]
        for q in graphs:
            self.addCleanup(q.close)
            q.draft_box, q.draft_mid = q.dev.owner.draft_l1[q.card]
            q.ctrl = q.empty(STEPS, 256)
            ctrl = np.zeros((STEPS, 256), np.uint32)
            ctrl[0, TOKEN_AT//4] = ZERO[2]
            v41_draft_random.write(q.tt, ctrl, q.ctrl)
        parts = [q.empty(STEPS, n) for q, n in zip(graphs, d.split.columns, strict=True)]
        page = draft_head.chain(graphs, d.edges, d.split, parts, TOKEN_AT)

        def run(rows):
            for q, part, columns in zip(graphs, parts, np.split(rows, np.cumsum(d.split.columns)[:-1], axis=1), strict=True):
                v41_draft_random.write(q.tt, columns, part)
            for q, i in order:
                fn, tensors, desc = q.ops[i]
                fn(tensors, desc)
            return page.cpu().to_numpy().reshape(-1).view(np.uint32)
        plain = numbers('logits').uniform(-9, 5, (STEPS, VOCAB)).astype(np.float32)
        ties, negative = plain.copy(), -np.abs(plain)-1
        ties[0, ZERO] = 7                               # everywhere: the lowest IDs win
        ties[1, ZERO[1:]] = 6
        ties[2, ZERO[-2:]], ties[2, 0] = 8, 7.5         # the last two columns, then the first one
        ties[3, 1280:1280+6*32:32] = 6                  # six columns that a core compares in the same lane
        ties[4, [65280, 64000, 65279]] = 6, 5.5, 5.5
        negative[0, ZERO], negative[0, ZERO[::2]] = 0, -0.
        negative[1, ZERO[4]] = negative[3, ZERO[7]] = -.5
        negative[2] = -3                                # 129,280 equal ones
        for name, rows in dict(ties=ties, negative=negative).items():
            best = np.array([np.lexsort((np.arange(VOCAB), -key(row.view(np.uint32))))[:3] for row in rows])
            with self.subTest(name):
                got = run(rows)
                np.testing.assert_array_equal(got[:STEPS], best[:, 0])
                np.testing.assert_array_equal(best_three(got)[..., 0], best)
                scores = np.take_along_axis(rows, best, 1)
                np.testing.assert_array_equal(best_three(got)[..., 1], np.where(scores == 0, 0, scores.view(np.uint32)))
        for step, value in (0, -np.inf), (2, np.nan), (4, np.inf):
            rows = ties.copy()
            rows[step, 77777] = value
            with self.subTest(value=value):             # no token is valid from this step on
                got = run(rows)
                np.testing.assert_array_equal(got[:STEPS], [*ties.argmax(1)[:step], *[NONE]*(STEPS-step)])


if __name__ == '__main__':
    unittest.main()
