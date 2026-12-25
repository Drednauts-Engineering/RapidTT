"""Code that runs for every step reads no description: what it needs is bound at import or when a graph is built."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import batch_sched
from rapidtt.paged_kv import PagedKVAllocator
from rapidtt.spec import STATE
from rapidtt.spec.layout import Layout
from rapidtt.spec.model import Attention, LayerSpec, Lookup, ModelSpec
from rapidtt.spec.state import Plane, State
from rapidtt.v41 import reference_attention, draft_tree_commit, draft_tree
from rapidtt.v41.kv_plan import LONG_CONTEXT


def sealed(self, name):
    raise AssertionError(f'{type(self).__name__}.{name} is read in every step')


class BoundTest(unittest.TestCase):
    def seal(self):
        for cls in (ModelSpec, LayerSpec, Attention, Lookup, Layout, State, Plane):
            self.enterContext(patch.object(cls, '__getattribute__', sealed))

    def test_the_seal_works(self):
        self.seal()
        with self.assertRaisesRegex(AssertionError, 'State'):
            STATE.grain

    def test_draft_trees(self):
        self.assertTrue(reference_attention.phases)       # draft_tree.controls imports it, and a module may read the description then
        policy = json.loads((Path(draft_tree.CONFIG).parent/'draft_tree_policy.json').read_text())['model']
        page = np.zeros((1+4*draft_tree.STEPS)*32, np.uint32)
        pool = PagedKVAllocator(32, 8)
        pool.adopt_slot(5, [18, 7])
        rel = draft_tree_commit.Relocator(NS(slots=8, paged_kv=pool))
        rel.forks, rel.tiles = {(card, g): None for card in (0, 1) for g in draft_tree.GROUPS}, {2: None, 20: None}
        rel._fork_strides = dict.fromkeys(rel.forks, 256)
        rel._upload_fork = rel._upload_tile = rel._run_card_ops = rel._capture_card = lambda *args, **kw: None
        self.seal()
        for start in (3000, 40000):
            comb = draft_tree.build(policy, start, [11, 22, 33, 44, 55], [12, 23, 34, 45, 56], [.3, .2, .5, .1, .4],
                                   thirds=[13, 24, 35, 46, 57], margins2=[.6, .5, .9, .4, .7], allow_eos=True)
            self.assertTrue(comb.is_tree)
            self.assertEqual(draft_tree.Comb.from_words(comb.words()), comb)
            self.assertEqual(len(comb.histories([1, 2, 3], 4)), draft_tree.WIDTH)
            draft_tree.check_controls(draft_tree.controls(start, comb, 0, LONG_CONTEXT), LONG_CONTEXT)
        draft_tree.parse_pairs_top3(page)
        for s, l in ((4097, 4095), (4098, 4094)):
            rel(s, l, slot=5)
        self.assertEqual(rel.count, 2)

    def test_scheduling(self):
        lives = [batch_sched.Live(i, [5]*n, 9, NS(tokens=[])) for i, n in enumerate((1, 1, 1, 40))]
        idle = batch_sched.SlotPrefixPool(release=lambda slot: None)
        idle.record(3, range(100, 5000))
        self.seal()
        self.assertEqual([n for run in batch_sched.compose(lives, 8) for _, n in run], [1, 1, 1, 5])
        self.assertEqual(batch_sched.select_mode(lives[:2], dspark_ready=True, multi_dspark=True), 'MULTI_DSPARK')
        self.assertEqual(idle.match([*range(100, 4979), 1, 2], [3], is_shared_page=lambda page: False),
                         (3, 4878, 'slot_rewind'))


if __name__ == '__main__':
    unittest.main()
