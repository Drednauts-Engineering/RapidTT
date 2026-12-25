"""What the draft model does within a step of the target, with each of the three scans of the index keys (engine, MODES). CPU only.

1. Where a step does the work of the draft model: every projection on the leaf after it has returned the layer's experts, or all together
   behind the head on the hub. The new rows of the windows always come behind the head.
2. Simulators on the real kernels, in tests/sim: return_wire (the rows of a leaf's experts, v41_expert_reply_wire), state_fold (every word of the
   residual streams), vector_tail (router and gates). test_v41_parallel_movers has what moves data between the four cards.
3. The keys of the plans for positions below 2,048: a plan for a short last step stays beside the usual ones."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from rapidtt.spec import HUB, LAYOUT, MODEL
from tests import test_v41_step_draft_rank as v

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT/'tests/sim'
# L1 of a core for circular buffers: what was measured on the hub beside the slab of the heads and two mailboxes, less the middle of the
# experts and the scratch of the FPU products.
L1_FOR_PROGRAMS = 1210816 - 16*1024 - 2096*4


# ======================================================================================== 1. production steps
def engine(rank, small=False, scan=False):
    """The engine that serves with one of the three index scans."""
    e = v.engine(rank)
    e.small_index, e.scan4 = small, scan
    return e


MODES = {'short': (True, False), 'middle': (False, False), 'quarter': (False, True)}


class ProductionSteps(unittest.TestCase):
    @unittest.skipUnless(LAYOUT.shards == 4, 'the leaf projects only on four cards')
    def test_taps_between_the_experts_and_the_next_input(self):
        from tests.v41_transfers import check, programs
        for rows, width in ((6, 0), (5, 0), (7, 0), (8, 4), (8, 0)):
            queues = {}
            for rank in range(LAYOUT.ranks):
                e = engine(rank, small=True)
                e.solo_slot, e.slot_group = rows < 7, width
                step = v.build_step(e, rows, True)
                self.addCleanup(step.close)
                queues.update(programs(e, step.order, step.transfers))
            check([queues, queues])
            group, = step.groups
            self.assertIsNone(step.taps)
            self.assertIsNotNone(step.seed)
            leaf = [(q, {Path(k.kernel_source).stem for k in q.ops[i][2].kernels}) for q, i in step.order
                    if q.card == 1 and q.ops[i][0] is q.tt.generic_op]
            taps = [i for i, (q, names) in enumerate(leaf) if q is group.tap_leaf and 'v41_weight_stream_io' in names]
            self.assertEqual(len(taps), len(MODEL.draft.taps))
            for i in taps:
                self.assertIn('v41_expert_reply_wire', leaf[i-1][1])
                self.assertIn('v41_direct_wait', leaf[i+1][1])
            self.assertIn('v41_draft_features_io', leaf[-2][1])
            self.assertIn('v41_direct_send', leaf[-1][1])
            self.assertIs(group.main_x, group.features.ops[-2][1][0])

    def test_the_draft_works_behind_the_choice_of_the_token(self):
        for mode in MODES:
            e = engine(LAYOUT.draft_rank, *MODES[mode])
            step = v.build_step(e, 4, True)     # with more rows the leaf does it, if there is one
            try:
                (group,), queue = step.groups, []
                for q, i in step.order:
                    if q.card == HUB:
                        fn, _, desc = q.ops[i]
                        name = Path(desc.kernels[0].kernel_source).stem if fn is q.tt.generic_op else fn is q.tt.experimental.recv_async
                        queue.append((q is group.features, name))
                draft = [i for i, (own, _) in enumerate(queue) if own]
                # In its layers the hub is the last of the four cards, so there it only takes the means, before they are overwritten.
                ids, taps = max(i for i, (_, name) in enumerate(queue) if name == 'v41_greedy_io'), len(MODEL.draft.taps)
                self.assertEqual([queue[i][1] for i in draft if i < ids], ['v41_draft_fold_io']*taps)
                self.assertEqual([queue[i][1] for i in draft if i > ids],
                                 ['v41_weight_stream_io']*taps + ['v41_draft_features_io', 'v41_weight_stream_io', 'v41_draft_inputs_io'])
            finally:
                step.close()


# ======================================================================================== 2. simulators
# build/testenv's python3 on PATH is a wrapper with the glibc librapidtt.so needs; sys.executable may not load the lib.
PYTHON = shutil.which('python3') or sys.executable


def _tree_copy(tmp):
    """A scratch working directory whose rapidtt/tests/config are this tree's (the simulators write into cwd)."""
    for name in ('rapidtt', 'tests', 'config'):
        os.symlink(ROOT/name, Path(tmp)/name)
    return dict(os.environ, PYTHONPATH=str(tmp), PYTHONDONTWRITEBYTECODE='1')


class Simulators(unittest.TestCase):
    def run_script(self, script):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([PYTHON, '-B', str(script)], cwd=tmp, env=_tree_copy(tmp), capture_output=True, text=True,
                               timeout=3600)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        return r.stdout

    def test_results_of_the_second_card(self):
        out = self.run_script(SIM/'return_wire.py')
        self.assertEqual(sum('OK' in ln for ln in out.splitlines()), 4, out[-2000:])

    def test_streams(self):
        out = self.run_script(SIM/'state_fold.py')
        lines = [ln for ln in out.splitlines() if 'identical' in ln]
        self.assertEqual(len(lines), 6, out[-2000:])

    def test_router_and_gates(self):
        self.run_script(SIM/'vector_tail.py')


# ======================================================================================== 3. plan keys
class PlanKeys(unittest.TestCase):
    """What eight rows cost is that of the same scan."""
    def test_a_short_last_step_is_kept(self):
        from tests.test_v41_plan_cache import PlanCacheTests
        for small, scan in ((True, False), (False, False), (False, True)):
            with self.subTest(small=small, scan=scan):
                t = PlanCacheTests()
                t.setUp()
                tag = ('tp4.2048',) if small else ('tp4.scan',) if scan else ()
                t.capacity = 8
                initial = t.used.copy()
                t.costs = {(8, False): ((34, 50), (26, 21)), (7, False): ((33, 41), (24, 19)),
                           (7, True): ((44, 58), (40, 19)), (6, True): ((41, 51), (39, 16))}
                t.run_step(8, False, *tag)
                hot = t.run_step(6, True, *tag)
                t.run_step(7, False, *tag)
                self.assertTrue(hot.commands.segments)
                self.assertIs(t.run_step(6, True, *tag), hot)
                self.assertEqual(set(t.cache.plans), {(6, True)+tag, (7, False)+tag})
                self.assertIn((8, False)+tag, t.cache._charges)
                t.cache.close()
                self.assertEqual(t.used, initial)


if __name__ == '__main__':
    unittest.main()
