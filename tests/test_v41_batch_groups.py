"""Steps for groups of requests that each have a drafted block: their plans, how rows are divided, and which kind of step comes next. CPU
only."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt import batch_driver, batch_sched
from rapidtt.v41 import draft_graph, draft_wire, kv_plan, executor, draft_tree
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import Fake


class _Layout:
    def __init__(self, n, s):
        self.n, self.s = n, s

    def __enter__(self):
        kv_plan.configure(self.n, self.s)

    def __exit__(self, *exc):
        kv_plan.configure(1)


class Trees(unittest.TestCase):
    def test_words_of_a_tree(self):
        props = [100, 101, 102, 103, 104]
        runners = [200, 201, 202, 203, 204]
        margins = [0.1, 0.2, 0.5, 1.0, 2.0]
        comb = draft_tree.build(draft_tree.settings().model, 10, props, runners, margins, allow_eos=True)
        w = comb.words()
        comb2 = draft_tree.Comb.from_words(w)
        self.assertEqual(comb2.words().tolist(), w.tolist())
        committed = [1, 2, 3, 4, 5]
        h = comb2.histories(committed, 99)
        self.assertEqual(len(h), 6)
        self.assertEqual(h[0], [3, 4, 5, 99])


class Groups(unittest.TestCase):
    def test_every_kind_of_step_has_its_own_plan(self):
        with _Layout(8, 131072):
            key = Fake(draft_block=5).step_key
            k_solo6 = key(6, True, 1, short=True)
            k_mix6 = key(6, True, 6, short=True)
            k_grp3 = key(6, True, 2, 3, short=True)
            k_grp4 = key(8, True, 2, 4, short=True)
            k_mix8 = key(8, True, 8, short=True)
            k_b1 = key(1, True, 1, short=True)
            k_solo_g = key(4, True, 1, 4, short=True)
            k_mix4 = key(4, True, 4, short=True)
            self.assertEqual(k_solo6[-1], 'solo')
            self.assertEqual(k_grp3[-2:], ('grp', 3))
            self.assertEqual(k_grp4[-2:], ('grp', 4))
            # A narrow step can have a single group. It never shares the plan of rows of several slots.
            self.assertEqual(k_solo_g, (4, True, 'tp4.2048', 'grp', 4))
            self.assertEqual(k_mix4, (4, True, 'tp4.2048'))
            self.assertEqual(len({k_solo6, k_mix6, k_grp3, k_mix8, k_b1}), 5)
            self.assertNotEqual(k_grp4, k_mix8)

    def test_how_rows_are_divided(self):
        """Up to 16 rows run in one microbatch. More are split between sequences, never inside a block."""
        for rows, group, want in ((8, 4, [8]), (12, 3, [12]), (16, 4, [16]), (18, 6, [6, 6, 6]), (20, 5, [5]*4), (24, 3, [6]*4)):
            made = []

            def microbatch(engine, batch, order, predict, alone, first):
                made.append((batch, alone))
                if sum(b for b, _ in made) == rows:
                    raise StopIteration         # only the partition matters here
            with (self.subTest(rows=rows, group=group), patch.object(executor, 'Group', microbatch),
                  self.assertRaises(StopIteration)):
                executor.Step(NS(slot_group=group), rows, 8, True)
            self.assertEqual(made, [(b, len(want) == 1) for b in want])

    def test_wires_of_a_wide_step(self):
        class FakeTT:
            class FabricConfig:
                FABRIC_2D = 1

            @staticmethod
            def get_fabric_config(dev):
                return 1

            @staticmethod
            def get_tt_fabric_max_payload_size_bytes():
                return 4096

        draft_wire._check_env(NS(batch=6, rank=1, tt=FakeTT, device=0), multi_ring=True)
        draft_wire._check_env(NS(batch=8, rank=1, tt=FakeTT, device=0), multi_ring=True)
        with self.assertRaises(ValueError):
            draft_wire._check_env(NS(batch=6, rank=1, tt=FakeTT, device=0), multi_ring=False)

    def test_the_new_rows_of_the_window_come_from_the_step(self):
        import inspect
        src = inspect.getsource(draft_graph.layers_multi)
        self.assertIn('fan=fan0', src)
        self.assertNotIn('fan=None', src)
        self.assertIn("g.temp('md.fan', rows + (rows + 3) // 4, 512)", src)


class Driver(unittest.TestCase):
    def test_select_mode(self):
        def mk(pending=1, sampled=False):
            return NS(done=False, pending=pending, key=NS(sampled=sampled))

        self.assertEqual(batch_sched.select_mode([mk()], dspark_ready=True, multi_dspark=True),
                         batch_sched.MODE_SOLO_DSPARK)
        self.assertEqual(batch_sched.select_mode([mk(), mk()], dspark_ready=True, multi_dspark=True),
                         batch_sched.MODE_MULTI_DSPARK)
        self.assertEqual(batch_sched.select_mode([mk() for _ in range(4)], dspark_ready=True, multi_dspark=True),
                         batch_sched.MODE_MULTI_DSPARK)
        self.assertEqual(batch_sched.select_mode([mk(), mk()], dspark_ready=True, multi_dspark=False),
                         batch_sched.MODE_BATCH_DECODE)
        # Requests with and without sampling can share a drafted block.
        self.assertEqual(batch_sched.select_mode([mk(), mk(sampled=True)], dspark_ready=True, multi_dspark=True),
                         batch_sched.MODE_MULTI_DSPARK)
        self.assertEqual(batch_sched.select_mode([mk(), mk(pending=3)], dspark_ready=True, multi_dspark=True),
                         batch_sched.MODE_MIXED_PD)
        self.assertEqual(batch_sched.draft_width(mk(), 1), 5)
        self.assertEqual(batch_sched.draft_width(mk(), 2), 4)
        # The draft has eight rows at most, and enough of them for the rows that a step has left.
        for k, width in enumerate((5, 4, 2, 2, 1, 1, 0, 0), 1):
            with self.subTest(requests=k):
                self.assertEqual(batch_sched.draft_width(mk(), k), width)
                self.assertLessEqual(k*width, 8)
                if k > 1 and width:
                    self.assertGreaterEqual(k*(1+width), 8)
                if k > 1:
                    self.assertEqual(batch_sched.select_mode([mk() for _ in range(k)], dspark_ready=True, multi_dspark=True),
                                     batch_sched.MODE_MULTI_DSPARK if width else batch_sched.MODE_BATCH_DECODE)

    def test_the_rows_of_a_step(self):
        """Those that the draft has given, but five at least. Nobody has more behind his last token than it can give, for so many have pages. Two people with four rows each are a group."""
        for rows, depth, want, group in (
                ([[1, 2, 3], [4, 5, 6]], 4, [[90, 1, 2, 3], [91, 4, 5, 6]], 4),
                ([[1, 2, 3, 4], [5, 6]], 4, [[90, 1, 2, 3, 4], [91, 5, 6]], 1),
                ([[1, 2, 3], [4, 5]], 4, [[90, 1, 2, 3], [91, 4, 5]], 1),
                ([[1], []], 4, [[90, 1, 0, 0], [91]], 1),
                ([[1, 2], [], [3], [4]], 2, [[90, 1, 2], [91], [92, 3], [93, 4]], 1),
                ([[1], [2], [3], [4]], 2, [[90, 1], [91, 2], [92, 3], [93, 4]], 1),
                ([[], [], []], 2, [[90, 0, 0], [91], [92]], 1),
                ([[], [], [], []], 2, [[90, 0], [91], [92], [93]], 1),
                ([[], [], [], [], [], []], 1, [[90], [91], [92], [93], [94], [95]], 1)):
            with self.subTest(rows=rows):
                got = batch_sched.blocks(range(90, 90+len(rows)), rows, depth)
                self.assertEqual(got, (want, group))
                self.assertGreaterEqual(sum(map(len, got[0])), batch_sched.LEAST)

    def test_multi_block(self):
        """Two to six requests share a step of up to eight rows. Each has as many of them as the draft has given him proposals, and his last token."""
        for shares in ([3, 3], [4, 1], [1, 2, 2], [2, 2, 0, 0], [0, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0]):
            k, expect_d = len(shares), batch_sched.WIDTHS[len(shares)-1]
            with self.subTest(shares=shares), _Layout(8, 131072):
                calls = []

                class FakeModel(Fake):
                    def reserve(self, seqs, *, preferred=None):
                        calls.append(('reserve', len(seqs)))

                    def draft_multi(self, entries, d):
                        calls.append(('draft', len(entries), d))
                        return [[100 + i * 10 + j for j in range(n)] for i, n in enumerate(shares)]

                    def run(self, seqs, chunks, predict, full=False, *, group=0, tree=None, short=None):
                        calls.append(('verify', [len(c) for c in chunks], group))
                        # Match slot 0 fully, reject after 1 draft token on slot 1, match others.
                        for s, ch in zip(seqs, chunks):
                            s.tokens.extend(ch)
                        out = []
                        for i, ch in enumerate(chunks):
                            for j in range(1, len(ch)):
                                out.append(ch[j] if not (i == 1 and j >= 2) else 999)
                            out.append(500 + i)
                        self.last_ids = out

                m = FakeModel(draft_block=5)
                drv = batch_driver.BatchDriver(m, NS(rank=1, source=None), max_batch=8, dspark_multi=True)
                drv.emit = lambda *a, **kw: None
                for i in range(k):
                    seq = Sequence()
                    seq.tokens.extend(range(10, 14))
                    m.slots[seq] = i
                    params = NS(ignore_eos=True)
                    req = batch_driver.Request(f'r{i}', [10, 11, 12, 13, 14], 16, 'greedy', params, set(), seq, 1)
                    drv.reqs[req.rid] = req

                drv.tick()
                # The slots have room for the whole step before anybody drafts.
                self.assertEqual(calls, [('reserve', k), ('draft', k, expect_d), ('verify', [1+n for n in shares], 4 if shares == [3, 3] else 1)])
                self.assertEqual(drv.multi_blocks, 1)
                for i, n in enumerate(shares):          # all that was drafted and the token behind it. Of the second request the second proposal is wrong
                    live = drv.reqs[f'r{i}'].live
                    kept = min(n, 1) if i == 1 else n
                    self.assertEqual(live.generated, [*(100+i*10+j for j in range(kept)), 999 if kept < n else 500+i])
                    self.assertEqual(len(live.seq.tokens), 4+1+kept)

    def test_without_a_draft(self):
        with _Layout(8, 131072):
            m = Fake(draft_block=5)                 # draft_multi() has no answer
            drv = batch_driver.BatchDriver(m, NS(rank=1, source=None), max_batch=8, dspark_multi=True)
            drv.emit = lambda *a, **kw: None
            for i in range(2):
                seq = Sequence()
                seq.tokens.extend([10, 11, 12, 13])
                m.slots[seq] = i
                req = batch_driver.Request(f'r{i}', [10, 11, 12, 13, 14], 16, 'greedy',
                                           NS(ignore_eos=True), set(), seq, 1)
                drv.reqs[req.rid] = req
            with patch.object(batch_sched, 'execute',
                              return_value=([42, 43], None, [(drv.reqs['r0'].live, 0), (drv.reqs['r1'].live, 1)])):
                drv.tick()
            self.assertEqual(drv._mode, batch_sched.MODE_BATCH_DECODE)
            self.assertEqual(drv.multi_blocks, 0)
            self.assertEqual(drv.reqs['r0'].live.generated, [42])


if __name__ == '__main__':
    unittest.main()
