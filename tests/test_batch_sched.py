"""CPU checks of the continuous-batching step composer (rapidtt.batch_sched)."""
import unittest

from rapidtt import batch_sched
from rapidtt.batch_sched import Live, compose
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import Fake


def live(key, prompt_len, fed=0, generated=(), limit=64):
    l = Live(key, list(range(10, 10+prompt_len)), limit, Sequence())
    l.seq.tokens.extend(range(fed))
    l.generated.extend(generated)
    return l


class ComposeTests(unittest.TestCase):
    def shapes(self, runs):
        return [[(l.key, n) for l, n in run] for run in runs]

    def test_decoders_and_prefill_share_one_group(self):
        a = live('a', 5, fed=5, generated=[7])            # decoder (one unfed token)
        b = live('b', 4, fed=3)                             # final prompt token: a one-row decoder too
        c = live('c', 20)                                   # long prompt
        d = live('d', 9)
        runs = compose([a, b, c, d], 8)
        self.assertEqual(self.shapes(runs), [[('a', 1), ('b', 1), ('c', 6)]])
        self.assertEqual(c.inputs(6), list(range(10, 16)))

    def test_prefill_floor_when_decoders_fill_the_group(self):
        # zbo-srv1: with 8 decoders the mixed group had no row left and new prompts starved until one retired.
        for d in (5, 7, 8):
            dec = [live(i, 3, fed=3, generated=[1]) for i in range(d)]
            p = live('p', 40)
            runs = compose(dec + [p], 8)
            with self.subTest(decoders=d):
                self.assertEqual([len(r) for r in runs], [d, 1])
                self.assertEqual(runs[1], [(p, 8)])
        # with at most micro - floor decoders they still share one group
        dec = [live(i, 3, fed=3, generated=[1]) for i in range(4)]
        p = live('p', 40)
        self.assertEqual(self.shapes(compose(dec + [p], 8)), [[(0, 1), (1, 1), (2, 1), (3, 1), ('p', 4)]])

    def test_the_last_rows_of_a_prompt_do_not_go_one_by_one(self):
        """There are recorded steps of five rows to eight, of six if one sequence has them all, and of one. (Two runs of eight left five of 21 rows, and these took five steps.)"""
        for d in range(1, 8):
            for n in range(2, 120):
                dec, p = [live(i, 3, fed=3, generated=[1]) for i in range(d)], live('p', n)
                widths = []
                while p.pending > 1:                    # with one it is a decoder
                    runs = compose(dec + [p], 8, recorded=True)
                    self.assertEqual([l for l, _ in runs[0][:d]], dec)
                    widths.append([sum(rows for _, rows in run) for run in runs])
                    for l, rows in (x for run in runs for x in run if x[0] is p):
                        l.seq.tokens += l.inputs(rows)
                    if not p.pending:
                        break
                with self.subTest(decoders=d, prompt=n):
                    if d+n > 4:
                        self.assertTrue(all(w[0] in range(max(d, 5), 9) or len(w) > 1 and w[0] == d for w in widths), widths)
                    self.assertTrue(all(w in (6, 7, 8) for run in widths for w in run[1:]), widths)
                    if d > 4:                           # the fewest steps with a run of their own, and no other step can be saved
                        self.assertLessEqual(sum(len(w) > 1 for w in widths), -(-n//8))
        self.assertEqual([batch_sched.rows_now(n) for n in (21, 13, 6)], [8, 7, 6])
        self.assertEqual([batch_sched.rows_now(n) for n in (6, 9, 13, 17, 18, 24, 100)], [6, 8, 7, 8, 6, 8, 8])
        self.assertEqual([batch_sched.rows_now(n, seats=1) for n in (25, 17, 9)], [8, 8, 8])

    def test_more_decoders_than_a_group(self):
        dec = [live(i, 3, fed=3, generated=[1]) for i in range(12)]
        p = live('p', 40)
        runs = compose(dec + [p], 8)
        self.assertEqual([len(r) for r in runs], [12, 1])
        self.assertTrue(all(n == 1 for _, n in runs[0]))
        self.assertEqual(runs[1][0][1], 8)
        # 20 decoders: launches of at most 16 one-row sequences (two pipelined groups each)
        runs = compose([live(i, 3, fed=3, generated=[1]) for i in range(20)], 8)
        self.assertEqual([len(r) for r in runs], [16, 4])

    def test_a_finished_sequence_gets_no_rows(self):
        a = live('a', 30)
        b = live('b', 30)
        b.stop()
        self.assertEqual(self.shapes(compose([a, b], 8)), [[('a', 8)]])
        self.assertEqual(compose([b], 8), [])

    def test_final_chunk_yields_output(self):
        class Model(Fake):
            def run(self, seqs, chunks, predict, full=False, *, group=0, tree=None, short=None):
                for s, c in zip(seqs, chunks):
                    s.tokens.extend(c)
                self.last_ids = list(range(100, 100 + sum(map(len, chunks))))
                return self.last_ids
        a = live('a', 6)             # 6 known tokens: one run of 6 reaches the end
        b = live('b', 10)            # 10 known: the first 2-row chunk does not
        runs = compose([a, b], 8)
        self.assertEqual(self.shapes(runs), [[('a', 6), ('b', 2)]])
        ids, _, outs = batch_sched.execute(Model(slot_count=8), runs[0])
        self.assertEqual([(l.key, i) for l, i in outs], [('a', 5)])
        self.assertTrue(a.commit(ids[5]) is False and a.pending == 1 and b.pending == 8)

    def test_commit_limits(self):
        a = live('a', 2, limit=2)
        self.assertFalse(a.commit(5))
        self.assertTrue(a.commit(6))
        self.assertEqual(a.finish, 'length')
        b = live('b', 2)
        self.assertTrue(b.commit(1))
        self.assertEqual(b.finish, 'eos')
        c = Live('c', [3], 4, Sequence(), eos=False)
        self.assertFalse(c.commit(1))


if __name__ == '__main__':
    unittest.main()
