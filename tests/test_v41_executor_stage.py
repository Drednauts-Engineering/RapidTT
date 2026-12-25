"""What the host prepares ahead: the controls of a drafted tree, the page of the draft, and the rows that both ranks stage."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.link import HELLO, IDS
from rapidtt.v41 import kv_plan, executor, draft_tree
from tests.fake_engine import bare, sequence

NGRAMS = executor.NGRAM_LAYERS


class Inputs(unittest.TestCase):
    """The trace gets only confirmed rows, even when the next step differs from the one prepared."""
    def plan(self, n):
        self.sent = []
        tt = NS(__name__='ttnn', Shape=tuple, TensorSpec=lambda shape,*_: shape, uint32=None, ROW_MAJOR_LAYOUT=None,
                host_tensor_from_bytes=lambda a,shape: a.view('I').reshape(shape),
                copy_host_to_device_tensor=lambda src,dst: self.sent.append((dst,src)))
        group = executor.Group.__new__(executor.Group)
        group.g, group.embedding, group._uploads = NS(tt=tt, batch=n, ctrl='ctrl'), 'words', None
        step = executor.Step.__new__(executor.Step)
        step.early = step.entry = step.commands = NS(submit=lambda: False)
        step.groups, step.batch, step.predict, step.hold = [group], n, True, []
        engine = bare(NS(rank=0, recv=lambda *args: bytes(4*n+36)), NS(current=step), dspark=True)
        engine.context, engine.prefetch_queue, engine.replays, engine.record_routes = 512, (), 0, False
        engine.engram = NS(warm=lambda _: None, stage=lambda *_: None)
        engine._embed_bf16 = np.random.default_rng(12).integers(65536, size=(32, executor.HIDDEN), dtype=np.uint16)
        self.step, self.engine = step, engine
        return engine

    def check(self, positions, slots, tokens, *, prepared=False, tree=None):
        e = self.engine
        e.tree_rows = tree
        ctrl = (draft_tree.controls(positions[0], tree, slots[0], e.context) if tree else
                executor.controls(positions, slots, e.context))
        with patch.object(executor, 'controls', wraps=executor.controls) as make:
            self.step.stage(e, [[t] for t in tokens], positions, slots)
            self.assertEqual(make.call_count, int(not prepared and not tree))
        self.assertEqual([t for t, _ in self.sent[-2:]], ['ctrl', 'words'])
        np.testing.assert_array_equal(self.sent[-2][1], ctrl)
        np.testing.assert_array_equal(self.sent[-1][1], e.embedding_rows(tokens))

    def test_four_seeds_new_order_and_two_host_buffers(self):
        e = self.plan(8)
        pos, slots, tokens = [90,91]*4, [0,0,1,1,2,2,3,3], list(range(8))
        self.check(pos, slots, tokens)
        first = [a.copy() for _,a in self.sent]
        entries = [(s, 92, 2*s) for s in range(4)]
        executor._prepare_next(e, entries, 2)
        self.assertEqual(len(self.sent), 2)
        for (_, a), before in zip(self.sent, first):
            np.testing.assert_array_equal(a, before)
        self.check([92,93]*4, slots, [31,*tokens[1:]], prepared=True)   # different seed
        executor._prepare_next(e, entries, 2)
        self.check([92,93]*4, slots[::-1], tokens[::-1])                # different slots
        self.assertIs(self.sent[0][1], self.sent[4][1])
        self.assertIs(self.sent[1][1], self.sent[5][1])

    def test_solo_tree_and_image_after_an_unused_proposal(self):
        e = self.plan(6)
        self.check(list(range(84,90)), [0]*6, list(range(6)))
        e.draft_ahead(90, [1], slot=0)
        comb = draft_tree.Comb(3, (2,3,4), ((4,2,5),(5,3,6)), (), (2,3,4,5,6))
        self.check(list(range(90,96)), [0]*6, list(range(1,7)), tree=comb)
        e.draft_ahead(91, [7], slot=0)
        e.images = NS(embed=lambda ids, text: np.full((6, executor.HIDDEN), 0x12345678, 'I'))
        self.check(list(range(93,99)), [0]*6, [executor.FIRST]*6)
        self.check(list(range(99,105)), [0]*6, list(range(6)))

    def test_eight_rows_while_the_cards_run(self):
        e = self.plan(8)
        self.step.drafts = False
        slots = list(range(8))
        self.check([10]*8, slots, slots)
        with patch.object(executor, 'HEAD_RANK', 1):
            self.step.execute(e, False)
        self.check([11]*8, slots, slots[::-1], prepared=True)
        executor._prepare_next(e, [(s, e.context, None) for s in slots], 1)
        self.check([12]*8, slots, slots)


class TreeSpecFastTests(unittest.TestCase):
    """Controls of a tree, fast parse_pairs, fast rate/build, and fast check_controls match reference bit-for-bit."""

    def test_controls_of_a_tree(self):
        """A row of a tree has the phases of its place in the text, and a chain is a block as any other."""
        combs = [
            draft_tree.Comb(3, (10, 20, 30), ((4, 2, 99), (5, 3, 88)), (), (10, 20, 30, 99, 88)),
            draft_tree.Comb(1, (10,), ((3, 1, 77), (4, 2, 66)), (2, 5), (10, 20, 77, 66, 50)),
            draft_tree.chain((10, 20, 30, 40, 50)),
        ]
        for start in (1, 17, 2048, 20000, 65530):
            block = executor.controls(range(start, start + 6), [0] * 6, 1 << 20)
            for comb in combs:
                got = draft_tree.controls(start, comb, 0, 1 << 20)
                self.assertEqual(draft_tree.check_controls(got, 1 << 20), [start + comb.depth(r) for r in range(6)])
                np.testing.assert_array_equal(got[:, 16:208], block[[comb.depth(r) for r in range(6)], 16:208])
            np.testing.assert_array_equal(got, block)

    def test_parse_pairs_edge_cases(self):
        rng = np.random.default_rng(7)
        out = np.zeros((1 + 4 * 5) * 32, np.uint32)
        scores = np.array([3.5, -1.25, 0.0, -0.0, 10.0], np.float32)
        run_scores = np.array([2.25, -2.5, -0.5, -1.0, 9.75], np.float32)
        for j in range(5):
            out[j] = 100 + j
            base = 32 * (1 + 4 * j)
            # Pass 1: card 0 vs card 1 (test tie breaking to lowest ID on j==2)
            s_bits = int(scores[j:j+1].view(np.uint32)[0])
            r_bits = int(run_scores[j:j+1].view(np.uint32)[0])
            out[base], out[base + 1] = s_bits, 100 + j
            out[base + 32], out[base + 33] = (s_bits, 200 + j) if j == 2 else (r_bits, 300 + j)
            # Pass 2: runner-up on card 1 (test poison on j==4)
            out[base + 64], out[base + 65] = (draft_tree.POISON, 50) if j == 4 else (0xff800000, 0)
            out[base + 96], out[base + 97] = r_bits, 500 + j
        props, runners, margins = draft_tree.parse_pairs(out)
        self.assertEqual(props, [100, 101, 102, 103, 104])
        self.assertEqual(runners[:4], [500, 501, 502, 503])
        self.assertEqual(runners[4], -1)
        self.assertTrue(np.isnan(margins[4]))
        for j in range(4):
            self.assertEqual(margins[j], float(np.float64(scores[j]) - np.float64(run_scores[j])))


class Order(unittest.TestCase):
    """What a host does for a step, in its order, and the logits that wait for the next one."""

    def host(self, rank, early=True, stage=lambda *a: None):
        """An engine with one plan, and what it does: a list."""
        log, tokens = [], [1, 2, 3, 4]
        part = lambda name: NS(submit=lambda: log.append(name) or False)
        plan = executor.Step.__new__(executor.Step)
        plan.batch, plan.predict, plan.hold = 2, True, []
        plan.groups = [NS(g=NS(tp_l1=1, batch=2), peer=None, embedding=None if rank else 1, stage=lambda e, h, *a: log.append(('stage', len(h))) or stage())]
        plan.early, plan.commands = part('first part') if early else None, part('the rest')
        plan.entry = part('the first n-grams') if early and not rank else None
        got = {}

        def send(kind, tag, n, data):
            log.append(('send', kind, tag, n))
            got[kind, tag] = bytes(data)
        link = NS(rank=rank, step=0, send=send, recv=lambda kind, tag, n, size: log.append(('recv', kind, tag, n)) or peer(kind, tag))
        peer = lambda kind, tag: got[kind, tag] if (kind, tag) in got else np.array([7, 8], '<i4').tobytes()+plan.signature+bytes(4)
        ex = bare(link, NS(get=lambda *a: log.append('plan') or plan))
        ex.engram = None if rank else NS(begin_step=lambda h: log.append(('rows', len(h))), stage=lambda g, layers=NGRAMS, first=0: log.append(('rows for the card', *layers)))
        vars(ex).update(prefetch_queue=(), device=None, replays=0, record_routes=False, _pending_gather=NS(submit=lambda: log.append('logits of the last step')))
        seq = NS(tokens=tokens, failed=False)
        ex.slots = type('Slots', (dict,), dict(__getitem__=lambda self, key: 0))()
        self.enterContext(patch.object(executor, '_read_ids', lambda groups, taps: log.append('ids') or [np.array([[7, 8]], np.uint32)]))
        return ex, seq, log, got, plan

    def test_a_step_begins_at_once(self):
        """The cards have the first layer before the host has the n-gram rows, and the layer that needs some of them before it has the others. Nobody asks the other host. The signature comes
        with the IDs."""
        ex, seq, log, got, plan = self.host(0)
        self.assertEqual(ex.run([seq], [[5, 6]], True), [7, 8])
        self.assertEqual(log, [('rows', 2), 'logits of the last step', 'plan', ('stage', 2), 'first part', ('rows for the card', NGRAMS[0]), 'the first n-grams',
                               ('rows for the card', NGRAMS[1]), 'the rest', ('recv', IDS, 40, 11)])
        ex, seq, log, got, plan = self.host(1)
        self.assertEqual(ex.run([seq], [[5, 6]], True), [7, 8])
        self.assertEqual(log, ['logits of the last step', 'plan', ('stage', 2), 'first part', 'the rest', 'ids', ('send', IDS, 40, 11)])
        self.assertEqual(got[IDS, 40], np.array([7, 8], '<i4').tobytes()+plan.signature+bytes(4))
        self.assertNotEqual(plan.signature, bytes(32))

    def test_a_long_text_is_not_copied(self):
        """A step of a tree needs its last tokens only. All of them take .24 ms if there are 128,000."""
        class Text(list):
            def __getitem__(self, i):
                if isinstance(i, slice) and len(range(*i.indices(len(self)))) > 8:
                    raise AssertionError('a copy of the text')
                return list.__getitem__(self, i)

        class Enough(Exception):
            pass
        comb = draft_tree.Comb(3, (10, 20, 30), ((4, 2, 99), (5, 3, 88)), (), (10, 20, 30, 99, 88))
        for text in range(100, 5000), range(3), ():
            ex, *_ = self.host(0)
            got = []
            ex.engram = NS(begin_step=lambda h: got.extend(h) or exec('raise e', dict(e=Enough())))
            with self.assertRaises(Enough):
                ex.run([NS(tokens=Text(text), failed=False)], [[5, *comb.tokens]], True, tree=comb)
            self.assertEqual(got, comb.histories(list(text), 5))

    def test_who_waits_for_the_projections(self):
        """With a draft behind the step they begin before the host has the IDs. Else the other host gets these first."""
        for drafts in True, False:
            ex, seq, log, got, plan = self.host(1)
            plan.drafted, plan.gather = drafts, None
            plan.taps, plan.seed = (NS(submit=lambda name=name: log.append(name)) for name in ('projections', 'windows'))
            with patch.object(executor, '_read_ids', lambda groups, taps: (taps and taps.submit(), log.append('ids')) and [np.array([[7, 8]], np.uint32)]):
                ex.run([seq], [[5, 6]], True)
            self.assertEqual(log[-4:], ['projections', 'ids', ('send', IDS, 40, 11), 'windows'] if drafts else ['ids', ('send', IDS, 40, 11), 'projections', 'windows'])

    def test_the_next_step_begins_with_the_ids(self):
        """If it is certain the host with the vocabulary says so with the IDs, and both begin that step at once. run() goes on behind its first layer, or with another step."""
        for rank in 0, 1:
            for case in 'the same', 'other tokens', 'more rows', 'with logits':
                with self.subTest(rank=rank, case=case):
                    ex, _, log, got, plan = self.host(rank)
                    seqs = [NS(tokens=[1, 2, 3, 4+i], failed=False) for i in range(2)]
                    ex.plans.plans = {(2, True, 'tp4.2048'): plan}
                    plan.drafted, plan.gather, plan.seed, asked = False, NS(submit=lambda: log.append('logits')), None, []
                    ex.certain = lambda ids: asked.append(ids) or True
                    if not rank:
                        ex.link.recv = lambda *a: np.array([7, 8], '<i4').tobytes()+plan.signature+(1).to_bytes(4, 'little')
                    self.assertEqual(ex.run(seqs, [[5], [6]], True), [7, 8])
                    begin = [*([('rows', 2)] if not rank else []), ('stage', 2), 'first part']
                    self.assertEqual((log[-len(begin):], ex.again, asked), (begin, True, [[7, 8]]*rank))
                    self.assertEqual([len(s.tokens) for s in seqs], [5, 5])     # run() adds the IDs
                    if rank:
                        self.assertEqual(got[IDS, 40][-4:], (1).to_bytes(4, 'little'))
                    begun, ex.certain = plan.signature, None
                    if not rank:
                        ex.link.recv = lambda *a: np.array([7, 8], '<i4').tobytes()+plan.signature+bytes(4)
                    log.clear()
                    chunks, full = [[7], [8]], case == 'with logits'
                    if case == 'other tokens':
                        chunks = [[7], [9]]
                    elif case == 'more rows':
                        seqs, chunks = seqs[:1], [[7, 8]]
                    if full:
                        self.enterContext(patch.object(executor.vocab_head, 'read_logits', lambda g: np.zeros((2, 16), 'f')))
                        plan.verify = None
                    try:
                        ex.run(seqs, chunks, True, full)
                    except FloatingPointError:
                        self.assertTrue(full)
                    self.assertEqual('first part' not in log and ('stage', 2) not in log and ('rows', 2) not in log, case == 'the same')
                    self.assertEqual(plan.signature == begun, case == 'the same')
                    self.assertIn('the rest', log)
                    self.assertIsNone(ex.begun)

    def test_the_next_draft_goes_before_the_step_is_written_down(self):
        """All cards wait for it. Only the host with the draft model launches it, behind its message with the IDs, and nothing of the step is open any more."""
        for certain in True, False:
            ex, seq, log, got, plan = self.host(1)
            plan.drafted, plan.gather, plan.seed = True, NS(submit=lambda: None), None
            ex.certain, ex.launch_next = (lambda ids: certain), lambda: log.append(('draft', ex.failed, ex.last_ids))
            ex.last_ids = [1]
            self.assertEqual(ex.run([seq], [[5, 6]], True), [7, 8])
            self.assertEqual(log[-2:], [('send', IDS, 40, 11), ('draft', False, [1])] if certain else ['ids', ('send', IDS, 40, 11)])
            self.assertIsNone(ex.launch_next)

    def test_the_next_block_begins_with_its_draft(self):
        """Both hosts have the proposals at the same time. If nothing is to be decided the cards get the first layer at once, and run() goes on behind it, or with another block."""
        kv_plan.configure(8, 131072)
        self.addCleanup(kv_plan.configure, 1)
        self.enterContext(patch.object(draft_tree, 'WORTH', .2))            # as on four cards
        comb = draft_tree.Comb(3, (10, 20, 30), ((4, 2, 99), (5, 3, 88)), (), (10, 20, 30, 99, 88))
        proposed = patch.multiple(draft_tree, build=lambda *a, **kw: comb, **{name: lambda page: ([10, 20, 30, 40, 50], *[None]*4)[:n]
                                                                          for name, n in (('parse_pairs', 3), ('parse_pairs_top3', 5))})
        for rank in 0, 1:
            for people in 1, 2:
                for case in 'the same', 'other tokens', 'nobody is certain':
                    with self.subTest(rank=rank, people=people, case=case), proposed:
                        ex, _, log, got, plan = self.host(rank)
                        plan.batch = plan.groups[0].g.batch = 6
                        seqs = [sequence([1, 2, 3, 4+i]) for i in range(people)]
                        ex.slots, ex.again, ex.dspark, ex.tree = {s: 5+i for i, s in enumerate(seqs)}, case != 'nobody is certain', True, True
                        ex.plans.plans = NS(get=lambda key: plan)
                        pages = np.zeros((2, 16), '<i4')
                        pages[:, :3], pages[0, 5:11].view('f')[::2] = [[10, 11, 12], [20, 21, 22]], 20.         # the first of them is sure
                        ex.draft_words = NS(read=lambda *shape: pages if shape else [np.zeros(8, 'I')])
                        if people == 1:
                            self.assertEqual(ex.draft_tree(4, 9, 5, slot=5), ([10, 20, 30, 40, 50], comb))
                            blocks, how = [[9, *comb.tokens]], dict(tree=comb)
                        else:
                            ex.micro = 6
                            self.assertEqual(ex.draft_multi([(6, 4, 9), (5, 4, 8)], 3), [[10, 11, 12], [20]])
                            seqs, blocks, how = seqs[::-1], [[9, 10, 11, 12], [8, 20]], dict(group=1)
                        self.assertEqual(log, [] if case == 'nobody is certain' else [*([('rows', 6)] if not rank else []), ('stage', 6), 'first part'])
                        self.assertEqual([len(s.tokens) for s in seqs], [4]*people)
                        before = getattr(plan, 'signature', None)
                        log.clear()
                        if case == 'other tokens':
                            blocks[0][0] = 99
                        ids = np.arange(6, dtype='<i4')
                        ex.link.recv = lambda *a: ids.tobytes()+plan.signature+bytes(4)
                        with patch.object(executor, '_read_ids', lambda *a: [ids[None]]):
                            self.assertEqual(ex.run(seqs, blocks, True, **how), ids.tolist())
                        self.assertTrue(plan.drafts)
                        self.assertEqual('first part' not in log and ('stage', 6) not in log and ('rows', 6) not in log, case == 'the same')
                        self.assertEqual(plan.signature == before, case == 'the same')
                        self.assertIn('the rest', log)
                        self.assertIsNone(ex.begun)

    def test_a_next_step_that_cannot_begin(self):
        """The other host waits for its IDs then."""
        for rank in 0, 1:
            ex, _, log, got, plan = self.host(rank)
            seqs = [NS(tokens=[1, 2, 3, 4+i], failed=False) for i in range(2)]
            ex.plans.plans = {(2, True, 'tp4.2048'): plan}
            plan.drafted, plan.gather, plan.seed, ex.certain = False, NS(submit=lambda: None), None, lambda ids: True
            if not rank:
                ex.link.recv = lambda *a: np.array([7, 8], '<i4').tobytes()+plan.signature+(1).to_bytes(4, 'little')
            begin = plan.early.submit
            plan.early.submit = lambda: begin() if 'the rest' not in log else exec('raise OSError("no")')
            with self.assertRaisesRegex(OSError, 'no'):
                ex.run(seqs, [[5], [6]], True)
            self.assertTrue(ex.failed)
            if rank:
                self.assertEqual(got[IDS, 40], np.array([-1, -1], '<i4').tobytes()+bytes(36))

    def test_a_step_in_one_part_asks_first(self):
        ex, seq, log, got, plan = self.host(0, early=False)
        ex.run([seq], [[5, 6]], True)
        self.assertEqual(log, [('rows', 2), 'logits of the last step', 'plan', ('stage', 2), ('rows for the card', *NGRAMS), ('send', HELLO, 42, 2), ('recv', HELLO, 42, 2), 'the rest',
                               ('recv', IDS, 40, 11)])

    def test_the_other_host_has_another_step(self):
        ex, seq, log, got, plan = self.host(0)
        ex.link.recv = lambda *a: np.array([7, 8], '<i4').tobytes()+b'other'.ljust(36)
        with self.assertRaisesRegex(RuntimeError, 'sequence identities differ'):
            ex.run([seq], [[5, 6]], True)
        self.assertTrue(ex.failed and seq.failed)

    def test_a_step_that_cannot_be_staged(self):
        """Rank 0 waits for IDs, so rank 1 sends some that are none, with no signature."""
        for early in (True, False):
            def fail():
                raise OSError('no')
            ex, seq, log, got, plan = self.host(1, early, fail)
            with self.assertRaisesRegex(OSError, 'no'):
                ex.run([seq], [[5, 6]], True)
            if early:
                self.assertEqual((log[-1], got[IDS, 40]), (('send', IDS, 40, 11), np.array([-1, -1], '<i4').tobytes()+bytes(36)))
            else:
                self.assertEqual((log[-2:], got[HELLO, 42]), ([('send', HELLO, 42, 2), ('recv', HELLO, 42, 2)], bytes(32)))
            self.assertTrue(ex.failed)

    def test_defer_gather_submit_and_flush(self):
        log = []
        s = executor.Step.__new__(executor.Step)
        s.gather = NS(submit=lambda: log.append('gather'))
        s.gather_local = NS(submit=lambda: log.append('local'))
        s.gather_send = NS(submit=lambda: log.append('send'))
        eng = NS(_defer_gather=True, _pending_gather=None)
        eng.flush_logits = lambda: executor.Executor.flush_logits(eng)

        # Replay + full + _defer_gather: runs gather_local now, defers gather_send.
        s.gathered = False
        s.submit_gather(first=False, full=True, engine=eng)
        self.assertEqual(log, ['local'])
        self.assertIs(eng._pending_gather, s.gather_send)
        eng.flush_logits()
        self.assertEqual(log, ['local', 'send'])
        self.assertIsNone(eng._pending_gather)

        # Capture run (first=True): never defers.
        log.clear()
        s.gathered = False
        s.submit_gather(first=True, full=True, engine=eng)
        self.assertEqual(log, ['local', 'send'])
        self.assertIsNone(eng._pending_gather)

        # Non-deferred mode (_defer_gather=False): runs both immediately.
        log.clear()
        eng._defer_gather = False
        s.gathered = False
        s.submit_gather(first=False, full=True, engine=eng)
        self.assertEqual(log, ['local', 'send'])
        self.assertIsNone(eng._pending_gather)

    def test_fast_bf16_embedding_rows_exact(self):
        rng = np.random.default_rng(1214)
        tbl = rng.integers(0, 65536, size=(16, 5120), dtype=np.uint16).astype('<u2')
        eng = executor.Executor.__new__(executor.Executor)
        eng._embed_bf16 = tbl
        got = eng.embedding_rows([3, 0, 15, 3])
        self.assertEqual((got.shape, got.dtype), ((4, 5120), np.uint32))
        expected = np.stack([(tbl[t].astype(np.uint32) << 16) for t in (3, 0, 15, 3)])
        np.testing.assert_array_equal(got, expected)


if __name__ == '__main__':
    unittest.main()
