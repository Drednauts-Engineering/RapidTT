"""Offline continuous-batching engine loop (rapidtt.batch_driver) on two in-process ranks over a real Link, with the
multi-slot ring-faithful toy engine: every concurrent request must produce exactly the tokens (and, sampled, the
logprobs) it produces alone, under staggered arrivals, cancellation, slot reuse, backlog and invalid requests."""
from collections import deque
import random
import signal
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.batch_driver import BATCH_DECISION, COPIED, BatchDriver
from rapidtt.batch_sched import EOS, Live
from rapidtt.host_sampler import SamplingParams
from rapidtt.serve_teardown import Terminated
from rapidtt.v41.reference_model import Sequence
from rapidtt.v41.toy import ToyState
from rapidtt.v41.toy_slots import ToyMultiExecutor

from tests.srv_batch_ranks import BatchRanks


def greedy(rid, n):
    return {'op': 'generate', 'id': rid, 'max_tokens': n, 'mode': 'greedy', 'sampling': {'temperature': 0}}


def sampled(rid, n, seed):
    p = SamplingParams(temperature=0.8, top_p=0.95, seed=seed, logprobs=True, top_logprobs=2)
    return {'op': 'generate', 'id': rid, 'max_tokens': n, 'mode': 'sample', 'sampling': p.to_wire()}


def room(entries, depth):
    """How many proposals each of them gets of a step of eight rows, from a draft that is surer of one than of another."""
    order = sorted(range(len(entries)), key=lambda i: (7*entries[i][1]+i) % 5)
    left, out = 8-len(entries), [0]*len(entries)
    for i in order:
        out[i] = min(depth, left)
        left -= out[i]
    return out


def prompt(i, n):
    return [0] + [(97 * i + 13 * k) % 120000 + 100 for k in range(n - 1)]


REQUESTS = [(greedy('g0', 24), prompt(0, 5)), (greedy('g1', 30), prompt(1, 37)), (sampled('s0', 20, 11), prompt(2, 9)),
            (greedy('g2', 16), prompt(3, 3)), (greedy('g3', 28), prompt(4, 61)), (sampled('s1', 26, 12), prompt(5, 18)),
            (greedy('g4', 12), prompt(6, 2)), (greedy('g5', 40), prompt(7, 25)), (greedy('g6', 9), prompt(8, 90)),
            (sampled('s2', 14, 13), prompt(9, 4))]


def alone(requests, **toy):
    """Reference: each request served on its own (B=1 batches, a fresh pair of ranks per request set)."""
    ranks = BatchRanks(max_batch=8, eos=False, **toy)
    out, ready = {}, 1
    for header, p in requests:
        ranks.wait_barrier(ready)
        ranks.barrier_send(header, p)
        ready += 1
        ranks.wait_done([header['id']])
        out[header['id']] = (ranks.tokens(header['id']), ranks.logprobs(header['id']), ranks.done(header['id']))
    ranks.shutdown(ready)
    return out


class Streaming(unittest.TestCase):
    def test_stop_after_agreement(self):
        """The other host may already be waiting for this tick's vocabulary exchange."""
        for rank in 0, 1:
            link = NS(rank=rank, source=None)
            driver = BatchDriver(ToyMultiExecutor.create(link), link)
            driver.reqs['r'] = NS(live=NS(pending=0))
            driver._agreed = True
            driver.teardown.signal = signal.SIGHUP
            with patch.object(driver, 'tick') as tick, self.assertRaises(Terminated):
                driver.batch_loop()
            tick.assert_called_once_with()

    def test_tokens_do_not_wait(self):
        """At the next tick the frontend already has every token of the last one, even when nobody joins or leaves."""
        # Repeat the last token. Alone, the real lookup can copy seven at a time from the prompt. In a group the toy drafts one each.
        def drafts(model, entries, depth):
            return [[last]*n for (slot, pos, last), n in zip(entries, room(entries, depth))]

        with (patch.object(ToyState, 'logits', lambda state, h, token: np.arange(128) == token),
              patch.multiple(ToyMultiExecutor, draft_block=5, draft_multi=drafts, is_recorded=lambda *a, **kw: True)):
            ranks = BatchRanks()
            ranks.wait_barrier(1)
            for rank in ranks.r:
                rank.driver.dspark_multi = True
            driver, late = ranks.r[1].driver, []
            tick = driver.tick

            def check():
                for rid, req in driver.reqs.items():
                    if ranks.tokens(rid) != req.live.generated:
                        late.append((rid, len(req.live.generated)))
                tick()

            group = {f'r{i}': 100+i for i in range(4)}
            with patch.object(driver, 'tick', check):
                ranks.barrier_send(greedy('solo', 97), [110]*16)
                ranks.wait_done(['solo'])
                ranks.wait_barrier(2)
                with ranks.barrier:     # wake both ranks only when the entire group is in the FIFO
                    for rid, token in group.items():
                        ranks.fifo_send(greedy(rid, 97), [token]*2)
                ranks.wait_done(group)
                ranks.shutdown(2)
        self.assertEqual(late, [])
        for rid, token in dict(solo=110, **group).items():
            self.assertEqual(ranks.tokens(rid), [token]*97)
            proposals = [e['p'] for e in ranks.events(rid) if e['ev'] == 'tok']
            self.assertGreater(proposals.count(COPIED if rid == 'solo' else 2), 10)


class BatchDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = alone(REQUESTS)

    def check_parity(self, ranks, ids):
        for rid in ids:
            with self.subTest(rid=rid):
                tokens, lps, done = self.ref[rid]
                self.assertEqual(ranks.tokens(rid), tokens)
                self.assertEqual(ranks.logprobs(rid), lps)
                self.assertEqual(ranks.done(rid)['finish'], done['finish'])
                self.assertEqual(ranks.done(rid)['n'], done['n'])

    def test_concurrent_and_staggered_requests_match_alone(self):
        ranks = BatchRanks(max_batch=8, eos=False, step_delay=0.002)
        ranks.wait_barrier(1)
        (h0, p0), *rest = REQUESTS
        ranks.barrier_send(h0, p0)
        for i, (h, p) in enumerate(rest):
            if i in (3, 6):
                time.sleep(0.05)             # staggered: these join an already running batch
            ranks.fifo_send(h, p)
        ranks.wait_done([h['id'] for h, _ in REQUESTS])
        self.check_parity(ranks, [h['id'] for h, _ in REQUESTS])
        runs = ranks.r[1].model.runs
        widths = [len(set(slots)) for _, slots, _, _ in runs]
        self.assertGreaterEqual(max(widths), 4, 'requests never shared a step')
        # mixed decode + chunked prefill rows inside one group
        self.assertTrue(any(n <= 8 and len(set(slots)) > 1 and len(slots) > len(set(slots))
                            for n, slots, _, _ in runs))
        # sampled and greedy rows shared steps (full-logits steps contain greedy rows too)
        self.assertTrue(any(full and len(set(slots)) > 1 for _, slots, _, full in runs))
        ranks.wait_barrier(2)            # rank 0 applies the last tick after rank 1 reported 'done'
        self.assertEqual(len(ranks.r[0].model.slots), 0)
        self.assertEqual(len(ranks.r[1].model.slots), 0)
        ranks.shutdown(2)

    def test_cancel_backlog_slot_reuse_and_invalid(self):
        ranks = BatchRanks(max_batch=3, eos=False, step_delay=0.002)
        ranks.wait_barrier(1)
        long = greedy('long', 400)
        ranks.barrier_send(long, prompt(20, 6))
        bad = greedy('bad', 2048)          # prompt + max_tokens exceeds the 2048 context
        ranks.fifo_send(bad, prompt(21, 10))
        for h, p in REQUESTS[:6]:
            ranks.fifo_send(h, p)
        time.sleep(0.05)
        ranks.stop('long')
        ids = [h['id'] for h, _ in REQUESTS[:6]]
        got = ranks.wait_done(['long', 'bad'] + ids)
        self.assertEqual(got['long']['finish'], 'cancelled')
        self.assertLess(got['long']['n'], 400)
        self.assertEqual(got['bad']['ev'], 'error')
        self.check_parity(ranks, ids)
        slots = {s for _, ss, _, _ in ranks.r[1].model.runs for s in ss}
        self.assertLessEqual(len(slots), 3)            # at most max_batch slots, reused by later requests
        self.assertTrue(all(len(set(ss)) <= 3 for _, ss, _, _ in ranks.r[1].model.runs))
        ranks.shutdown(2)

    def test_the_next_step_begins_with_the_ids(self):
        """While nobody comes or goes the rank with the IDs says so with them. Then both begin the next step before they write down the tokens, and send no decision. If it is wrong, a step has
        begun for nobody, and nothing else happens."""
        greedy_ones = [(h, p) for h, p in REQUESTS if h['mode'] == 'greedy']
        for wrong in False, True:
            with self.subTest(wrong=wrong):
                ranks = BatchRanks(max_batch=4, eos=False, step_delay=0.002)
                driver, sent = ranks.r[1].driver, []
                if wrong:
                    dice = random.Random(3)
                    driver._certain = lambda run: lambda ids: len(run) == len(ids) and dice.random() < .7
                send = driver.link.send
                driver.link.send = lambda kind, layer, *a: (sent.append(layer), send(kind, layer, *a))[1]
                ranks.wait_barrier(1)
                ranks.barrier_send(greedy('long', 300), prompt(20, 6))
                for i, (h, p) in enumerate(greedy_ones):
                    if i in (2, 5):
                        time.sleep(0.05)
                    ranks.fifo_send(h, p)
                ids = [h['id'] for h, _ in greedy_ones]
                ranks.wait_done(ids)
                time.sleep(0.05)
                ranks.stop('long')
                got = ranks.wait_done(['long'])
                self.assertEqual(got['long']['finish'], 'cancelled')
                self.assertLess(got['long']['n'], 300)
                self.check_parity(ranks, ids)
                ranks.wait_barrier(2)
                first, second = (r.model.ahead for r in ranks.r)
                self.assertEqual(first, second)
                self.assertGreater(sum(first), 20)
                self.assertEqual(all(first), not wrong)
                steps = len(ranks.r[1].model.runs)
                self.assertLess(sent.count(BATCH_DECISION), steps+3-len(first)//2)
                ranks.shutdown(2)

    def test_who_is_certain_of_a_draft_asks_for_it(self):
        """The rank with the IDs says so behind drafted blocks, too, and what it launches then goes in one piece (Draft.confirm). So that is the next thing that both ranks ask for, whoever comes, hangs
        up or ends: the cards of one host would wait for those of the other one otherwise. And there is no decision to send."""
        long = greedy('long', 300), prompt(20, 6)
        halt = {**greedy('halt', 40), 'sampling': dict(temperature=0, stop_token_ids=[self.ref['g5'][0][13]])}, prompt(7, 25)      # the text of g5
        texts = {**self.ref, **alone([long]), 'halt': self.ref['g5']}
        everybody = [(h, p) for h, p in REQUESTS if h['mode'] == 'greedy']+[halt]+REQUESTS[2:3]
        for paged in False, True:
            wrong, kept = [], []

            def propose(model, slot, pos, depth):
                """The next tokens, and one of five is another one."""
                driver = next(r.driver for r in ranks.r if r.model is model)
                req = next(r for r in driver.reqs.values() if model.slots.get(r.live.seq) == slot)
                text = [*req.prompt, *texts[req.rid][0], *[100]*8]
                return [t+(i % 5 == 0) for i, t in enumerate(text[pos+1:pos+1+depth], pos)]

            def launch(model, *what):
                if model.failed:            # Executor.draft_ahead() does nothing then
                    wrong.append((model.link.rank, 'behind a step that is not over', what))
                if model.again:
                    model.promise = what

            def asked(model, *what):
                promise, model.promise = model.promise, None
                if promise:
                    kept.append(model.link.rank)
                    if promise != what:
                        wrong.append((model.link.rank, promise, what))

            def run(model, *a, plain=ToyMultiExecutor.run, **kw):
                asked(model, 'nothing')
                return plain(model, *a, **kw)
            patches = dict(
                draft_block=5, run=run, is_recorded=lambda model, rows, group, short=False: True,
                draft_ahead=lambda model, pos, history, slot=None: launch(model, pos, history[-1], slot),
                draft_tree=lambda model, pos, token, limit, slot=0: (asked(model, pos, token, slot), (propose(model, slot, pos, limit), None))[1],
                draft_multi_ahead=lambda model, entries, depth: launch(model, entries, depth),
                draft_multi=lambda model, entries, depth: (asked(model, entries, depth), [propose(model, slot, pos, n) for (slot, pos, _), n in zip(entries, room(entries, depth))])[1])
            with self.subTest(paged=paged), patch.multiple(ToyMultiExecutor, **patches):
                ranks = BatchRanks(max_batch=4, eos=False, step_delay=0.002, **dict(pool_tokens=1 << 16) if paged else {})
                ranks.wait_barrier(1)
                for r in ranks.r:
                    r.model.promise, r.model.short_limit, r.driver.dspark_multi, r.driver._reuse_prefill_plans = None, 64, True, paged
                driver, sent = ranks.r[1].driver, []
                send = driver.link.send
                driver.link.send = lambda kind, layer, *a: (sent.append(layer), send(kind, layer, *a))[1]
                ranks.barrier_send(*long)
                for i, (h, p) in enumerate(everybody):
                    if i in (1, 2, 5):
                        time.sleep(0.05)
                    ranks.fifo_send(h, p)
                ranks.wait_done([h['id'] for h, _ in everybody])
                end = time.monotonic()+20
                while kept.count(1) < 20 and time.monotonic() < end:
                    time.sleep(0.002)
                ranks.stop('long')
                self.assertEqual(ranks.wait_done(['long'])['long']['finish'], 'cancelled')
                self.check_parity(ranks, [h['id'] for h, _ in everybody if h['id'] != 'halt' and h['mode'] == 'greedy'])      # drafts take other random numbers
                self.assertEqual((ranks.tokens('halt'), ranks.done('halt')['finish']), (self.ref['g5'][0][:14], 'stop'))
                ranks.wait_barrier(2)
                self.assertEqual((wrong, [r.model.promise for r in ranks.r]), ([], [None, None]))
                self.assertEqual(kept.count(0), kept.count(1))
                self.assertGreaterEqual(kept.count(1), 20)
                self.assertLess(sent.count(BATCH_DECISION), len(ranks.r[1].model.runs)+3-kept.count(1))
                ranks.shutdown(2)

    def test_what_makes_the_next_step_certain(self):
        ranks = BatchRanks(max_batch=2, eos=True)
        ranks.wait_barrier(1)
        driver, pool = ranks.r[1].driver, NS(needed_pages=lambda n: -(-n//4), pages_of=lambda slot: [0]*slot)
        lives = [Live(NS(rid=str(i), stop_ids={7}), [1, 2, 3], 5, Sequence()) for i in range(2)]
        for live in lives:
            live.seq.tokens = [1, 2]                                    # the step feeds the third one, and the next step the ID
        run, people = [(live, 1) for live in lives], {live.key.rid: live.key for live in lives}

        def asked(ids=(3, 4), who=driver):
            says = who._certain(run)
            return None if says is None else says(list(ids))
        driver.reqs = ranks.r[0].driver.reqs = people
        self.assertEqual((asked(), asked((3, 7)), asked((EOS, 4))), (True, False, False))
        self.assertIsNone(asked(who=ranks.r[0].driver))                 # it hears it with the IDs
        lives[0].eos = False
        self.assertEqual((asked((EOS, 4)), asked((4, EOS))), (True, False))
        for what, value, want in (('backlog', deque([1]), True), ('swapped', deque([1]), None), ('_reading', object(), None), ('_dspark', True, None), ('_limit', 4, True), ('_limit', 3, None),
                                  ('reqs', {**people, '2': None}, None), ('teardown', NS(stop_requested=True), False)):
            with self.subTest(what, value=value), patch.object(driver, what, value):
                self.assertEqual(asked(), want)
        with patch.object(driver, 'backlog', deque([1])), patch.object(driver, 'max_batch', 3):
            self.assertIsNone(asked())                                  # there is a place for him
        with patch.object(driver, 'paged_kv', pool):
            for slot, want in (None, None), (0, None), (1, True):       # no slot yet, no page for the next row, one
                with patch.object(driver.model, 'slots', {live.seq: slot for live in lives if slot is not None}):
                    self.assertEqual(asked(), want)
        with patch.object(driver.control, 'stopped', {'1': None}):
            self.assertIsNone(asked())
        with patch.object(driver.control, 'news', lambda: True):        # somebody comes or hangs up while the cards compute
            self.assertFalse(asked())
        for tokens, generated in ([1], []), ([1, 2, 3, 1, 1, 1], [1]*4):    # the prompt goes on behind this row; his last token
            with patch.object(lives[1].seq, 'tokens', tokens), patch.object(lives[1], 'generated', generated):
                self.assertIsNone(asked())
        driver.reqs = ranks.r[0].driver.reqs = {}
        ranks.shutdown(1)

    def test_idle_then_fifo_wake(self):
        """Nobody runs. The second prompt is longer than a pipe, so it cannot be written before rank 1 reads it."""
        ranks = BatchRanks(max_batch=4, eos=False)
        ranks.wait_barrier(1)
        h, p = REQUESTS[0]
        ranks.barrier_send(h, p)
        ranks.wait_done([h['id']])
        ranks.wait_barrier(2)                          # batch drained: both ranks back at READY
        h2, p2 = REQUESTS[1]
        for header, ids in (greedy('far', 5), prompt(40, 40000)), (h2, p2):
            writer = threading.Thread(target=ranks.fifo_send, args=(header, ids), daemon=True)
            writer.start()
            writer.join(30)
            self.assertFalse(writer.is_alive(), 'the writer and the ranks wait for each other')
        got = ranks.wait_done(['far', h2['id']])
        self.assertEqual(got['far']['ev'], 'error')    # beyond the 2048 context
        self.check_parity(ranks, [h['id'], h2['id']])
        ranks.shutdown(2)

    def test_cancel_before_admission(self):
        ranks = BatchRanks(max_batch=1, eos=False, step_delay=0.002)
        ranks.wait_barrier(1)
        ranks.barrier_send(greedy('first', 60), prompt(30, 4))
        ranks.fifo_send(greedy('queued', 10), prompt(31, 4))
        ranks.stop('queued')
        got = ranks.wait_done(['first', 'queued'])
        self.assertEqual(got['queued']['finish'], 'cancelled')
        self.assertEqual(got['queued']['n'], 0)
        self.assertEqual(got['first']['finish'], 'length')
        ranks.shutdown(2)


if __name__ == '__main__':
    unittest.main()
