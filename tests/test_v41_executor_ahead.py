"""What the host does ahead: the rows of the n-gram table, controls, and the check of the logits. CPU only.

- n-grams: all keys at once equal model.engram_ids (with the real hash and with a small one).
- The check of the rank with the vocabulary head (late_logits.Verify, Step.execute, lookup.graph_greedy): the draft is queued before the
  logits of the last block are read, the read before the writes of the next block, the check before the next IDs. Outputs, logits and counts
  equal a run without this. The last block waits for its own check. A bad block raises FloatingPointError before any of its outputs."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.link import IDS
from rapidtt.lookup import graph_greedy
from rapidtt.spec import NGRAM
from rapidtt.v41 import engram as eng, late_logits
from rapidtt.v41.executor import Step
from rapidtt.v41.greedy import VOCAB
from rapidtt.v41.reference_model import Sequence, engram_ids
from tests import test_v41_engram as plan
from tests.fake_engine import drafts
from tests.test_lookup import engine as lookup_engine

def histories(rng, n, vocab, short=True):
    out = []
    for _ in range(n):
        length = int(rng.integers(0 if short else 4, 7))
        out.append(rng.integers(vocab, size=length).tolist())
    return out


class Codes(unittest.TestCase):
    def test_many_histories_at_once(self):
        for hash in (NGRAM, plan.HASH):
            codes, rng = eng._Codes(hash), np.random.default_rng(1214)
            hs = histories(rng, 4000, len(hash.tokens))
            for layer in (1, 14):
                self.assertEqual(codes(layer, hs).tolist(), [engram_ids(hash, layer, h) for h in hs])
        # The products of the real table stay below 2**63: the uint64 pass is exact with margin.
        self.assertLess(max(NGRAM.tokens)*max(map(max, NGRAM.factors.values())), 1 << 63)
        with self.assertRaisesRegex(ValueError, 'exact uint64 range'):
            eng._Codes(replace(plan.HASH, factors=dict.fromkeys((1, 14), [1 << 60]*4)))


class LookAhead(unittest.TestCase):
    """What the controls of the next step need is there when it comes: a step of 8 people, blocks of several, and one with a draft of 5 behind any row."""

    def test_the_next_steps_have_their_phases(self):
        from rapidtt.v41 import executor as ex
        from rapidtt.v41.reference_attention import phases, turns
        for positions, slots, most, following in (
                (range(100, 800, 100), range(7), 1, [([p+1 for p in range(100, 800, 100)], range(7))]),
                ([40, 41, 90, 91], [3, 3, 5, 5], 1, [([a, a+1, b, b+1], [3, 3, 5, 5]) for a in (41, 42) for b in (91, 92)]),
                ([40, 41, 42, 90], [3, 3, 3, 5], 5, [([*range(a, a+n), *range(91, 97-n)], [3]*n+[5]*(6-n)) for a in (41, 42, 43) for n in range(1, 6)]),
                (range(40, 46), [2]*6, 5, [(range(a, a+n), [2]*n) for a in range(41, 47) for n in (5, 6, 8)])):
            turns.cache_clear()
            ex._look_ahead(positions, slots, most)
            misses = turns.cache_info().misses
            for at, who in following:
                data = ex.controls(list(at), list(who), 1 << 19)
                for row, pos in zip(data, at):
                    want = np.concatenate([x for q, c, i in ((pos, False, False), (pos, True, False), (pos-1, True, False)) for x in phases(q, c, i)])
                    np.testing.assert_array_equal(row[16:208].view('f'), want.astype('f'))
            self.assertEqual(turns.cache_info().misses, misses)


# ------------------------------------------------------------------------------------------ deferred verify
class LogTT:
    """Device-to-host copies resolve at event_synchronize; every call is logged."""
    float32 = 'f'

    def __init__(self, log):
        self.log = log

    def Tensor(self, data, dtype):
        return NS(buf=np.array(data), to_numpy=None)

    def copy_device_to_host_tensor(self, src, host, blocking):
        assert not blocking
        self.log.append(('read', src.tag))
        host.src = src
        host.to_numpy = lambda: host.buf

    def record_event(self, device):
        return NS(device=device)

    def event_synchronize(self, event):
        self.log.append(('sync',))
        for h in getattr(self, 'pending', []):
            h.buf[...] = h.src.values
        self.pending = []

    def __getattr__(self, name):
        raise AttributeError(name)


class LoggingTT(LogTT):
    def copy_device_to_host_tensor(self, src, host, blocking):
        super().copy_device_to_host_tensor(src, host, blocking)
        self.pending = getattr(self, 'pending', []) + [host]


def logits_for(ids):
    x = np.zeros((len(ids), VOCAB), np.float32)
    x[np.arange(len(ids)), ids] = 1
    return x


def fake_groups(tt, ids, tag, values=None):
    logits = NS(shape=(len(ids), VOCAB), tag=tag, values=logits_for(ids) if values is None else values)
    return [NS(logits=logits, g=NS(tt=tt, device='r1c0'), edges=NS(direct=None))]


class VerifyUnit(unittest.TestCase):
    def test_order_errors_and_late_flush(self):
        log = []
        tt = LoggingTT(log)
        v = late_logits.Verify()
        a = v.hold(fake_groups(tt, [3, 4], 'a'), [3, 4])
        with self.assertRaisesRegex(RuntimeError, 'neither read nor taken'):
            v.hold(fake_groups(tt, [5], 'x'), [5])
        v.enqueue()
        v.resolve()
        b = v.hold(fake_groups(tt, [5], 'b'), [5])
        np.testing.assert_array_equal(v.take(a), logits_for([3, 4]))
        with self.assertRaisesRegex(RuntimeError, 'out of order'):
            v.take(a)
        np.testing.assert_array_equal(v.take(b), logits_for([5]))          # late: read and checked here
        self.assertEqual(log, [('read', 'a'), ('sync',), ('read', 'b'), ('sync',)])
        bad = v.hold(fake_groups(tt, [6], 'c', values=logits_for([7])), [6])
        v.enqueue()
        v.resolve()
        with self.assertRaisesRegex(FloatingPointError, 'graph argmax mismatch'):
            v.take(bad)
        nan = logits_for([2])
        nan[0, 9] = np.nan
        t = v.hold(fake_groups(tt, [2], 'd', values=nan), [2])
        with self.assertRaisesRegex(FloatingPointError, 'graph argmax mismatch'):
            v.take(t)
        # A read not queued before the next step's check is never taken from a reused buffer.
        t = v.hold(fake_groups(tt, [2], 'e'), [2])
        v.resolve()
        with self.assertRaisesRegex(RuntimeError, 'not queued in time'):
            v.take(t)
        t = v.hold(fake_groups(tt, [2], 'f'), [2])
        v.enqueue()
        v.drop()
        self.assertEqual(v.tickets, [])
        self.assertEqual(log[-1], ('sync',))


class ExecuteVerify(unittest.TestCase):
    def step(self, tt, ids, log, first=False):
        s = Step.__new__(Step)
        s.batch, s.predict, s.hold, s.early = len(ids), True, [], None
        s.commands = Mock(submit=Mock(side_effect=lambda: log.append(('submit',)) or first))
        out = np.asarray(ids, np.uint32).reshape(1, -1)
        group = fake_groups(tt, ids, 'step')[0]
        group.ids = NS(cpu=lambda blocking: log.append(('ids',)) or NS(to_numpy=lambda: out))
        values = logits_for(ids)
        group.logits.cpu = lambda: log.append(('sync-read',)) or NS(to_numpy=lambda: values)
        s.groups = [group]
        return s

    def engine(self, rank, verify):
        link = Mock(rank=rank)
        return NS(device=None, link=link, prefetch_queue=(), record_routes=False, verify=verify, plans=Mock(),
                  recorded=0, replays=0), link

    def test_rank1_holds_after_resolving_the_previous_block(self):
        log = []
        tt = LoggingTT(log)
        verify = late_logits.Verify()
        previous = verify.hold(fake_groups(tt, [8], 'prev'), [8])
        verify.enqueue()
        e, link = self.engine(1, verify)
        s = self.step(tt, [3, 4, 5], log)
        with patch.object(verify, 'resolve', wraps=verify.resolve) as resolve:
            resolve.side_effect = lambda: log.append(('resolve',)) or late_logits.Verify.resolve(verify)
            ticket = s.execute(e, True)
        self.assertTrue(verify.is_ticket(ticket))
        self.assertEqual(link.send.call_args.args[:3], (IDS, 40, 3+9))              # the signature, and whether the next step has begun
        self.assertEqual(np.frombuffer(link.send.call_args.args[3], '<i4').tolist(), [3, 4, 5]+[0]*9)
        self.assertNotIn(('sync-read',), log)
        self.assertLess(log.index(('submit',)), log.index(('resolve',)))
        self.assertLess(log.index(('resolve',)), log.index(('ids',)))
        np.testing.assert_array_equal(verify.take(previous), logits_for([8]))
        self.assertEqual(e.last_ids, [3, 4, 5])

    def test_capture_step_and_no_verify_read_synchronously(self):
        for verify, first in ((late_logits.Verify(), True), (None, False)):
            log = []
            e, link = self.engine(1, verify)
            s = self.step(LoggingTT(log), [1, 2], log, first=first)
            s.commands.capture = Mock()
            out = s.execute(e, True)
            np.testing.assert_array_equal(out, logits_for([1, 2]))
            self.assertIn(('sync-read',), log)


class DeferredGreedy(unittest.TestCase):
    """graph_greedy on rank 1 with Step.execute's deferral (the fixture plan holds a Verify ticket)."""

    def run_greedy(self, defer):
        log, clock = [], [0.0]
        tt = LoggingTT(log)
        e, s = lookup_engine(1, micro=8), Sequence()
        e.reserve([s])
        s.tokens, last, metrics = [0, 3, 4, 5], [3], {}
        plans = e.plans
        execute = plans.execute

        def staged(engine, histories, positions, slots):
            log.append(('stage', positions[0]))
            plans.positions.append(positions)
            plans.histories.append(histories)
        plans.stage = staged

        def run(engine, full):
            clock[0] += 10
            logits = execute(engine, full)
            if defer and engine.verify is not None:
                engine.verify.resolve()
                return engine.verify.hold(fake_groups(tt, engine.last_ids, positions_tag(plans), logits),
                                          engine.last_ids)
            return logits

        def positions_tag(p):
            return p.positions[-1][0]
        plans.execute = run
        drafts(e, dspark=True)
        e.draft = NS(discard=lambda: None)
        e.draft_ahead = lambda pos, history, slot: log.append(('launch', pos))
        e.draft_proposal = lambda pos, token, limit: (log.append(('propose', pos)) or [token+1, token+2, 99, 99, 99])
        out = []
        with patch('rapidtt.lookup.time.monotonic', lambda: clock[0]):
            for rows, ids, logits, seconds in graph_greedy(e, [s], last, 12, 5, (), metrics, False):
                out.append((ids, logits.argmax(axis=1).tolist(), seconds, dict(metrics)))
                log.append(('emit', ids[0]))
                clock[0] += 1
        return out, log, e

    def test_same_outputs_order_and_timing(self):
        ref, _, _ = self.run_greedy(False)
        out, log, e = self.run_greedy(True)
        self.assertEqual([(o[0], o[1]) for o in out], [(o[0], o[1]) for o in ref])
        keys = ('block_offset', 'block_emitted', 'proposed', 'drafted', 'wire_bytes', 'block_rows', 'emitted_by_row')
        self.assertEqual([{k: o[3].get(k) for k in keys} for o in out], [{k: o[3].get(k) for k in keys} for o in ref])
        self.assertIsNone(e.verify)
        stages = [i for i, ev in enumerate(log) if ev[0] == 'stage']
        self.assertGreaterEqual(len(stages), 3)
        for k in range(1, len(stages)):
            # Block k's span: its staging (and HELLO), then exactly one read -- of block k-1 -- then the check
            # of that read while block k runs (the last span also holds the last block's own read).
            end = stages[k+1] if k+1 < len(stages) else len(log)
            span = log[stages[k]:end]
            kinds = [ev[0] for ev in span]
            self.assertEqual(kinds.count('read'), 1 + (k == len(stages)-1), span)
            read = kinds.index('read')
            self.assertEqual(span[read][1], log[stages[k-1]][1])
            self.assertEqual(kinds[read+1], 'sync')
            # A drafted block's proposal (and so its launch) came before its staging and that read.
            if 'propose' in [ev[0] for ev in log[stages[k-1]:stages[k]]]:
                self.assertIn('launch', [ev[0] for ev in log[stages[k-1]:stages[k]]])
        last_read = max(i for i, ev in enumerate(log) if ev[0] == 'read')
        self.assertGreater(last_read, stages[-1])          # the last block's own read, at the end
        self.assertEqual(log[last_read][1], log[stages[-1]][1])
        first_emit = next(i for i, ev in enumerate(log) if ev[0] == 'emit')
        self.assertGreater(first_emit, stages[1])


if __name__ == '__main__':
    unittest.main()
