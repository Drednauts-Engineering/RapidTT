"""The single-request server feeds a long prompt in pieces of 256 rows, on recorded plans only.

serve_worker.main runs the REAL ``rapidtt.run.engine`` with the production engine flags; only device-facing constructors
are stand-ins (Store, Resident, Fabric link, weight preload, Executor.__init__, the plan objects). Checked:
* warm-up: exactly the 12 verifier plans;
* a long prompt: every piece of 256 rows runs as B8 steps, the remainder on B8/B7/B1, and no plan is built or evicted
  during requests;
* a prefix-cached follow-up prefills only its new tokens, in the pieces of a fresh prompt;
* a stop arriving during a piece cancels the request at the end of that piece (mid-prefill abort);
* the end: what is closed, in which order.
"""
import io
import json
import os
import tempfile
import unittest
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import patch

from rapidtt import run, serve_worker
from rapidtt.link import Link
from rapidtt.v41 import draft_graph, executor, fabric, card_weights, expert_loading, expert_store, weight_shares
from rapidtt.worker_proto import EVENT, encode_request
from tests.fake_engine import drafts, layout

EOS = 1
FLAGS = ['--dspark']


class FakeLink:
    """Rank 1's engine link in one process: every receive returns the frame just sent (the peer agrees)."""
    agree = Link.agree

    def __init__(self, rank, source):
        self.rank, self.source, self.step, self.sent, self.received = rank, source, 0, 0, 0
        self.last, self.frames, self.tt, self.log = b'', [], None, []

    def initialize(self):
        pass

    def connect(self, device):
        self.device = device

    def send(self, kind, layer, count, *bufs):
        self.last = b''.join(bytes(b) for b in bufs)
        self.frames.append(('send', kind, layer))

    def recv(self, kind, layer, count, size, minimum=None):
        self.frames.append(('recv', kind, layer))
        return memoryview(self.last)

    def stats(self):
        return {}

    def close(self, success):
        self.log.append(f'link {success}')

    def drained(self):
        pass


class FakeResident:
    """Attributes run.engine and Executor.run read from the device; no TT-NN."""

    def __init__(self, store, chunked, log):
        self.budgets, self.supply_plan, self.pin_bytes, self.used, self.bank, self.load_seconds = (0, 0), {}, 0, 0, {}, 0.0
        self.log, self.cards = log, ['0', '1']
        self.tt = NS(synchronize_device=lambda card: self.log.append(f'drain {card}'),
                     distributed_context_barrier=lambda: self.log.append('barrier'))

    def stats(self):
        return {}

    def close(self, meet):
        meet()
        self.log.append('cards')


class Plan:
    drafted = True

    def __init__(self, test, batch, predict):
        self.test, self.batch, self.predict = test, batch, predict

    def stage(self, engine, histories, positions, slots):
        self.test.staged.append((positions[0], self.batch, self.predict))
        if any(77777 in h for h in histories) and self.test.cancel_fd is None:
            # The client of request 'pf' disconnects while its first piece runs.
            self.test.cancel_fd = os.open(self.test.fifo, os.O_WRONLY | os.O_NONBLOCK)
            os.write(self.test.cancel_fd, b'stop pf\n')

    def execute(self, engine, full):
        if self.predict:
            engine.last_ids = [5] * self.batch
        return None


class Plans:
    """Counts builds."""

    def __init__(self, test):
        self.test, self.plans, self.builds, self.drops, self.dual = test, {}, {}, {}, False

    def get(self, engine, key, build):
        if key not in self.plans:
            self.builds[key] = self.builds.get(key, 0) + 1
            self.plans[key] = Plan(self.test, *key[:2])
        return self.plans[key]

    def _pools(self):
        return None

    def _sync(self):
        pass

    def close(self):
        pass


class Server(unittest.TestCase):
    def setUp(self):
        self.staged, self.built = [], {}
        self.cancel_fd = None
        self.tmp = tempfile.TemporaryDirectory()
        self.fifo = os.path.join(self.tmp.name, 'control.fifo')

    def tearDown(self):
        if self.cancel_fd is not None:
            os.close(self.cancel_fd)
        self.tmp.cleanup()

    def serve(self, requests):
        test = self

        def init(self, store, link, device, *, draft, ids_only, plans, images):
            test.built.update(ids_only=ids_only, draft=draft)
            layout(self)
            self.store, self.link, self.device, self.failed = store, link, device, False
            drafts(self, dspark=draft)
            self.storage, self.engram, self.prefetch_queue, self.prefetched = NS(slots=1), None, (), None
            self.slots, self.plans = __import__('weakref').WeakKeyDictionary(), Plans(test)
            test.plans = self.plans
            self.recorded = self.replays = self.input_rows = 0

        source = io.BytesIO(b''.join(encode_request(h, p) for h, p in requests) + encode_request({'op': 'shutdown'}))
        link = FakeLink(1, source)
        err = io.StringIO()
        argv = [*FLAGS, '--warmup', 'auto', '--rank', '1', '--control', self.fifo, '--release-timeout', '5']
        with patch.object(executor.Executor, '__init__', init), \
                patch.object(executor.Executor, 'stats', lambda self: {}), \
                patch.object(executor.Executor, 'close', lambda self: link.log.append('engine')), \
                patch.object(executor.gc_quiet, 'retired', lambda: None), \
                patch('rapidtt.v41.release_weights.Store'), \
                patch.object(card_weights, 'Resident', partial(FakeResident, log=link.log)), \
                patch.object(fabric.Fabric, 'stdio', staticmethod(lambda *a: link)), \
                patch.object(expert_store, 'attach', lambda dev, rank: None), patch.object(draft_graph, 'reserve_l1', lambda dev: None), \
                patch.object(expert_loading, 'preload', lambda link, dev: None), \
                patch.object(weight_shares, 'distribute', lambda dev, link: None), \
                patch('sys.stderr', err):
            rc = serve_worker.main(argv, process=False)
        events = [json.loads(line[len(EVENT):]) for line in err.getvalue().splitlines() if line.startswith(EVENT)]
        return rc, events, err.getvalue(), link

    def test_long_prompts_run_in_pieces_on_the_recorded_plans(self):
        long = [0] + [1000 + i % 50000 for i in range(1999)]              # 1,999 prefill rows: 7 x 256 + 207
        follow = long + [5] + [2000 + i for i in range(700)]                # turn 2 extends turn 1 (+ its output)
        cancel = [0, 77777] + [3000 + i for i in range(1500)]
        rc, events, log, link = self.serve([({'op': 'generate', 'id': 'long', 'max_tokens': 1}, long),
                                            ({'op': 'generate', 'id': 'next', 'max_tokens': 1}, follow),
                                            ({'op': 'generate', 'id': 'pf', 'max_tokens': 4}, cancel)])
        self.assertEqual(rc, 0, log[-3000:])
        self.assertEqual((self.built['ids_only'], self.built['draft']), (True, True))
        ready = next(e for e in events if e.get('ev') == 'ready')
        self.assertEqual((ready['info']['executor'], ready['info']['warm']), ('rapidtt.v41.executor.Executor', True), ready)
        keys = set(self.plans.plans)
        self.assertEqual(len(keys), 12, keys)                               # 6 widths x short / medium index
        done = {e['id']: e for e in events if e.get('ev') == 'done'}
        self.assertEqual((done['long']['finish'], done['long']['cached'], done['long']['reason']), ('length', 0, 'empty'))
        self.assertEqual((done['next']['reason'], done['next']['cached']), ('extend', 2000))
        # The stop arrived during the first piece: the request ends there.
        self.assertEqual((done['pf']['finish'], done['pf']['n'], done['pf']['reason']), ('cancelled', 0, 'unsafe'))
        runs = self.staged[24:]                                             # after the 24 warm-up steps
        ends = [i+1 for i, (_, _, predict) in enumerate(runs) if predict]
        one, two, stopped = runs[:ends[0]], runs[ends[0]:ends[1]], runs[ends[1]:]
        full = lambda first, last: [(p, 8, False) for p in range(first, last, 8)]
        # 1,999 rows: seven pieces of 256, then 207 = 7 + 25 x 8. The last prompt token is the first decode step.
        self.assertEqual(one, [*full(0, 1792), (1792, 7, False), *full(1799, 1999), (1999, 1, True)])
        # 2,000 rows are cached: 48 up to the next piece, two pieces, then 140 = 4 x 7 + 14 x 8.
        self.assertEqual(two, [*full(2000, 2560), *[(2560+7*i, 7, False) for i in range(4)], *full(2588, 2700),
                               (2700, 1, True)])
        self.assertEqual(stopped, full(0, 256))
        # No plan was built or evicted while serving.
        self.assertEqual(set(self.plans.plans), keys)
        self.assertEqual(self.plans.builds, {})                             # warm_verifier cleared its builds
        # Driver.shutdown drains twice, around the digest. The rest is serve_teardown.close_engine.
        self.assertEqual(link.log, [*['drain 0', 'drain 1']*2, 'link True', 'engine', 'drain 0', 'drain 1', 'barrier', 'cards'])
        closed = next(e for e in events if e.get('ev') == 'closed')
        self.assertTrue(closed['ok'] and closed['graceful'] and closed['mesh_closed'])
        self.assertEqual([phase for phase, _ in closed['timeline']],
                         ['shutdown', 'drained', 'fabric-close', 'drain', 'barrier', 'close-mesh', 'mesh-closed', 'released'])


if __name__ == '__main__':
    unittest.main()
