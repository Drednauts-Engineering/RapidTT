"""Synchronized shutdown (serve_teardown): ordering, signals, EOF, broken stderr, release protocol
and the idle engine probe."""
from contextlib import nullcontext
import io
import os
import signal
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt.engine_service import MockBackend
from rapidtt.pair_transport import PairBackend, PairTransport
from rapidtt.serve_teardown import RELEASE, SafeStream, Teardown, Terminated, close_engine
from rapidtt.server import echo_responder
from rapidtt.v41.executor import Executor
from rapidtt.worker_proto import ChannelClosed, encode_request
from tests.srv_harness import PYTHON, LiveServer, tokenizer, wait_until
from tests.srv_ranks import Ranks

GRACEFUL = ['shutdown', 'drained', 'barrier', 'close-mesh', 'mesh-closed', 'released']


def prompt(n, seed=0):
    rng = np.random.default_rng(seed)
    return [0] + rng.integers(100, 120000, n - 1).tolist()


class Ordering(unittest.TestCase):
    """close_engine(): the end of run.engine(), after good work and after each kind of failure."""

    def close(self, graceful=True, *, fail=(), without=(), error=None):
        """Close stand-ins that only take notes. fail: the steps that raise. without: what was never built."""
        calls, events = [], []

        def step(name):
            calls.append(name)
            if name in fail:
                raise RuntimeError(f'{name} failed')
        tt = NS(synchronize_device=lambda card: step(f'drain {card}'), distributed_context_barrier=lambda: step('barrier'))
        parts = dict(link=NS(close=lambda success: step(f'link {success}')), model=NS(close=lambda: step('engine')),
                     device=NS(tt=tt, cards=['0', '1'], close=lambda meet: (step('weights'), meet(), step('cards'))))
        self.td = td = Teardown(rank=0, emit=lambda kind, **f: events.append((kind, f)))
        self.err = io.StringIO()
        with patch('sys.stderr', self.err), self.assertRaisesRegex(RuntimeError, error) if error else nullcontext():
            close_engine(*(None if k in without else parts[k] for k in ('link', 'device', 'model')), graceful, td)
        self.assertEqual(td.mesh_closed, 'cards' in calls and 'cards' not in fail)
        self.phases = [f['phase'] for kind, f in events]
        return calls

    ALL = ['link True', 'engine', 'weights', 'drain 0', 'drain 1', 'barrier', 'cards']

    def test_after_good_work_both_hosts_close_their_cards_together(self):
        self.assertEqual(self.close(), self.ALL)
        self.assertEqual(self.phases, ['fabric-close', 'drain', 'barrier', 'close-mesh', 'mesh-closed'])
        self.assertIs(self.td.fabric_ok, True)

    def test_after_a_failure_nobody_waits_for_the_other_rank(self):
        self.assertEqual(self.close(graceful=False), ['link False', 'engine', 'weights', 'cards'])
        self.assertEqual(self.phases, ['fabric-close', 'close-mesh', 'mesh-closed'])
        self.assertIs(self.td.fabric_ok, False)
        self.assertEqual(self.close(fail={'link True'}, error='link True failed'), ['link True', 'engine', 'weights', 'cards'])
        self.assertIs(self.td.fabric_ok, False)

    def test_a_step_that_fails_does_not_stop_the_next(self):
        # The other rank already waits at the barrier.
        self.assertEqual(self.close(fail={'engine'}, error='engine failed'), self.ALL)
        self.assertEqual(self.close(fail={'barrier'}), self.ALL)
        self.assertEqual(self.phases, ['fabric-close', 'drain', 'barrier', 'align-failed', 'close-mesh', 'mesh-closed'])
        self.assertIn('without the other host: RuntimeError: barrier failed', self.err.getvalue())
        self.assertEqual(self.close(fail={'drain 0'}), ['link True', 'engine', 'weights', 'drain 0', 'cards'])
        self.assertEqual(self.close(fail={'cards'}, error='cards failed'), self.ALL)

    def test_what_was_not_built_is_not_closed(self):
        self.assertEqual(self.close(False, without={'model'}), ['link False', 'weights', 'cards'])
        self.assertEqual(self.close(False, without={'model', 'device'}), ['link False'])
        # Two hosts without the fabric: no Metal barrier, they are not connected.
        self.assertEqual(self.close(without={'link'}), ['engine', 'weights', 'cards'])
        self.assertIsNone(self.td.fabric_ok)

    def test_the_last_report(self):
        for graceful, link, want in ((True, True, True), (False, True, False), (True, False, False), (True, None, True)):
            events = []
            td = Teardown(emit=lambda kind, **f: events.append((kind, f)))
            td.graceful, td.fabric_ok, td.mesh_closed = graceful, link, True
            td.finish(True)
            (kind, closed), = events
            self.assertEqual((kind, closed['graceful'], closed['mesh_closed']), ('closed', want, True))

    def test_the_engine_drains_every_card_then_the_link(self):
        calls = []
        model = Executor.__new__(Executor)
        model.device = NS(tt=NS(synchronize_device=calls.append), cards=['a', 'b'])
        model.link = NS(drained=lambda: calls.append('link'))
        self.assertEqual(model.drain(), 2)
        self.assertEqual(calls, ['a', 'b', 'link'])


class Signals(unittest.TestCase):
    def test_idle_signal_raises_and_busy_signal_requests_a_stop(self):
        td = Teardown()
        td.idle = True
        with self.assertRaises(Terminated) as cm:
            td._on_signal(signal.SIGTERM, None)
        self.assertEqual(cm.exception.signum, signal.SIGTERM)
        td = Teardown()
        td._on_signal(signal.SIGHUP, None)              # mid-request: only a flag
        self.assertTrue(td.stop_requested)
        with self.assertRaises(Terminated):
            td.check_stop()
        td = Teardown()
        td.phase, td.idle = 'teardown', True
        td._on_signal(signal.SIGTERM, None)              # never interrupts a teardown
        td._on_signal(signal.SIGTERM, None)
        td.check_stop()

    def test_a_signal_just_before_the_wait_is_not_lost(self):
        td = Teardown()
        td._on_signal(signal.SIGTERM, None)
        with self.assertRaises(Terminated), td.waiting():
            self.fail('it waits for a request')
        self.assertFalse(td.idle)

    def test_signal_during_a_request_stops_both_ranks_at_the_next_block(self):
        ranks = Ranks(ngram_ahead=32, eos=False, step_delay=0.003)
        try:
            ranks.send({'op': 'generate', 'id': 'long', 'max_tokens': 5000, 'mode': 'greedy'}, prompt(200))
            self.assertTrue(ranks.wait_for(lambda: len(ranks.tokens('long')) >= 10))
            ranks.r[1].driver.teardown.signal = signal.SIGTERM    # what the handler records mid-request
            done = ranks.wait('long')
            self.assertEqual(done['finish'], 'cancelled')
            self.assertTrue(ranks.wait_for(lambda: ranks.r[1].error is not None, 10))
            self.assertIsInstance(ranks.r[1].error, Terminated)
            self.assertTrue(ranks.wait_for(lambda: ranks.r[0].driver.teardown.idle, 10))     # rank 0 is done with it too
            self.assertEqual(ranks.resident(0), ranks.resident(1))
        finally:
            ranks.r[0].writer.close()                    # rank 0: EOF -> ChannelClosed
            ranks.r[0].thread.join(10)
            self.assertIsInstance(ranks.r[0].error, ChannelClosed)


class InProcess(unittest.TestCase):
    def test_shutdown_handshake(self):
        ranks = Ranks()
        try:
            ranks.generate('a', prompt(40), 6)
            for r in ranks.r:
                r.writer.write(b'\n')
            for r in ranks.r:
                r.thread.join(10)
                self.assertIsNone(r.error)
                td = r.driver.teardown
                self.assertTrue(td.graceful)
                self.assertEqual([p for p, _ in td.marks], ['shutdown', 'drained'])
        finally:
            ranks.close()

    def test_shutdown_detects_a_desync(self):
        ranks = Ranks()
        try:
            ranks.generate('a', prompt(40), 4)
            ranks.r[0].driver.served += 1
            for r in ranks.r:
                r.writer.write(b'\n')
            for r in ranks.r:
                r.thread.join(10)
                self.assertIsInstance(r.error, RuntimeError)
                self.assertIn('disagree at shutdown', str(r.error))
                self.assertFalse(r.driver.teardown.graceful)
        finally:
            ranks.close()

    def test_eof_is_not_a_shutdown(self):
        ranks = Ranks()
        try:
            for r in ranks.r:
                r.writer.close()
            for r in ranks.r:
                r.thread.join(10)
                self.assertIsInstance(r.error, ChannelClosed)
                self.assertFalse(r.driver.teardown.graceful)
        finally:
            ranks.close()

    def test_ping(self):
        ranks = Ranks()
        try:
            before = ranks.readies()
            ranks.send({'op': 'ping', 'id': 'probe-1'}, [])
            ranks.barrier(before)
            pong = [e for e in ranks.events('probe-1') if e['ev'] == 'pong']
            self.assertEqual(len(pong), 1)
            self.assertGreaterEqual(pong[0]['ms'], 0)
            done, _ = ranks.generate('after', prompt(30), 3)
            self.assertEqual(done['finish'], 'length')
        finally:
            ranks.close()


class Release(unittest.TestCase):
    def test_wait_release(self):
        self.assertEqual(Teardown.wait_release(io.BytesIO(RELEASE + b'tail'), 5), 'released')
        self.assertEqual(Teardown.wait_release(io.BytesIO(b''), 5), 'eof')
        self.assertEqual(Teardown.wait_release(io.BytesIO(b'garbage-garbage!'), 5), 'unexpected')
        r, w = os.pipe()
        with os.fdopen(r, 'rb', buffering=0) as src:
            self.assertEqual(Teardown.wait_release(src, 0.2), 'timeout')
            os.close(w)

    def test_safe_stream_survives_a_broken_pipe(self):
        r, w = os.pipe()
        os.close(r)
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, 'fallback.log')
            stream = SafeStream(io.TextIOWrapper(io.FileIO(w, 'w'), line_buffering=True), log, fd=w, targets=())
            print('rank=0 stream={...}', file=stream, flush=True)          # the first line of the teardown
            stream.flush()
            self.assertTrue(stream.switched)
            with open(log) as f:
                text = f.read()
            self.assertIn('output pipe broken', text)
            self.assertIn('rank=0 stream=', text)


def toy_worker(rank, fifo):
    cmd = [PYTHON, '-B', '-m', 'rapidtt.serve_worker', '--toy', '--rank', str(rank)]
    return cmd + (['--control', fifo] if rank == 1 else [])


def toy_transport():
    tmp = tempfile.mkdtemp(prefix='rtt-td-')
    fifo = os.path.join(tmp, 'control.fifo')
    log = os.path.join(tmp, 'engine.log')
    env = dict(os.environ, RAPIDTT_SERVE_LOG_DIR=tmp)
    t = PairTransport([toy_worker(0, fifo), toy_worker(1, fifo)], control_path=fifo, log_path=log,
                      startup_timeout=60, env=env)
    t.start()
    assert t.wait_barrier(60)
    return t, log


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


class Processes(unittest.TestCase):
    def test_graceful_close_releases_both_ranks_together(self):
        t, log = toy_transport()
        t.send(encode_request({'op': 'generate', 'id': 'g', 'max_tokens': 8, 'mode': 'greedy'}, prompt(50)))
        self.assertTrue(t.wait_barrier(60))
        codes = t.close(timeout=60)
        rec = t.teardown
        self.assertEqual(codes, [0, 0])
        self.assertTrue(rec['graceful'] and rec['released'])
        self.assertLessEqual(rec['shutdown_sent'], rec['both_closed'])
        self.assertEqual(rec['escalated'], [])
        for c in rec['closed']:
            self.assertTrue(c['graceful'] and c['mesh_closed'] and c['ok'])
            phases = [p for p, _ in c['timeline']]
            self.assertEqual(phases, GRACEFUL)
        text = read(log)
        self.assertEqual(text.count('exit after release=released'), 2)
        self.assertIn('[pair] teardown', text)

    def test_signal_on_one_idle_rank_tears_down_both_without_escalation(self):
        t, log = toy_transport()
        os.kill(t.procs[0].pid, signal.SIGTERM)
        self.assertTrue(wait_until(lambda: t.dead is not None, 30))
        codes = t.close(timeout=60)
        rec = t.teardown
        self.assertEqual(codes, [3, 4])                  # rank 0: signal; rank 1: peer gone (EOF)
        self.assertFalse(rec['graceful'])
        self.assertEqual(rec['escalated'], [])
        self.assertEqual(rec['closed'][0]['signal'], signal.SIGTERM)
        self.assertTrue(all(c and c['mesh_closed'] for c in rec['closed']))
        self.assertIn('request channel closed', rec['closed'][1]['error'])
        self.assertLess(rec['seconds'], 30)

    def test_idle_probe_round_trip(self):
        t, log = toy_transport()
        got = []
        t.on_event = lambda rank, ev: got.append(ev) if ev.get('ev') == 'pong' else None
        try:
            t.send(encode_request({'op': 'ping', 'id': 'probe-7'}))
            self.assertTrue(wait_until(lambda: got, 30))
            self.assertEqual(got[0]['id'], 'probe-7')
            self.assertTrue(t.wait_barrier(30))
        finally:
            self.assertEqual(t.close(timeout=60), [0, 0])


class Service(unittest.TestCase):
    def test_idle_probe_keeps_health_truthful(self):
        be = MockBackend(echo_responder(tokenizer()))
        srv = LiveServer(be, idle_probe=0.05)
        try:
            self.assertTrue(wait_until(lambda: be.probes >= 2, 10))
            st, _, b = srv.request('GET', '/health')
            self.assertEqual((st, b['engine']['last_probe']['ok']), (200, True))
            st, _, m = srv.request('GET', '/metrics')
            self.assertIn('rapidtt:engine_probes_total{result="ok"}', m)
            be.fail_probe = 'fabric round trip failed'
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[0] == 503, 10))
            st, _, b = srv.request('GET', '/health')
            self.assertEqual(b['status'], 'unhealthy')
            self.assertFalse(b['engine']['last_probe']['ok'])
        finally:
            srv.close()

    def test_pair_backend_probe_over_http(self):
        tmp = tempfile.mkdtemp(prefix='rtt-td-')
        fifo = os.path.join(tmp, 'control.fifo')
        t = PairTransport([toy_worker(0, fifo), toy_worker(1, fifo)], control_path=fifo,
                          log_path=os.path.join(tmp, 'engine.log'), startup_timeout=60,
                          env=dict(os.environ, RAPIDTT_SERVE_LOG_DIR=tmp))
        srv = LiveServer(PairBackend(t, close_timeout=60), idle_probe=0.1)
        try:
            self.assertTrue(wait_until(lambda: srv.app.service.last_probe is not None, 20))
            st, _, b = srv.request('GET', '/health')
            self.assertEqual(st, 200)
            self.assertTrue(b['engine']['last_probe']['ok'])
            st, _, b = srv.request('POST', '/v1/completions', {'prompt': [1, 2, 3], 'max_tokens': 4,
                                                               'temperature': 0})
            self.assertEqual(st, 200)
        finally:
            srv.close()
        self.assertEqual(t.closed, [0, 0])
        self.assertTrue(t.teardown['graceful'])


if __name__ == '__main__':
    unittest.main()
