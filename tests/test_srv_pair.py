"""The production transport end to end, offline: HTTP -> PairBackend -> two ``rapidtt.serve_worker`` processes
(toy engine, real ``Link`` over a socketpair, real FIFO cancel channel to rank 1)."""
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import unittest

from rapidtt.batch_backend import BatchPairBackend
from rapidtt.pair_transport import PairBackend
from tests.srv_harness import PYTHON, LiveServer, toy_ranks, wait_until


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


class Pair(unittest.TestCase):
    extra = ()

    @classmethod
    def setUpClass(cls):
        cls.transport = toy_ranks('--toy-pf', '32', *cls.extra)
        cls.log = cls.transport.log_path
        cls.srv = LiveServer(PairBackend(cls.transport))

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()

    def completion(self, prompt, max_tokens=16, **kw):
        body = dict(prompt=prompt, max_tokens=max_tokens, temperature=0)
        body.update(kw)
        return self.srv.request('POST', '/v1/completions', body)


class Transport(Pair):
    extra = ('--toy-no-eos',)

    def test_requests_cache_and_concurrency(self):
        st, _, b = self.srv.request('GET', '/health')
        self.assertEqual((st, b['engine']['backend']), (200, 'pair'))
        ids = list(range(100, 420))
        st, _, a = self.completion(ids, 24)
        self.assertEqual((st, a['choices'][0]['finish_reason'], a['usage']['completion_tokens']), (200, 'length', 24))
        st, _, b = self.completion(ids + [7, 8], 24)
        self.assertGreaterEqual(b['usage']['prompt_tokens_details']['cached_tokens'], len(ids))
        st, _, c = self.completion(ids, 24, seed=3, temperature=0.9, logprobs=2)
        self.assertEqual(st, 200)
        self.assertEqual(len(c['choices'][0]['logprobs']['tokens']), 24)
        # Three concurrent clients are served one at a time, all complete.
        out = {}

        def go(i):
            out[i] = self.completion(list(range(1000 + i, 1300 + i)), 20)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(sorted(r[0] for r in out.values()), [200, 200, 200])
        self.assertTrue(all(r[2]['usage']['completion_tokens'] == 20 for r in out.values()))

    def test_client_disconnect_cancels_on_both_ranks(self):
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=30)
        body = json.dumps({'prompt': list(range(200, 500)), 'max_tokens': 20000, 'temperature': 0,
                           'stream': True}).encode()
        s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s' % (len(body), body))
        got = b''
        while got.count(b'data: ') < 5:
            got += s.recv(65536)
        started = time.time()
        s.close()
        self.assertTrue(wait_until(lambda: '"finish":"cancelled"' in read(self.log), 30))
        self.assertLess(time.time() - started, 10)
        # Both ranks returned to READY in step: the next request completes and reuses the cancelled prefix.
        st, _, b = self.completion(list(range(200, 500)) + [1, 2, 3], 8)
        self.assertEqual((st, b['usage']['completion_tokens']), (200, 8))
        self.assertGreaterEqual(b['usage']['prompt_tokens_details']['cached_tokens'], 300)
        done = [json.loads(l.split(' ', 2)[2]) for l in read(self.log).splitlines() if '"ev":"done"' in l]
        cancelled = [d for d in done if d['finish'] == 'cancelled']
        self.assertTrue(cancelled and cancelled[-1]['n'] < 20000)

    def test_stop_string_cancels_generation(self):
        st, _, b = self.completion(list(range(300, 400)), 30)
        text = b['choices'][0]['text']
        stop = text[10:14]
        st, _, b2 = self.completion(list(range(300, 400)), 2000, stop=[stop])
        self.assertEqual((st, b2['choices'][0]['finish_reason']), (200, 'stop'))
        self.assertEqual(b2['choices'][0]['text'], text[:text.index(stop)])
        self.assertLess(b2['usage']['completion_tokens'], 60)


class Failure(Pair):
    def test_rank_crash_marks_unhealthy(self):
        st, _, b = self.completion([5, 6, 7], 4)
        self.assertEqual(st, 200)
        os.kill(self.transport.procs[1].pid, signal.SIGKILL)
        self.assertTrue(wait_until(lambda: self.srv.request('GET', '/health')[0] == 503, 30))
        st, _, b = self.srv.request('GET', '/health')
        self.assertEqual(b['status'], 'unhealthy')
        st, _, b = self.completion([5, 6, 7], 4)
        self.assertEqual((st, b['error']['code']), (503, 'engine_unhealthy'))


class Stall(unittest.TestCase):
    def test_stalled_engine_is_reported_not_waited_on_forever(self):
        for batch, backend in ((1, PairBackend), (2, BatchPairBackend)):
            with self.subTest(batch=batch):
                t = toy_ranks('--batch', str(batch), delay=3)
                srv = LiveServer(backend(t, stall_timeout=1.0), max_batch=batch)
                try:
                    st, _, b = srv.request('POST', '/v1/completions', {'prompt': [1, 2, 3], 'max_tokens': 4,
                                                                       'temperature': 0})
                    self.assertEqual((st, b['error']['type']), (503, 'server_error'))
                    self.assertEqual(srv.request('GET', '/health')[2]['status'], 'unhealthy')
                    self.assertIn('[pair] engine stalled: no event for 1.0s on ', read(t.log_path))
                finally:
                    for p in t.procs:
                        p.kill()
                    srv.close()


HOLDER = r"""
import os, sys, time
from rapidtt.pair_transport import PairTransport
tmp, cmd = sys.argv[1], sys.argv[2:]
fifo = os.path.join(tmp, 'control.fifo')
t = PairTransport([cmd + ['--rank', '0'], cmd + ['--rank', '1', '--control', fifo]], control_path=fifo,
                  log_path=os.path.join(tmp, 'engine.log'))
t.start()
assert t.wait_barrier(60)
print(' '.join(str(p.pid) for p in t.procs), flush=True)
time.sleep(600)
"""


class Shutdown(unittest.TestCase):
    def test_frontend_sigkill_leaves_no_orphans(self):
        import subprocess
        tmp = tempfile.mkdtemp(prefix='rtt-pair-')
        cmd = [PYTHON, '-B', '-m', 'rapidtt.serve_worker', '--toy']
        holder = subprocess.Popen([sys.executable, '-B', '-c', HOLDER, tmp, *cmd], stdout=subprocess.PIPE, text=True)
        pids = [int(x) for x in holder.stdout.readline().split()]
        self.assertEqual(len(pids), 2)
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait()

        def gone():
            for pid in pids:
                try:
                    os.kill(pid, 0)
                    with open(f'/proc/{pid}/stat') as f:
                        if f.read().split()[2] != 'Z':
                            return False
                except (ProcessLookupError, FileNotFoundError):
                    pass
            return True
        self.assertTrue(wait_until(gone, 20), 'engine ranks survived their frontend')
        holder.stdout.close()


    def test_graceful_shutdown_leaves_no_processes(self):
        t = toy_ranks('--toy-pf', '32')
        srv = LiveServer(PairBackend(t))
        st, _, b = srv.request('POST', '/v1/completions', {'prompt': [1, 2, 3], 'max_tokens': 4, 'temperature': 0})
        self.assertEqual(st, 200)
        pids = [p.pid for p in t.procs]
        srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


if __name__ == '__main__':
    unittest.main()
