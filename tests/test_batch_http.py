"""Continuous batching end to end, offline: concurrent HTTP clients -> BatchEngineService -> BatchPairBackend -> two
``rapidtt.serve_worker --toy --batch N`` processes (multi-slot toy engine, real Link over the socketpair, real FIFO
for requests and stops). Every concurrent request must return exactly what it returns alone (greedy and seeded
sampled, with logprobs), a disconnect cancels only its own request, and the ranks shut down cleanly."""
import json
import socket
import threading
import time
import unittest

from rapidtt.batch_backend import BatchPairBackend
from tests.srv_harness import LiveServer, toy_ranks, wait_until


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def server(batch):
    transport = toy_ranks('--toy-no-eos', '--batch', str(batch))
    return LiveServer(BatchPairBackend(transport, max_batch=batch), max_batch=batch), transport, transport.log_path


BODIES = [dict(prompt=list(range(100 + 7*i, 100 + 7*i + 20 + 37*i)), max_tokens=16 + 3*i, temperature=0)
          for i in range(5)]
BODIES += [dict(prompt=list(range(900 + 11*i, 900 + 11*i + 15 + 23*i)), max_tokens=20 + i, temperature=0.8,
                seed=40 + i, logprobs=2) for i in range(3)]


def key(resp):
    st, _, b = resp
    choice = b['choices'][0]
    lp = choice.get('logprobs')
    return st, choice['text'], choice['finish_reason'], b['usage']['completion_tokens'], \
        json.dumps(lp['token_logprobs'] if lp else None)


class BatchHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.transport, cls.log = server(4)
        # References: each request alone on a single-slot-at-a-time engine (B=1 batches).
        cls.ref_srv, cls.ref_transport, _ = server(2)
        cls.ref = [key(cls.ref_srv.request('POST', '/v1/completions', b)) for b in BODIES]
        cls.ref_srv.close()

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()
        teardown = cls.transport.teardown
        assert teardown and teardown['graceful'] and cls.transport.closed == [0, 0], teardown

    def test_concurrent_clients_match_alone(self):
        out = {}

        def go(i, delay):
            time.sleep(delay)
            out[i] = key(self.srv.request('POST', '/v1/completions', BODIES[i], timeout=120))

        # staggered: four start together, the rest join while the first ones decode
        threads = [threading.Thread(target=go, args=(i, 0 if i < 4 else 0.02*i)) for i in range(len(BODIES))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(180)
        self.assertEqual(len(out), len(BODIES))
        for i, ref in enumerate(self.ref):
            with self.subTest(i=i):
                self.assertEqual(out[i], ref)
        log = read(self.log)
        starts = [json.loads(l.split(' ', 2)[2]) for l in log.splitlines() if '"ev":"start"' in l]
        self.assertTrue(all(s['reason'] == 'batch' for s in starts))
        st, _, h = self.srv.request('GET', '/health')
        self.assertEqual((st, h['engine']['batch']), (200, 4))

    def test_disconnect_cancels_only_its_request(self):
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=30)
        body = json.dumps({'prompt': list(range(2000, 2100)), 'max_tokens': 1800, 'temperature': 0,
                           'stream': True}).encode()
        s.sendall(b'POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s' % (len(body), body))
        got = b''
        while got.count(b'data: ') < 4:
            got += s.recv(65536)
        other = {}
        t = threading.Thread(target=lambda: other.update(r=key(self.srv.request('POST', '/v1/completions',
                                                                                 BODIES[1], timeout=120))))
        t.start()
        time.sleep(0.05)
        s.close()
        t.join(120)
        self.assertEqual(other['r'], self.ref[1])
        self.assertTrue(wait_until(lambda: '"finish":"cancelled"' in read(self.log), 30))
        done = [json.loads(l.split(' ', 2)[2]) for l in read(self.log).splitlines() if '"ev":"done"' in l]
        cancelled = [d for d in done if d['finish'] == 'cancelled']
        self.assertTrue(cancelled and cancelled[-1]['n'] < 1800)
        # the next request after the cancel is served normally
        self.assertEqual(key(self.srv.request('POST', '/v1/completions', BODIES[2])), self.ref[2])


if __name__ == '__main__':
    unittest.main()
