"""The server under stress, over two real rank processes on the toy engine, one request at a time and several.

Many concurrent clients with random mid-stream disconnects and malformed requests, back-pressure (429), slow readers,
a rank killed mid-stream (clean error event, no hang), and a shutdown with streams in flight (no orphan processes).
"""
import json
import os
import random
import signal
import socket
import threading
import time
import unittest

from rapidtt.batch_backend import BatchPairBackend
from rapidtt.pair_transport import PairBackend
from tests.srv_harness import LiveServer, toy_ranks, wait_until


def pair(batch=1, **server_kw):
    t = toy_ranks('--toy-pf', '32', '--toy-no-eos', '--batch', str(batch), delay=0.003)
    backend = BatchPairBackend(t, max_batch=batch) if batch > 1 else PairBackend(t)
    return LiveServer(backend, max_batch=batch, **server_kw), t


def sse_raw(port, path, body, close_after=None, read_delay=0.0, timeout=60):
    """A raw-socket SSE client. close_after: drop the connection after that many data events (no clean close).
    Returns (status line, [data payloads], completed)."""
    s = socket.create_connection(('127.0.0.1', port), timeout=timeout)
    data = json.dumps(body).encode()
    s.sendall(b'POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n'
              b'Connection: close\r\n\r\n%s' % (path.encode(), len(data), data))
    buf, events, status = b'', [], None
    try:
        while True:
            if read_delay:
                time.sleep(read_delay)
            part = s.recv(1024 if read_delay else 65536)
            if not part:
                break
            buf += part
            if status is None and b'\r\n' in buf:
                status = buf.split(b'\r\n', 1)[0].decode()
            while b'\ndata: ' in buf or buf.startswith(b'data: '):
                i = buf.find(b'data: ')
                j = buf.find(b'\n\n', i)
                if j < 0:
                    break
                events.append(buf[i + 6:j].decode('utf-8', 'replace'))
                buf = buf[j + 2:]
            if close_after is not None and len(events) >= close_after:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b'\x01\x00\x00\x00\x00\x00\x00\x00')
                s.close()
                return status, events, False
        return status, events, bool(events) and events[-1].endswith('[DONE]')
    finally:
        s.close()


def alive(pids):
    out = []
    for pid in pids:
        try:
            with open(f'/proc/{pid}/stat') as f:
                if f.read().split()[2] != 'Z':
                    out.append(pid)
        except FileNotFoundError:
            pass
    return out


class Storm(unittest.TestCase):
    """Single-sequence engine (FIFO) under 48 concurrent clients: streams, disconnects, junk, back-pressure."""

    def test_concurrent_clients_disconnects_junk_and_back_pressure(self):
        srv, t = pair(max_queue_size=12)
        try:
            rnd = random.Random(7)
            results = []
            lock = threading.Lock()

            def client(i):
                kind = i % 6
                if kind == 0:          # a stream that disconnects mid-way
                    r = sse_raw(srv.port, '/v1/completions', {'prompt': [5, 6, 7, 8 + i], 'max_tokens': 400,
                                                              'temperature': 0, 'stream': True},
                                close_after=rnd.randint(1, 6))
                    out = ('drop', r[0])
                elif kind == 1:        # junk
                    st, _, b = srv.request('POST', '/v1/chat/completions', b'{"messages": [' * (i + 1))
                    out = ('junk', st)
                elif kind == 2:        # streamed greedy completion of a shared prompt
                    r = sse_raw(srv.port, '/v1/completions', {'prompt': [11, 12, 13], 'max_tokens': 24,
                                                              'temperature': 0, 'stream': True})
                    text = ''.join(json.loads(e)['choices'][0]['text'] for e in r[1]
                                   if e != '[DONE]' and json.loads(e).get('choices'))
                    out = ('stream', r[0], r[2], text)
                else:                  # non-streaming greedy completion of the same prompt
                    st, h, b = srv.request('POST', '/v1/completions', {'prompt': [11, 12, 13], 'max_tokens': 24,
                                                                       'temperature': 0}, timeout=120)
                    out = ('full', st, b['choices'][0]['text'] if st == 200 else h.get('retry-after'))
                with lock:
                    results.append(out)

            threads = [threading.Thread(target=client, args=(i,)) for i in range(48)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(300)
            self.assertEqual(len(results), 48)
            texts = set()
            codes = {}
            for r in results:
                codes.setdefault(r[0], set()).add(r[1])
                if r[0] == 'stream':
                    self.assertTrue('HTTP/1.1 200' in r[1] or 'HTTP/1.1 429' in r[1], r[1])
                if r[0] == 'stream' and 'HTTP/1.1 200' in r[1]:
                    self.assertTrue(r[2], 'a stream did not end with [DONE]')
                    texts.add(r[3])
                if r[0] == 'full' and r[1] == 200:
                    texts.add(r[2])
                if r[0] == 'full' and r[1] == 429:
                    self.assertEqual(r[2], '1')                     # Retry-After
            self.assertEqual(codes['junk'], {400})
            self.assertLessEqual(codes['full'], {200, 429})
            self.assertEqual(len(texts), 1, texts)                  # every completed greedy answer is identical
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[2]['running'] == 0 and
                                       srv.request('GET', '/health')[2]['waiting'] == 0, 60))
            st, _, h = srv.request('GET', '/health')
            self.assertEqual((st, h['status']), (200, 'ok'))
            st, _, b = srv.request('POST', '/v1/completions', {'prompt': [11, 12, 13], 'max_tokens': 24,
                                                               'temperature': 0})
            self.assertEqual(b['choices'][0]['text'], texts.pop())
            self.assertEqual(alive([p.pid for p in t.procs]), [p.pid for p in t.procs])
        finally:
            srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])


class BatchStorm(unittest.TestCase):
    """Multi-slot engine (4 slots): concurrent requests equal their alone outputs while others disconnect."""

    def test_concurrent_equals_alone_with_disconnects(self):
        srv, t = pair(batch=4)
        try:
            bodies = [{'prompt': list(range(50 + 9 * i, 80 + 9 * i)), 'max_tokens': 20 + i, 'temperature': 0}
                      for i in range(6)]
            alone = [srv.request('POST', '/v1/completions', b)[2]['choices'][0]['text'] for b in bodies]
            got = [None] * len(bodies)

            def run(i):
                got[i] = srv.request('POST', '/v1/completions', bodies[i], timeout=120)

            def drop(i):
                sse_raw(srv.port, '/v1/completions', {'prompt': [3, 4, 5 + i], 'max_tokens': 500, 'temperature': 0,
                                                      'stream': True}, close_after=2 + i)

            threads = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
            threads += [threading.Thread(target=drop, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(300)
            for i, r in enumerate(got):
                self.assertEqual(r[0], 200, r)
                self.assertEqual(r[2]['choices'][0]['text'], alone[i])
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[2]['running'] == 0, 60))
            self.assertEqual(srv.request('POST', '/v1/completions', bodies[0])[2]['choices'][0]['text'], alone[0])
        finally:
            srv.close()
        self.assertEqual([p.returncode for p in t.procs], [0, 0])


class SlowReader(unittest.TestCase):
    def test_slow_reader_gets_everything_and_does_not_hold_up_others(self):
        srv, t = pair()
        try:
            body = {'prompt': [21, 22, 23], 'max_tokens': 300, 'temperature': 0}
            full = srv.request('POST', '/v1/completions', body)[2]['choices'][0]['text']
            res = {}

            def slow():
                t0 = time.monotonic()
                r = sse_raw(srv.port, '/v1/completions', dict(body, stream=True), read_delay=0.02)
                res['slow'] = (time.monotonic() - t0, r)

            th = threading.Thread(target=slow)
            th.start()
            time.sleep(0.3)
            t0 = time.monotonic()
            st, _, b = srv.request('POST', '/v1/completions', {'prompt': [1, 2], 'max_tokens': 8, 'temperature': 0})
            other = time.monotonic() - t0
            th.join(300)
            secs, (status, events, done) = res['slow']
            text = ''.join(json.loads(e)['choices'][0]['text'] for e in events
                           if e != '[DONE]' and json.loads(e).get('choices'))
            self.assertTrue(done)
            self.assertEqual(text, full)
            self.assertEqual(st, 200)
            self.assertLess(other, secs)            # the engine never waits for a slow reader
        finally:
            srv.close()


class Crash(unittest.TestCase):
    def test_rank_killed_mid_stream_ends_the_stream_with_an_error(self):
        srv, t = pair()
        try:
            out = {}

            def stream():
                out['r'] = sse_raw(srv.port, '/v1/completions', {'prompt': [9, 9, 9], 'max_tokens': 5000,
                                                                 'temperature': 0, 'stream': True}, timeout=120)
            th = threading.Thread(target=stream)
            th.start()
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[2]['running'] == 1, 30))
            time.sleep(0.3)
            os.kill(t.procs[1].pid, signal.SIGKILL)
            th.join(120)
            self.assertFalse(th.is_alive(), 'stream hung after the rank died')
            status, events, done = out['r']
            self.assertTrue(done)                                    # the stream still ends with [DONE] ...
            err = json.loads(events[-2])
            self.assertIn('error', err)                              # ... after an error event
            self.assertEqual(err['error']['type'], 'server_error')
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[0] == 503, 30))
            st, _, b = srv.request('POST', '/v1/completions', {'prompt': [1], 'max_tokens': 2})
            self.assertEqual(st, 503)
        finally:
            for p in t.procs:
                if p.poll() is None:
                    p.kill()
            srv.close()


class ShutdownInFlight(unittest.TestCase):
    def test_shutdown_with_streams_in_flight(self):
        srv, t = pair(batch=2)
        outs = []
        try:
            def stream(i):
                outs.append(sse_raw(srv.port, '/v1/completions', {'prompt': [7, 7, i], 'max_tokens': 1500,
                                                                  'temperature': 0, 'stream': True}, timeout=120))
            threads = [threading.Thread(target=stream, args=(i,)) for i in range(3)]
            for th in threads:
                th.start()
            self.assertTrue(wait_until(lambda: srv.request('GET', '/health')[2]['running'] >= 1, 30))
            pids = [p.pid for p in t.procs]
        finally:
            srv.close()                                              # graceful: cancel, synchronized teardown
        for th in threads:
            th.join(60)
            self.assertFalse(th.is_alive())
        self.assertEqual([p.returncode for p in t.procs], [0, 0])
        self.assertEqual(alive(pids), [])
        self.assertEqual(len(outs), 3)


if __name__ == '__main__':
    unittest.main()
