"""Connections, over real TCP against the deterministic MockBackend: the timeouts of idle and slow clients, readers that
stall or vanish while their answer is streamed, and the limit on open connections."""
import json
import socket
import time
import unittest

from tests.srv_harness import wait_until
from tests.test_srv_requests import Base


class Timeouts(Base):
    server_kw = {'keep_alive_timeout': 0.5, 'read_timeout': 0.5, 'write_timeout': 1.0}

    def test_idle_keep_alive_closes(self):
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=5)
        s.sendall(b'GET /health HTTP/1.1\r\nHost: x\r\n\r\n')
        time.sleep(0.2)
        first = s.recv(65536)
        self.assertIn(b'200', first[:20])
        t = time.monotonic()
        rest = s.recv(65536)                  # EOF after the idle timeout
        self.assertEqual(rest, b'')
        self.assertLess(time.monotonic() - t, 3)
        s.close()

    def test_slow_loris_gets_408(self):
        s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=5)
        s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n')
        time.sleep(1.0)
        data = s.recv(65536)
        self.assertIn(b'408', data[:20])
        s.close()


class StalledReader(Base):
    server_kw = {'write_timeout': 1.0}

    def stall(self, path, body):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.connect(('127.0.0.1', self.srv.port))
        data = json.dumps(body).encode()
        s.sendall(b'POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
                  b'Content-Length: %d\r\n\r\n%s' % (path.encode(), len(data), data))
        return s

    def test_stalled_reader_mid_generation_is_dropped_and_its_request_cancelled(self):
        old = self.backend.block_delay
        self.backend.block_delay = 0.0005          # a 100K-token reply takes far longer than the 1 s write timeout
        try:
            n = len(self.backend.history)
            s = self.stall('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'HUGE'}], 'stream': True,
                                                    'temperature': 0, 'chat_template_kwargs': {'thinking': False}})
            # Never read: the output fills the socket buffers, the write times out, the engine request is cancelled.
            self.assertTrue(wait_until(lambda: len(self.backend.history) > n, 60))
            self.assertEqual(self.backend.history[-1][4], 'cancelled')
            self.assertTrue(wait_until(lambda: len(self.srv.app.connections) == 0, 10))
            st, _, h = self.srv.request('GET', '/health')
            self.assertEqual((st, h['running'], h['waiting']), (200, 0, 0))
            s.close()
        finally:
            self.backend.block_delay = old

    def test_stalled_reader_on_the_first_chunk(self):
        old = self.backend.block_delay
        self.backend.block_delay = 0.01
        try:
            n = len(self.backend.history)
            # echo puts the 4 MB prompt into the first chunk, which already cannot be delivered; the engine request
            # was admitted before the headers (a real 429/503 otherwise) and is cancelled with the connection.
            s = self.stall('/v1/completions', {'prompt': 'hello ' * 700000, 'stream': True, 'echo': True,
                                               'max_tokens': 2000, 'temperature': 0, 'ignore_eos': True})
            self.assertTrue(wait_until(lambda: self.srv.app.metrics.http.get('/v1/completions', '499') >= 1, 60))
            self.assertTrue(wait_until(lambda: len(self.backend.history) > n, 30))
            self.assertEqual(self.backend.history[-1][4], 'cancelled')
            self.assertTrue(wait_until(lambda: len(self.srv.app.connections) == 0, 10))
            self.assertEqual(self.srv.request('GET', '/health')[0], 200)
            s.close()
        finally:
            self.backend.block_delay = old

    def test_client_gone_when_the_stream_starts_cancels_the_admitted_request(self):
        import rapidtt.server as server
        from unittest.mock import patch
        old = self.backend.block_delay
        self.backend.block_delay = 0.01          # the 100K-token reply would run for minutes
        n = len(self.backend.history)

        async def gone(sse):
            raise ConnectionResetError('client went away')
        try:
            with patch.object(server.SSE, 'start', gone):
                s = socket.create_connection(('127.0.0.1', self.srv.port), timeout=10)
                data = json.dumps({'messages': [{'role': 'user', 'content': 'HUGE'}], 'stream': True,
                                   'temperature': 0, 'chat_template_kwargs': {'thinking': False}}).encode()
                s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s'
                          % (len(data), data))
                # The admitted request is cancelled: dropped while queued, or stopped at its next block.
                self.assertTrue(wait_until(lambda: self.srv.request('GET', '/health')[2]['running'] == 0 and
                                           self.srv.request('GET', '/health')[2]['waiting'] == 0, 10))
                time.sleep(0.5)
                s.close()
            self.assertTrue(len(self.backend.history) == n or self.backend.history[-1][4] == 'cancelled',
                            self.backend.history[-1:])
            self.assertEqual(self.srv.request('GET', '/health')[2]['running'], 0)
        finally:
            self.backend.block_delay = old

    def test_conn_write_timeout_unit(self):
        import asyncio
        from rapidtt.server import Conn

        class Transport:
            aborted = False

            def abort(self):
                self.aborted = True

        class Writer:
            transport = Transport()

            def get_extra_info(self, name):
                return ('1.2.3.4', 5)

            def write(self, data):
                pass

            async def drain(self):
                await asyncio.sleep(10)

        conn = Conn(None, Writer(), write_timeout=0.05)
        with self.assertRaises(ConnectionResetError):
            asyncio.run(conn.write(b'x'))
        self.assertTrue(conn.closed and Writer.transport.aborted)


class Limits(Base):
    server_kw = {'max_connections': 6}

    def test_connection_limit(self):
        socks = [socket.create_connection(('127.0.0.1', self.srv.port), timeout=5) for _ in range(6)]
        try:
            self.assertTrue(wait_until(lambda: len(self.srv.app.connections) >= 6, 5))
            extra = socket.create_connection(('127.0.0.1', self.srv.port), timeout=5)
            self.assertIn(b'503', extra.recv(4096)[:20])
            extra.close()
        finally:
            for s in socks:
                s.close()
        self.assertTrue(wait_until(lambda: len(self.srv.app.connections) == 0, 5))
        self.assertEqual(self.srv.request('GET', '/health')[0], 200)


if __name__ == '__main__':
    unittest.main()
