"""Shared helpers for the offline server tests: a live loopback server thread and small HTTP/SSE clients.

Only the standard library is used on the client side (http.client / raw sockets), so the checks see exactly
what any OpenAI / Anthropic client would receive over TCP.
"""
import argparse
import asyncio
import http.client
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from rapidtt.chat_format import FORMAT, tokenizer as load
from rapidtt.pair_transport import PairTransport
from rapidtt.server_args import add_server_args
from rapidtt.spec import ACTIVE, MACHINE

RELEASE = MACHINE.releases[ACTIVE['model']]
# For the ranks. sys.executable may be an interpreter whose C library is too old for librapidtt.so.
PYTHON = shutil.which('python3')
_TOK = None


def release():
    """The directory of the official release. A test that needs its tokenizer is skipped where the release is missing."""
    if not (Path(RELEASE)/FORMAT.Tokenizer.file).is_file():
        raise unittest.SkipTest('needs the official release of the model')
    return RELEASE


def tokenizer():
    global _TOK
    if _TOK is None:
        _TOK = load(release())
    return _TOK


def args(**kw):
    """The options of the server with their defaults, but for kw. No key and no idle probe, unless kw has one."""
    out = add_server_args(argparse.ArgumentParser()).parse_args([])
    vars(out).update(dict(model_dir=RELEASE, api_key=None, idle_probe=0.0), **kw)
    return out


def toy_ranks(*options, delay=0.004):
    """The frontend's transport to two real ranks (rapidtt.serve_worker) on the toy engine. The server starts them."""
    tmp = tempfile.mkdtemp(prefix='rapidtt-ranks-')
    fifo = os.path.join(tmp, 'control.fifo')
    rank = [PYTHON, '-B', '-m', 'rapidtt.serve_worker', '--toy', '--toy-delay', str(delay), *options, '--rank']
    return PairTransport([rank + ['0'], rank + ['1', '--control', fifo]], control_path=fifo,
                         log_path=os.path.join(tmp, 'engine.log'), startup_timeout=120)


class LiveServer:
    """App + backend on a private event loop thread, listening on 127.0.0.1:<ephemeral>."""

    def __init__(self, backend, *, start_engine=True, **kw):
        from rapidtt.server import build_app, serve
        self.args = args(**kw)
        self.app = build_app(self.args, backend, tok=tokenizer())
        self.app.log = lambda *a: None
        self.app.service.log = lambda *a: None
        self.backend = backend
        self.loop = asyncio.new_event_loop()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(('127.0.0.1', 0))
        self.sock.listen(64)
        self.port = self.sock.getsockname()[1]
        self.started = threading.Event()
        self.stop_event = None
        self.error = None
        self._serve = serve
        self.start_engine = start_engine
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.started.wait(120):                 # an engine without cards that compiles, on a busy machine
            raise RuntimeError('server did not start')

    def _run(self):
        asyncio.set_event_loop(self.loop)

        async def main():
            self.stop_event = asyncio.Event()
            listening = asyncio.Event()
            task = asyncio.create_task(self._serve(self.app, [], 0, ready_event=listening,
                                                   stop_event=self.stop_event, sockets=[self.sock]))
            await listening.wait()
            if self.start_engine:
                await self.app.service.start()
            self.started.set()
            await task

        try:
            self.loop.run_until_complete(main())
        except BaseException as exc:      # noqa: BLE001
            self.error = exc
            self.started.set()

    def call(self, coro_fn, timeout=60):
        fut = asyncio.run_coroutine_threadsafe(coro_fn(), self.loop)
        return fut.result(timeout)

    def start_engine_now(self):
        async def go():
            await self.app.service.start()
        self.call(go)

    def close(self):
        async def stop():
            await self.app.service.shutdown(grace=5)
            self.stop_event.set()
        try:
            self.call(stop, timeout=60)
        except Exception:        # noqa: BLE001
            pass
        self.thread.join(30)
        if not self.thread.is_alive():
            self.loop.close()

    # ---- clients -------------------------------------------------------------------------------------------
    def request(self, method, path, body=None, headers=None, timeout=60):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        data = None if body is None else (body if isinstance(body, (bytes, str)) else json.dumps(body))
        h = {'Content-Type': 'application/json'}
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = raw.decode('utf-8', 'replace')
        return r.status, dict((k.lower(), v) for k, v in r.getheaders()), parsed

    def stream(self, path, body, headers=None, timeout=60, raw_events=False):
        """POST and parse SSE; returns (status, headers, [data payloads] or [(event, data)])."""
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        h = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
        h.update(headers or {})
        c.request('POST', path, body=json.dumps(body), headers=h)
        r = c.getresponse()
        hdrs = dict((k.lower(), v) for k, v in r.getheaders())
        if r.status != 200:
            out = json.loads(r.read() or b'null')
            c.close()
            return r.status, hdrs, out
        events, event, data = [], None, []
        while True:
            line = r.readline()          # http.client undoes the chunked framing and stops at the body's end
            if not line:
                break
            line = line.decode('utf-8').rstrip('\n').rstrip('\r')
            if line.startswith(':'):
                continue
            if line.startswith('event:'):
                event = line[6:].strip()
            elif line.startswith('data:'):
                data.append(line[5:].lstrip())
            elif line == '':
                if data:
                    payload = '\n'.join(data)
                    obj = payload if payload == '[DONE]' else json.loads(payload)
                    events.append((event, obj) if raw_events else obj)
                event, data = None, []
        c.close()
        return 200, hdrs, events

    def sse_lines(self, path, body, timeout=60):
        """Raw socket SSE read (chunked decoding by http.client is avoided to check wire framing)."""
        s = socket.create_connection(('127.0.0.1', self.port), timeout=timeout)
        data = json.dumps(body).encode()
        s.sendall(b'POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n'
                  b'Connection: close\r\n\r\n%s' % (path.encode(), len(data), data))
        buf = b''
        while True:
            part = s.recv(65536)
            if not part:
                break
            buf += part
        s.close()
        return buf


def wait_until(pred, timeout=30, step=0.01):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False
