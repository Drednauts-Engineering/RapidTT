"""Two ranks of an engine in one process, for tests of what they tell each other: real `Link`s over a socketpair, the real `Driver`, and the
real methods of `Executor` and `lookup.graph_greedy` on a `ToyExecutor`, which keeps its state in the same rings as the cards."""
import os
import socket
import threading
import time

from rapidtt.link import Link
from rapidtt.serve_engine import Driver
from rapidtt.v41.toy import ToyExecutor
from rapidtt.worker_proto import ControlSource, encode_request, parse_event


class Sink:
    """File-like collector for one rank's event lines."""

    def __init__(self):
        self.lock = threading.Lock()
        self.buf = ''
        self.events = []
        self.ready = 0

    def write(self, s):
        with self.lock:
            self.buf += s
            *lines, self.buf = self.buf.split('\n')
            for line in lines:
                ev = parse_event(line)
                if ev is not None:
                    self.events.append(ev)
                elif line == 'RAPIDTT_READY':
                    self.ready += 1
        return len(s)

    def flush(self):
        pass

    def snapshot(self):
        with self.lock:
            return list(self.events)


class Rank:
    def __init__(self, rank, sock, toy):
        stream = sock.makefile('rwb', buffering=0)
        self.link = Link(rank, stream, stream)
        self.model = ToyExecutor.create(self.link, **toy)
        r, w = os.pipe()
        self.writer = os.fdopen(w, 'wb', buffering=0)
        self.requests = os.fdopen(r, 'rb', buffering=0)
        self.sink = Sink()
        self.control = ControlSource(None)
        self.driver = Driver(self.model, self.link, requests=self.requests, control=self.control, out=self.sink)
        self.error = None
        self.thread = threading.Thread(target=self._run, name=f'rank{rank}', daemon=True)

    def _run(self):
        try:
            self.driver.serve_forever()
        except BaseException as exc:      # noqa: BLE001
            self.error = exc


class Ranks:
    def __init__(self, **toy):
        a, b = socket.socketpair()
        self.socks = (a, b)
        self.r = [Rank(0, a, toy), Rank(1, b, toy)]
        for r in self.r:
            r.thread.start()

    def send(self, header, prompt, prompts=None):
        for i, r in enumerate(self.r):
            p = prompt if prompts is None else prompts[i]
            r.writer.write(encode_request(header, p))

    def events(self, rid=None, rank=1):
        evs = self.r[rank].sink.snapshot()
        return [e for e in evs if rid is None or e.get('id') == rid]

    def wait(self, rid, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            for e in self.events(rid):
                if e['ev'] in ('done', 'error'):
                    return e
            if any(r.error for r in self.r):
                for e in self.events(rid, 0) + self.events(rid, 1):
                    if e['ev'] == 'error':
                        return e
                return {'ev': 'error', 'fatal': True, 'message': repr([r.error for r in self.r])}
            time.sleep(0.002)
        raise TimeoutError(rid)

    def wait_for(self, pred, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(0.001)
        return False

    def tokens(self, rid):
        out = []
        for e in self.events(rid):
            if e['ev'] == 'tok':
                out.extend(e['ids'])
        return out

    def logprobs(self, rid):
        out = []
        for e in self.events(rid):
            if e['ev'] == 'tok':
                out.extend(e.get('lp') or [])
        return out

    def stop(self, rid):
        self.r[1].control.add(rid)

    def barrier(self, before, timeout=60):
        """Wait until both ranks printed READY again (both finished the request and committed state)."""
        ok = self.wait_for(lambda: all(r.sink.ready > b for r, b in zip(self.r, before)) or
                           any(r.error for r in self.r), timeout)
        if not ok:
            raise TimeoutError('ranks did not return to READY')

    def readies(self):
        return [r.sink.ready for r in self.r]

    def generate(self, rid, prompt, max_tokens=40, mode='greedy', sampling=None, cache=True):
        header = {'op': 'generate', 'id': rid, 'max_tokens': max_tokens, 'mode': mode, 'cache': cache}
        if sampling is not None:
            header['sampling'] = sampling
        before = self.readies()
        self.send(header, prompt)
        done = self.wait(rid)
        if done['ev'] == 'done' or not done.get('fatal'):
            self.barrier(before)
        return done, self.tokens(rid)

    def resident(self, rank):
        return list(self.r[rank].driver.resident.tokens), self.r[rank].driver.resident.hw

    def close(self):
        for r in self.r:
            try:
                r.writer.write(b'\n')
            except (OSError, ValueError):
                pass
        for r in self.r:
            r.thread.join(10)
        for r in self.r:
            for f in (r.writer, r.requests):
                try:
                    f.close()
                except OSError:
                    pass
            r.control.close()
            try:
                r.link.source.close()
            except OSError:
                pass
        for s in self.socks:
            s.close()
