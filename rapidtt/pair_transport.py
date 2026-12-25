"""The one or two engine ranks behind the HTTP frontend, two of them cross-connected with each other.

Each rank's stdin and stdout are one end of a local socketpair (locally, or through ``ssh -T host cmd``),
so the ranks share the private byte stream ``Link.stdio`` / ``Fabric.initialize`` expect. The other end of a single rank is here.
What follows speaks of two ranks; a single one is also the one with the head, called rank 1 below. Requests, like
cancellations, go through a separate channel to rank 1: ``req`` records and ``stop <id>`` lines into its FIFO,
through a plain ``ssh host 'exec cat > FIFO'`` or a local open; a request is written only at the READY barrier (both
ranks printed ``RAPIDTT_READY``) and rank 1 forwards it to rank 0 on the link stream. The frontend writes into the ranks'
streams (the duplicated *opposite* socket ends) only RELEASE, after both ranks closed: a request there could have a frame
of the faster rank in front of it or inside. Rank stderr carries ``RAPIDTT_EV`` events and diagnostics (written to the log).
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import signal
import socket
import subprocess
import threading
import time

from .engine_service import Backend, Handle, ImageStore
from .serve_teardown import RELEASE
from .worker_proto import EVENT, READY, ProtocolError, encode_request, parse_event, request_record

LOGGED_EVENTS = ('ready', 'error', 'done', 'start', 'reset', 'teardown', 'closed', 'pong')


try:                                   # resolved in the parent: a forked child must not import or dlopen
    import ctypes
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _PRCTL, _SIGNAL = _LIBC.prctl, _LIBC.signal
except (OSError, AttributeError):      # pragma: no cover - non-Linux
    _PRCTL = _SIGNAL = None
_PR_SET_PDEATHSIG = 1


def _die_with_parent(parent):
    """preexec_fn factory for every child (ssh or a local rank).

    * PR_SET_PDEATHSIG = SIGKILL: the child dies with the frontend process even if the frontend is SIGKILLed, so
      the remote SSH sessions close, the ranks see EOF and no worker keeps the devices. SIGKILL
      because SIGTERM may be inherited as ignored (nohup, job runners) and ssh keeps an inherited SIG_IGN.
    * SIGTERM / SIGHUP / SIGINT reset to their defaults for the same reason, so ssh installs its own handlers.
    Only pre-resolved libc calls run in the child, which may be forked while reader threads are running."""
    def preexec():
        if _SIGNAL is not None:
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                _SIGNAL(int(sig), 0)                       # SIG_DFL
        if _PRCTL is not None:
            _PRCTL(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        if os.getppid() != parent:                         # the frontend died before the signal was armed
            os._exit(1)
    return preexec


class PairTransport:
    def __init__(self, commands, *, control_path=None, control_command=None, log_path=None, env=None,
                 startup_timeout=3600.0):
        if len(commands) not in (1, 2):
            raise ValueError('need one command per rank')
        self.commands = [list(c) for c in commands]
        self.ranks = range(len(commands))
        self.control_path, self.control_command = control_path, control_command
        self.log_path = log_path
        self.env = env
        self.startup_timeout = startup_timeout
        self.procs: list[subprocess.Popen] = []
        self.feeds: list[socket.socket] = []    # what is written there, the rank of this number reads
        self.readers: list[threading.Thread] = []
        self.ready_flags = [False for _ in self.ranks]
        self.ready_cv = threading.Condition()
        self.started_events = [None for _ in self.ranks]        # 'ready' event payload per rank
        self.tail = collections.deque(maxlen=400)
        self.dead = None                       # reason once a rank exited unexpectedly
        self.on_event = None                   # callback(rank, event dict), called from reader threads
        self.control = None                    # writer (file object) for stop lines
        self.control_proc = None
        self.closing = False
        self.closed = None                     # exit codes once close() finished
        self.closed_events = [None for _ in self.ranks]         # each rank's 'closed' event (mesh closed, waiting for RELEASE)
        self.released = [False for _ in self.ranks]
        self.feeds_closed = False
        self.teardown = {}                     # shutdown record, filled by close()
        self._log = open(log_path, 'a', buffering=1, encoding='utf-8', errors='replace') if log_path else None
        self.write_lock = threading.Lock()
        self.control_lock = threading.Lock()   # one whole record or stop line at a time into rank 1's FIFO

    def log(self, line):
        self.tail.append(line)
        if self._log:
            try:
                self._log.write(line + '\n')
            except ValueError:
                pass            # closed during shutdown

    # ---- lifecycle -------------------------------------------------------------------------------------------
    def start(self):
        ends = socket.socketpair()
        with ends[0], ends[1]:
            self.feeds = [ends[1-rank].dup() for rank in self.ranks]
            for rank, channel in zip(self.ranks, ends):
                p = subprocess.Popen(self.commands[rank], stdin=channel, stdout=channel, stderr=subprocess.PIPE,
                                     env=self.env, start_new_session=True,
                                     preexec_fn=_die_with_parent(os.getpid()))
                self.procs.append(p)
                t = threading.Thread(target=self._reader, args=(rank, p), name=f'rank{rank}-stderr', daemon=True)
                t.start()
                self.readers.append(t)
        threading.Thread(target=self._monitor, name='pair-monitor', daemon=True).start()

    def _reader(self, rank, proc):
        for raw in proc.stderr:
            line = raw.decode('utf-8', 'replace').rstrip('\r\n')
            if line == READY:
                with self.ready_cv:
                    self.ready_flags[rank] = True
                    self.ready_cv.notify_all()
                continue
            if line.startswith(EVENT):
                ev = parse_event(line)
                if ev is not None:
                    if ev.get('ev') == 'ready':
                        self.started_events[rank] = ev
                    if ev.get('ev') == 'closed':
                        with self.ready_cv:
                            self.closed_events[rank] = ev
                            if not self.closing and self.dead is None:
                                # A rank tore down on its own (signal, lost peer): not serving any more.
                                self.dead = f'rank {rank} closed unexpectedly ({ev.get("error") or ev.get("signal")})'
                            self.ready_cv.notify_all()
                        if self.dead and not self.closing and self.on_event is not None:
                            self.on_event(rank, {'ev': 'exit', 'rank': rank, 'code': None, 'reason': self.dead})
                    if ev.get('ev') in LOGGED_EVENTS:
                        self.log(f'[rank{rank}] {line}')
                    if self.on_event is not None:
                        self.on_event(rank, ev)
                    continue
            self.log(f'[rank{rank}] {line}')

    def _monitor(self):
        while not self.closing:
            for rank, p in enumerate(self.procs):
                rc = p.poll()
                if rc is not None and not self.closing:
                    self.dead = f'rank {rank} exited with code {rc}'
                    self.log(f'[pair] {self.dead}')
                    with self.ready_cv:
                        self.ready_cv.notify_all()
                    if self.on_event is not None:
                        self.on_event(rank, {'ev': 'exit', 'rank': rank, 'code': rc})
                    return
            time.sleep(0.1)

    def wait_barrier(self, timeout=None) -> bool:
        """Block until both ranks are at READY (True) or a rank died / timeout (False)."""
        end = None if timeout is None else time.monotonic() + timeout
        with self.ready_cv:
            while not all(self.ready_flags) and self.dead is None:
                if any(p.poll() is not None for p in self.procs):
                    return False
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self.ready_cv.wait(timeout=0.5 if left is None else min(left, 0.5))
            return self.dead is None and all(p.poll() is None for p in self.procs)

    def send(self, data: bytes):
        """Hand one request (``encode_request`` bytes) to the ranks: a ``req`` record into rank 1's FIFO, which rank 1
        forwards to rank 0. Only valid at the READY barrier."""
        with self.ready_cv:
            if not all(self.ready_flags):
                raise RuntimeError('engine ranks are not at the READY barrier')
            self.ready_flags = [False for _ in self.ranks]
        self.control_write(request_record(data))

    def control_write(self, data: bytes):
        """Write one whole message into rank 1's FIFO (writers never interleave). Raises when there is no channel."""
        with self.control_lock:
            self.open_control()
            if self.control is None:
                raise RuntimeError('no control channel to rank 1 (requests need one)')
            self.control.write(data)
            self.control.flush()

    def open_control(self):
        if self.control is not None:
            return
        if self.control_command:
            self.control_proc = subprocess.Popen(self.control_command, stdin=subprocess.PIPE,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                                 start_new_session=True,
                                                 preexec_fn=_die_with_parent(os.getpid()))
            self.control = self.control_proc.stdin
        elif self.control_path:
            fd = os.open(self.control_path, os.O_WRONLY | os.O_NONBLOCK)
            os.set_blocking(fd, True)
            self.control = os.fdopen(fd, 'wb', buffering=0)

    def stop(self, request_id: str):
        try:
            self.control_write(f'stop {request_id}\n'.encode('ascii'))
        except (OSError, ValueError, RuntimeError) as exc:
            self.log(f'[pair] control channel failed: {exc!r}')

    def wait_closed(self, deadline) -> bool:
        """Both ranks reported ``closed`` (meshes closed, waiting for RELEASE); False on timeout or a rank exit."""
        with self.ready_cv:
            while not all(self.closed_events):
                if any(p.poll() is not None for p in self.procs):
                    return False
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.ready_cv.wait(timeout=min(left, 0.5))
            return True

    def _release(self, ranks):
        """RELEASE to the given ranks."""
        with self.write_lock:
            for rank in ranks:
                if self.released[rank] or not self.feeds or self.feeds_closed:
                    continue
                try:
                    self.feeds[rank].sendall(RELEASE)
                except OSError:
                    pass
                self.released[rank] = True

    def _close_feeds(self):
        with self.write_lock:
            for sock in self.feeds:
                try:
                    sock.close()
                except OSError:
                    pass
            self.feeds_closed = True

    def _wait_exits(self, deadline):
        """Wait until every rank exited. Meanwhile release each rank that reports ``closed``, and once any rank has
        exited drop the launcher's socket duplicates, so a surviving rank reads EOF (its peer is gone) and runs its
        own teardown instead of waiting for requests. True when all exited."""
        while any(p.poll() is None for p in self.procs):
            if time.monotonic() >= deadline:
                return False
            if not self.feeds_closed:
                self._release([r for r, ev in enumerate(self.closed_events) if ev is not None])
                if any(p.poll() is not None for p in self.procs):
                    self._close_feeds()
            time.sleep(0.1)
        return True

    def close(self, timeout=300.0):
        """Graceful shutdown (serve_teardown): a shutdown request at the READY barrier starts the synchronized teardown
        on both ranks; once BOTH report ``closed`` they get RELEASE together and exit. On error paths each rank that
        reports ``closed`` is released on its own. Ranks that do not exit in time get SIGTERM (their teardown still
        closes the mesh), then SIGKILL. Idempotent: returns the exit codes."""
        if self.closed is not None:
            return self.closed
        self.closing = True
        t0 = time.monotonic()
        end = t0 + timeout
        rec = self.teardown = dict(shutdown_sent=False, both_closed=False, released=False, escalated=[],
                                   dead=self.dead)
        try:
            if self.dead is None and self.wait_barrier(timeout=min(timeout, 60.0)):
                try:
                    self.control_write(request_record(encode_request({'op': 'shutdown'})))
                except (OSError, ValueError, RuntimeError) as exc:
                    self.log(f'[pair] shutdown request not delivered: {exc!r}')
                rec['shutdown_sent'] = round(time.monotonic() - t0, 3)
                if self.wait_closed(end):
                    rec['both_closed'] = round(time.monotonic() - t0, 3)
                    self._release(self.ranks)
                    rec['released'] = True
        finally:
            if not self._wait_exits(end):
                for rank, p in enumerate(self.procs):
                    if p.poll() is None:
                        self.log(f'[pair] rank {rank} (pid {p.pid}) did not exit; SIGTERM')
                        rec['escalated'].append(f'rank{rank}:TERM')
                        _signal_group(p, signal.SIGTERM)
                if not self._wait_exits(time.monotonic() + 60):
                    for rank, p in enumerate(self.procs):
                        if p.poll() is None:
                            self.log(f'[pair] rank {rank} (pid {p.pid}) still running; SIGKILL')
                            rec['escalated'].append(f'rank{rank}:KILL')
                            _signal_group(p, signal.SIGKILL)
                for p in self.procs:
                    p.wait()
            self._close_feeds()
            if self.control_proc is not None:
                try:
                    self.control_proc.stdin.close()
                except OSError:
                    pass
                try:
                    self.control_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.control_proc.kill()
            elif self.control is not None:
                try:
                    self.control.close()
                except OSError:
                    pass
            for t in self.readers:
                t.join(timeout=5)
            for p in self.procs:
                if p.stderr is not None:
                    p.stderr.close()
            rec['seconds'] = round(time.monotonic() - t0, 3)
            rec['closed'] = [dict(graceful=bool(ev.get('graceful')), mesh_closed=bool(ev.get('mesh_closed')),
                                  ok=bool(ev.get('ok')), signal=ev.get('signal'), error=ev.get('error'),
                                  timeline=ev.get('timeline')) if ev else None for ev in self.closed_events]
            rec['graceful'] = bool(rec['released'] and all(c and c['graceful'] for c in rec['closed']))
            self.log(f'[pair] teardown {json.dumps({k: v for k, v in rec.items() if k != "closed"})}')
            if self._log:
                self._log.close()
                self._log = None
        self.closed = [p.returncode for p in self.procs]
        rec['exit_codes'] = self.closed
        return self.closed


def _signal_group(p, sig):
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            p.send_signal(sig)
        except ProcessLookupError:
            pass


class PairBackend(Backend):
    """``stall_timeout``: a running request with no engine event for this long (prefill reports progress about
    every 1k tokens, decode every block) marks the engine unhealthy instead of waiting forever."""

    def __init__(self, transport: PairTransport, *, stall_timeout=900.0, close_timeout=300.0):
        self.t = transport
        self.stall_timeout = stall_timeout
        self.close_timeout = close_timeout
        self.last_event = time.monotonic()
        self.loop = None
        self.current: Handle | None = None
        self.started = None
        self.info = {'backend': 'pair'}
        self.ready = False
        self.healthy = True
        self.resident = 0
        self.images = ImageStore()
        self.finished = None
        self.probe_id = None
        self.probe_done = None
        self.probe_error = None
        self.probes = 0

    @property
    def teardown(self):
        return self.t.teardown

    async def start(self):
        self.loop = asyncio.get_running_loop()
        self.t.on_event = self._threadsafe
        # Spawn from the event-loop thread (not a pool thread): PR_SET_PDEATHSIG follows the spawning thread.
        self.t.start()
        ok = await self.loop.run_in_executor(None, self.t.wait_barrier, self.t.startup_timeout)
        if not ok:
            self.healthy = False
            raise RuntimeError(f'engine ranks failed to start: {self.t.dead or "timeout"}')
        self.info = dict(backend='pair', **((self.t.started_events[-1] or {}).get('info') or {}))
        await self.loop.run_in_executor(None, self.t.open_control)
        self.ready = True

    def _threadsafe(self, rank, ev):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._event, rank, ev)

    def _event(self, rank, ev):
        kind = ev.get('ev')
        h = self.current
        self.last_event = time.monotonic()
        if kind == 'exit':
            self.healthy = False
            self.ready = False
            if h is not None and not h.done:
                h.push('error', message=f'engine rank {rank} exited (code {ev.get("code")})', fatal=True)
                self._finish()
            return
        if kind == 'error' and ev.get('fatal'):
            self.healthy = False
            self.ready = False
        if self.probe_id is not None and ev.get('id') == self.probe_id and kind in ('pong', 'error'):
            self.probe_error = None if kind == 'pong' else ev.get('message', 'probe failed')
            self.probe_done.set()
            return
        if h is None or ev.get('id') != h.req.id:
            if kind == 'error':
                self.t.log(f'[pair] engine error event outside a request: {ev}')
            return
        if kind == 'start':
            h.cached, h.cache_reason = ev.get('cached', 0), ev.get('reason')
            h.push('start', **ev)
        elif kind == 'prefill':
            h.push('prefill', **ev)
        elif kind == 'tok':
            h.push('tokens', ids=ev.get('ids', []), lp=ev.get('lp'), t=ev.get('t'), p=ev.get('p', 0))
        elif kind == 'done':
            self.resident = ev.get('resident', 0)
            h.finish = ev.get('finish')
            h.prefill_s = ev.get('prefill_s')
            h.push('done', **ev)
            self._finish()
        elif kind == 'error':
            h.push('error', message=ev.get('message', 'engine error'), fatal=bool(ev.get('fatal')))
            self._finish()

    def _finish(self):
        self.current = None
        if self.finished is not None:
            self.finished.set()

    async def _deliver(self, h: Handle, write, running):
        """Hand the message of a request to write(), with the pixels that the ranks lack. running: as in ImageStore.plan()."""
        fields, pixels, held = self.images.plan(h.req, running)
        await self.loop.run_in_executor(
            None, lambda: write(encode_request({**h.req.header(), **fields}, h.req.prompt, pixels)))
        self.images.held = held

    async def run(self, h: Handle):
        if not self.healthy:
            h.push('error', message='engine is unhealthy', fatal=True)
            return
        ok = await self.loop.run_in_executor(None, self.t.wait_barrier, None)
        if not ok:
            self.healthy = False
            h.push('error', message=f'engine unavailable: {self.t.dead}', fatal=True)
            return
        if h.cancelled:
            h.push('done', finish='cancelled', n=0, cached=0, reason=h.cancelled)
            return
        self.current = h
        self.finished = asyncio.Event()
        self.last_event = time.monotonic()
        try:
            await self._deliver(h, self.t.send, [h.req])
        except ProtocolError:                                  # no message can hold this request
            self._finish()
            raise
        except (OSError, ValueError, RuntimeError) as exc:     # rank 1's request channel is gone
            self.healthy = self.ready = False
            h.push('error', message=f'engine request channel failed: {exc}', fatal=True)
            self._finish()
            return
        while not self.finished.is_set():
            try:
                await asyncio.wait_for(self.finished.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                if time.monotonic() - self.last_event > self.stall_timeout:
                    self.healthy = self.ready = False
                    self.t.log(f'[pair] engine stalled: no event for {self.stall_timeout}s on {h.req.id}')
                    h.push('error', message='engine stalled (no progress); see /health', fatal=True)
                    self._finish()

    async def probe(self):
        """Idle probe: one digest round trip between the ranks over the engine link (TT-Fabric). Returns seconds."""
        timeout = 60.
        if not self.healthy:
            raise RuntimeError('engine is unhealthy')
        ok = await self.loop.run_in_executor(None, self.t.wait_barrier, timeout)
        if not ok:
            raise RuntimeError(f'ranks not at the READY barrier: {self.t.dead or "timeout"}')
        self.probes += 1
        self.probe_id, self.probe_done, self.probe_error = f'probe-{self.probes}', asyncio.Event(), None
        started = time.monotonic()
        try:
            data = encode_request({'op': 'ping', 'id': self.probe_id})
            await self.loop.run_in_executor(None, self.t.send, data)
            await asyncio.wait_for(self.probe_done.wait(), timeout)
        finally:
            self.probe_id = None
        if self.probe_error:
            raise RuntimeError(self.probe_error)
        return time.monotonic() - started

    def cancel(self, request_id):
        if self.loop is not None:
            self.loop.run_in_executor(None, self.t.stop, request_id)

    async def close(self):
        self.ready = False
        if self.loop is not None:
            await self.loop.run_in_executor(None, self.t.close, self.close_timeout)
