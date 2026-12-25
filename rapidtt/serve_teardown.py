"""The end of an engine, for the decode CLI and the server, and the server's shutdown around it.

``run.engine`` opens the cards and is the only one that closes them, through ``close_engine``. Every step runs even if
one before it failed. After a failure no rank waits for the other, which may be gone. If the other rank alone fails
after the last frame between them, this one waits for it at the barrier of step 1.

  1  link            card 0 finishes its queue, both hosts meet at a Metal barrier, the socket traces are released.
                     After a failure: the traces only, no barrier
  2  engine          recorded steps, draft, n-gram table and KV leave the cards, then the weights and their windows in
                     host memory
  3  drain, barrier  every card finishes its queue and both hosts meet again, directly before step 4: step 2 takes a
                     different time on each host. Only after a good end, and if step 1 went well; a failure here is
                     noted and does not keep the cards open
  4  cards           the parent mesh, then each submesh once: both hosts stop their fabric routers inside one barrier
                     window, with nothing in flight

A server does more around it:

  0  Driver.shutdown (after the frontend's shutdown line at the READY barrier) gc; drain every card; SHUTDOWN digest both
                     ways over the engine link (both ranks at the same frame position, sockets empty afterwards); drain
  5  post-close      ``released`` (nothing in this process holds a TT-NN object), ``closed`` event, then wait for the
                     frontend's RELEASE, which it sends only when BOTH ranks reported closed: no rank exits while the
                     other host still holds an open mesh or fabric, or its Metal control channel runs over this SSH pipe

After an exception, a signal or EOF on the request channel there is no peer communication (the peer may be gone), and
the cards are still closed. stderr never raises (a broken pipe switches fd 1/2 to a local log). A signal while idle at
READY starts the error path at once; during a request it is a stop request (rank 1 stops both ranks at the next block,
then the loop raises).

Why the submeshes: in TT-Metal 0.84 ``close_mesh_device`` on the parent mesh releases only the parent's share of the
physical devices; ``DeviceManager::close_devices`` (dispatch teardown and the fabric routers' termination signal) runs
when the LAST MeshDevice holding them - parent or submesh - is closed or destroyed. nanobind abandons a handle that is
left at interpreter exit. Then nobody tells the routers to stop, Metal's exit teardown resets ERISC1 under the live router
and leaves ERISC0 spinning in its kernel, and the next ``open_mesh_device()`` fails until a board reset.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import gc
import io
import os
import signal
import sys
import threading
import time
import traceback

RELEASE = b'RAPIDTT_RELEASE\n'
EXIT_OK, EXIT_ERROR, EXIT_SIGNAL, EXIT_CHANNEL = 0, 1, 3, 4       # all < 128: the codes from there on mean a signal


class Terminated(BaseException):
    """A signal asked this rank to stop (BaseException: no ``except Exception`` in the engine swallows it)."""

    def __init__(self, signum):
        super().__init__(f'signal {signum}')
        self.signum = signum


class Teardown:
    def __init__(self, rank=None, emit=None):
        self.rank = rank
        self.emit_fn = emit
        self.phase = 'serving'          # serving -> shutdown -> teardown -> closed
        self.idle = False               # main thread blocked reading the next request
        self.signal = None              # first signal received
        self.graceful = False           # Driver.shutdown completed (peer digest matched)
        self.fabric_ok = None           # Fabric.close(success=True) completed (None: not a Fabric engine)
        self.mesh_closed = False
        self.marks: list[tuple[str, float]] = []
        self.started = time.monotonic()
        self.link = None
        self.model = None

    # ---- timeline ----------------------------------------------------------------------------------------------
    def mark(self, phase, **fields):
        self.marks.append((phase, round(time.monotonic() - self.started, 6)))
        if self.emit_fn is not None:
            try:
                self.emit_fn('teardown', phase=phase, **fields)
            except Exception:          # noqa: BLE001 - diagnostics must never break the teardown
                pass

    # ---- signals -----------------------------------------------------------------------------------------------
    def install_signals(self):
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, self._on_signal)

    def _on_signal(self, signum, _frame):
        if self.signal is not None:
            return                      # never interrupt a teardown already in progress
        self.signal = signum
        try:
            print(f'serve_worker: signal {signum} in phase {self.phase}; stopping', file=sys.stderr, flush=True)
        except Exception:              # noqa: BLE001
            pass
        if self.phase == 'serving' and self.idle:
            raise Terminated(signum)

    @property
    def stop_requested(self) -> bool:
        return self.signal is not None

    def check_stop(self):
        """At a request boundary: a signal that arrived during the request ends serving now."""
        if self.signal is not None and self.phase == 'serving':
            raise Terminated(self.signal)

    @contextmanager
    def waiting(self):
        """For a request: a signal ends serving at once. One that came since the last look, too: whoever sees READY may send it before the wait begins."""
        self.idle = True
        try:
            self.check_stop()
            yield
        finally:
            self.idle = False

    def release_engine(self):
        """Drop this rank's references to the engine (Executor, device, link) and collect, so nothing that holds a
        TT-NN object is left at interpreter exit (where nanobind abandons it). Also undoes rapidtt.v41.gc_quiet's
        ``gc.freeze()``: frozen objects are never collected.
        True when the engine was freed."""
        import weakref
        model, self.model, self.link = self.model, None, None
        try:
            ref = weakref.ref(model) if model is not None else None
        except TypeError:
            ref = None
        del model
        gc.unfreeze()        # rapidtt.v41.gc_quiet froze the engine into the permanent generation, which collect() skips
        gc.collect()
        freed = None if ref is None else ref() is None
        self.mark('released', freed=freed)
        return freed

    # ---- post-close --------------------------------------------------------------------------------------------
    def finish(self, ok, error=None):
        self.phase = 'closed'
        if self.emit_fn is not None:
            try:
                self.emit_fn('closed', ok=bool(ok), graceful=bool(ok and self.graceful and self.fabric_ok is not False),
                             mesh_closed=self.mesh_closed, signal=self.signal, error=error,
                             timeline=[[p, t] for p, t in self.marks])
            except Exception:          # noqa: BLE001
                pass

    @staticmethod
    def wait_release(source, timeout) -> str:
        """Block until the frontend's RELEASE (sent once both ranks reported closed), EOF, or timeout.
        Reads exactly len(RELEASE) bytes: anything after it stays in the pipe."""
        if source is None:
            return 'no-channel'
        result = {}

        def read():
            buf = b''
            try:
                while len(buf) < len(RELEASE):
                    part = source.read(len(RELEASE) - len(buf))
                    if not part:
                        result['eof'] = True
                        break
                    buf += part
            except (OSError, ValueError) as exc:
                result['error'] = repr(exc)
            result['data'] = buf
        t = threading.Thread(target=read, name='release-wait', daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            return 'timeout'
        if result.get('data') == RELEASE:
            return 'released'
        if result.get('eof') and not result.get('data'):
            return 'eof'
        return 'unexpected'


def close_engine(link, device, model, graceful, td):
    """Close what run.engine() opened. link: a connected or failed Fabric, or None. graceful: the work ended well."""
    td.phase = 'teardown'
    aligned = False
    try:
        if link is not None:
            td.mark('fabric-close', success=graceful)
            td.fabric_ok = False
            link.close(success=graceful)
            td.fabric_ok = aligned = graceful
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            if device is not None:
                device.close(partial(meet, device, aligned, td))
                td.mesh_closed = True
                td.mark('mesh-closed')


def meet(device, aligned, td):
    """The mesh is next to close. aligned: so it is on the other host, wait for it with nothing in flight here."""
    if aligned:
        try:
            td.mark('drain', cards=len(device.cards))
            for card in device.cards:
                device.tt.synchronize_device(card)
            td.mark('barrier')
            device.tt.distributed_context_barrier()
        except Exception as exc:          # noqa: BLE001 - said, not raised
            error = f'{type(exc).__name__}: {exc}'[:300]
            td.mark('align-failed', error=error)
            print(f'the cards are closed without the other host: {error}', file=sys.stderr, flush=True)
    td.mark('close-mesh')


class SafeStream(io.TextIOBase):
    """``sys.stderr``/``sys.stdout`` replacement that never raises. On a broken pipe (frontend or SSH gone) it points
    fd 1 and 2 at ``fallback`` (a local log) and keeps writing there, so that what the teardown prints cannot abort it
    and native diagnostics are kept."""

    def __init__(self, stream, fallback, fd=2, targets=(1, 2)):
        self._s, self._fallback, self._fd, self._targets = stream, fallback, fd, tuple(targets)
        self.switched = False

    def write(self, s):
        # Write-through: nothing may sit in a buffer of a stream that can break (it would be lost on the switch).
        try:
            n = self._s.write(s)
            self._s.flush()
            return n
        except (OSError, ValueError):
            self._switch()
            try:
                n = self._s.write(s)
                self._s.flush()
                return n
            except (OSError, ValueError):
                return len(s)

    def flush(self):
        try:
            self._s.flush()
        except (OSError, ValueError):
            self._switch()

    def _switch(self):
        if self.switched:
            return
        self.switched = True
        try:
            fd = os.open(self._fallback, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        except OSError:
            fd = os.open(os.devnull, os.O_WRONLY)
        for target in self._targets:
            try:
                os.dup2(fd, target)
            except OSError:
                pass
        if self._fd in self._targets:
            os.close(fd)
            fd = self._fd
        self._s = io.TextIOWrapper(io.FileIO(fd, 'w', closefd=self._fd not in self._targets), encoding='utf-8',
                                   errors='replace', line_buffering=True)
        self._s.write(f'--- {time.strftime("%Y-%m-%dT%H:%M:%S")} output pipe broken; continuing here ---\n')

    def fileno(self):
        return self._fd

    def isatty(self):
        return False

    def writable(self):
        return True

    @property
    def encoding(self):
        return 'utf-8'

    @property
    def errors(self):
        return 'replace'


def orphan_watch(interval):
    """If the launching shell disappears (abrupt coordinator / SSH loss): SIGTERM ourselves, i.e. take the
    teardown path that still closes the mesh; hard exit only if that teardown hangs for five minutes."""
    parent = os.getppid()

    def watch():
        while True:
            time.sleep(interval)
            if os.getppid() != parent:
                try:
                    print(f'serve_worker: parent {parent} exited; stopping', file=sys.stderr, flush=True)
                except Exception:      # noqa: BLE001
                    pass
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(300)
                os._exit(EXIT_SIGNAL)
    threading.Thread(target=watch, name='orphan-watch', daemon=True).start()


def describe(exc: BaseException) -> str:
    return ''.join(traceback.format_exception_only(type(exc), exc)).strip()


def drop_tracebacks(exc):
    """Detach the frames of an exception chain (their locals hold the engine, the device and the link)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        exc.__traceback__ = None
        exc = exc.__cause__ or exc.__context__
