from __future__ import annotations

import asyncio
import collections
import gc
import json
import threading
import time
import traceback
from contextlib import nullcontext
from functools import partial

from .engine_service import Backend, Handle, ImageStore
from .link import Alone
from .serve_teardown import Teardown, describe, drop_tracebacks
from .worker_proto import ProtocolError, event_line

LOGGED_EVENTS = ('ready', 'error', 'done', 'start', 'reset', 'teardown', 'closed', 'pong')


class DirectControl:
    direct = True

    def __init__(self, teardown=None):
        self.teardown = teardown
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self.requests = collections.deque()
        self.stopped: dict[str, None] = {}
        self.fd = None
        self.keep = None
        self.closed = False

    def _drain(self):
        return

    def wait(self, timeout):
        with self._cv:
            if not self.requests and not self.stopped and not self.closed:
                self._cv.wait(timeout=timeout)

    def asked(self):
        with self._lock:
            return bool(self.requests) and self.requests[0][0].get('op', 'generate') == 'generate'

    def news(self):
        with self._lock:
            return bool(self.requests)

    def push_request(self, header, prompt, pixels):
        with self._cv:
            self.requests.append((header, prompt, pixels))
            self._cv.notify_all()

    def push_op(self, header):
        self.push_request(header, [], {})

    def next_request(self, watch=None):
        with self._cv:
            while not self.requests:
                if self.closed or (self.teardown is not None and self.teardown.stop_requested):
                    return None
                self._cv.wait(timeout=0.5)
            return self.requests.popleft()

    def add(self, rid):
        with self._cv:
            self.stopped[rid] = None
            while len(self.stopped) > 4096:
                self.stopped.pop(next(iter(self.stopped)))
            self._cv.notify_all()

    def should_stop(self, rid) -> bool:
        with self._lock:
            return rid in self.stopped

    def forget(self, rid):
        with self._lock:
            self.stopped.pop(rid, None)

    def close(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()


class DirectBackend(Backend):
    def __init__(self, worker_args, *, log_path=None, startup_timeout=3600.0, stall_timeout=900.0,
                 close_timeout=300.0, max_batch=1, builder=None):
        self.worker_args = list(worker_args)
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.stall_timeout = stall_timeout
        self.close_timeout = close_timeout
        self.max_batch = max_batch
        self._builder = builder
        self._log = open(log_path, 'a', buffering=1, encoding='utf-8', errors='replace') if log_path else None
        self._log_lock = threading.Lock()
        self.control = DirectControl()
        self.td = None
        self._thread = None
        self._started = False
        self._closed = False
        self._ready_cv = threading.Condition()
        self._ready_flag = False
        self._closed_event = None
        self.dead = None
        self.exit_codes = []
        self.teardown = {}
        self.loop = None
        self.info = {'backend': 'direct'}
        self.ready = False
        self.healthy = True
        self.resident = 0
        self.images = ImageStore()
        self.handles: dict[str, Handle] = {}
        self.finished_events: dict[str, asyncio.Event] = {}
        self.sending = None
        self.last_event = time.monotonic()
        self.probe_id = None
        self.probe_done = None
        self.probe_error = None
        self.probes = 0
        self.reset_id = None
        self.reset_done = None
        self.reset_error = None
        self.resets = 0
        self._t0 = time.monotonic()

    @property
    def started_worker(self):
        return self._started

    def _log_line(self, line):
        with self._log_lock:
            if self._log is not None:
                try:
                    self._log.write(line + '\n')
                except ValueError:
                    pass

    def _emit(self, kind, **fields):
        ev = dict(ev=kind, rank=0, **fields)
        if kind in LOGGED_EVENTS:
            self._log_line(f'[rank0] {event_line(kind, rank=0, **fields)}')
        if kind == 'ready':
            with self._ready_cv:
                self.info = dict(backend='direct', **(fields.get('info') or {}))
                self._ready_flag = True
                self._ready_cv.notify_all()
        elif kind == 'closed':
            with self._ready_cv:
                self._closed_event = ev
                self._ready_cv.notify_all()
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._event, 0, ev)

    def _worker_main(self):
        td = Teardown(rank=0, emit=self._emit)
        self.td = td
        self.control.teardown = td
        failure = None
        try:
            if self._builder is not None:
                self._builder(self.control, self._emit, td)
            else:
                self._run_worker(td)
        except BaseException as exc:
            failure = exc
            if isinstance(exc, Exception):
                traceback.print_exception(exc, limit=-12)
            self._log_line(f'[rank0] serve_worker: {describe(exc)}')
            if not self._ready_flag:
                self.dead = describe(exc)[:2000]
                with self._ready_cv:
                    self._ready_cv.notify_all()
        error = None if failure is None else describe(failure)[:2000]
        code = 0 if failure is None else 1
        drop_tracebacks(failure)
        td.release_engine()
        td.finish(failure is None, error)
        self.exit_codes = [code]
        if failure is not None and self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._event, 0, {'ev': 'exit', 'rank': 0, 'code': code, 'reason': error})

    def _run_worker(self, td):
        from . import serve_worker
        ours, engine, rest = serve_worker._options(self.worker_args)
        if ours.toy:
            from .v41.toy import ToyExecutor
            from .v41.toy_slots import ToyMultiExecutor, ToyPrefill
            from .paged_kv import parse_kv_pool
            link = Alone()
            eos = not ours.toy_no_eos
            if ours.batching:
                pool = None if ours.kv_pool is None else parse_kv_pool(ours.kv_pool)
                model = ToyMultiExecutor.create(link, step_delay=ours.toy_delay, eos=eos, pool_tokens=pool, slots=ours.kv_slots)
            else:
                model = ToyExecutor.create(link, ngram_ahead=ours.toy_pf, step_delay=ours.toy_delay, eos=eos)
            td.link, td.model = link, model
            try:
                options = dict(lookahead=engine.lookahead, chunk=engine.chunk or 16, teardown=td, emit=self._emit)
                if ours.batching:
                    from .batch_driver import BatchDriver
                    with nullcontext(ToyPrefill(model) if ours.chunked_prefill else None) as cp:
                        BatchDriver(model, link, control=self.control, max_batch=ours.batch, radix_cache=ours.radix_cache,
                                    radix_snapshot_gb=ours.radix_snapshot_gb, chunked_prefill=cp, **options).serve_forever()
                else:
                    from .serve_engine import Driver
                    Driver(model, link, control=self.control, **options).serve_forever()
            finally:
                td.phase = 'teardown'
                td.fabric_ok = True
                td.mark('close-mesh')
                model.close()
                td.mesh_closed = True
                td.mark('mesh-closed')
            return
        from . import run
        args, on_nn = serve_worker.engine_options(ours, rest), run.ON_NN
        if on_nn:
            build = partial(run.engine, args, teardown=td, slots=ours.kv_slots, pool_tokens=ours.kv_pool, minimum=ours.minimum)
            reading = serve_worker._chunks
        else:
            from .v41.batch_plans import BatchPlanCache
            build = partial(run.engine, args, plans=BatchPlanCache if ours.batching else None, teardown=td)
            reading = serve_worker.prefill
        with build() as model:
            link = model.link
            td.link, td.model = link, model
            options = dict(lookahead=engine.lookahead, chunk=engine.chunk or 16, teardown=td, emit=self._emit)
            if on_nn:
                from .nn.driver import Driver as BatchDriver
            elif ours.batching:
                from .batch_driver import BatchDriver
            else:
                from .serve_engine import Driver
                if ours.warmup == 'auto' and serve_worker.should_warm(model):
                    model.warm_verifier()
                Driver(model, link, control=self.control, **options).serve_forever()
                return
            with reading(model, ours) as chunked_prefill:
                options.update(chunked_prefill=chunked_prefill, dspark_multi=ours.dspark_multi,
                               kv_offload_gb=serve_worker._offload(ours, link, on_nn),
                               kv_offload_min_tokens=ours.kv_offload_min_tokens)
                from . import host_sampler
                host_sampler.library()
                BatchDriver(model, link, control=self.control, max_batch=ours.batch, radix_cache=ours.radix_cache,
                            radix_snapshot_gb=ours.radix_snapshot_gb, **options).serve_forever()

    async def start(self):
        self.loop = asyncio.get_running_loop()
        self.sending = asyncio.Lock()
        self._t0 = time.monotonic()
        self._started = True
        self._thread = threading.Thread(target=self._worker_main, name='rapidtt-direct', daemon=False)
        self._thread.start()
        ok = await self.loop.run_in_executor(None, self._wait_ready, self.startup_timeout)
        if not ok:
            self.healthy = False
            raise RuntimeError(f'direct engine failed to start: {self.dead or "timeout"}')
        if self.max_batch > 1:
            self.info = dict(self.info, batch=self.max_batch)
        self.ready = True

    def _wait_ready(self, timeout):
        end = time.monotonic() + timeout
        with self._ready_cv:
            while not self._ready_flag and self.dead is None:
                if self._thread is not None and not self._thread.is_alive():
                    return False
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._ready_cv.wait(timeout=min(left, 0.5))
            return self._ready_flag and self.dead is None

    def _event(self, rank, ev):
        kind = ev.get('ev')
        self.last_event = time.monotonic()
        if kind == 'exit' or (kind == 'error' and ev.get('fatal') and ev.get('id') not in self.handles):
            self.healthy = False
            self.ready = False
            why = (f'engine rank {rank} exited (code {ev.get("code")})' if kind == 'exit'
                   else ev.get('message', 'engine error'))
            for rid in list(self.handles):
                h = self.handles[rid]
                if not h.done:
                    h.push('error', message=why, fatal=True)
                self._finish_one(rid)
            return
        if kind == 'error' and ev.get('fatal'):
            self.healthy = False
            self.ready = False
        if self.probe_id is not None and ev.get('id') == self.probe_id and kind in ('pong', 'error'):
            self.probe_error = None if kind == 'pong' else ev.get('message', 'probe failed')
            self.probe_done.set()
            return
        if self.reset_id is not None and (ev.get('id') == self.reset_id and kind in ('reset', 'error') or (kind == 'reset' and ev.get('id') is None)):
            self.reset_error = None if kind == 'reset' else ev.get('message', 'reset failed')
            self.reset_done.set()
            return
        rid = ev.get('id')
        h = self.handles.get(rid)
        if h is None:
            if kind == 'error':
                self._log_line(f'[direct] engine error event outside a request: {ev}')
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
            if ev.get('paged_kv'):
                self.info.update({k: ev[k] for k in ('pages_used', 'pages_free', 'swapped_active',
                                                     'preemptions', 'resumes', 'recomputes', 'kv_offload',
                                                     'step_to_step_ms', 'programs_made', 'broken', 'steps', 'chunks',
                                                     'pages_lent', 'experts_from_ram')
                                  if k in ev})
            h.finish = ev.get('finish')
            h.prefill_s = ev.get('prefill_s')
            h.push('done', **ev)
            self._finish_one(rid)
        elif kind == 'error':
            if 'broken' in ev:
                self.info['broken'] = ev['broken']
            h.push('error', message=ev.get('message', 'engine error'), fatal=bool(ev.get('fatal')))
            self._finish_one(rid)
        if kind == 'error' and ev.get('fatal'):
            for other in list(self.handles):
                oh = self.handles[other]
                if not oh.done:
                    oh.push('error', message=ev.get('message', 'engine error'), fatal=True)
                self._finish_one(other)

    def _finish_one(self, rid):
        self.handles.pop(rid, None)
        ev = self.finished_events.pop(rid, None)
        if ev is not None:
            ev.set()

    async def run(self, h: Handle):
        if self.sending is None:
            self.sending = asyncio.Lock()
        rid, done = h.req.id, asyncio.Event()
        async with self.sending:
            if not self.healthy:
                h.push('error', message='engine is unhealthy', fatal=True)
                return
            if h.cancelled:
                h.push('done', finish='cancelled', n=0, cached=0, reason=h.cancelled)
                return
            if rid in self.handles:
                h.push('error', message=f'request id {rid} is already running', fatal=False)
                return
            self.handles[rid], self.finished_events[rid] = h, done
            self.last_event = time.monotonic()
            try:
                fields, pixels, held = self.images.plan(h.req, [other.req for other in self.handles.values()])
                header = {**h.req.header(), **fields}
                self.control.push_request(header, list(h.req.prompt), pixels)
                self.images.held = held
            except ProtocolError:
                self._finish_one(rid)
                raise
            except Exception as exc:
                self.healthy = self.ready = False
                h.push('error', message=f'direct request dispatch failed: {exc}', fatal=True)
                self._finish_one(rid)
                return
        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                if time.monotonic() - self.last_event > self.stall_timeout:
                    self.healthy = self.ready = False
                    self._log_line(f'[direct] engine stalled: no event for {self.stall_timeout}s on {rid}')
                    h.push('error', message='engine stalled (no progress); see /health', fatal=True)
                    self._finish_one(rid)

    def cancel(self, request_id):
        self.control.add(request_id)

    async def probe(self):
        timeout = 60.0
        if not self.healthy:
            raise RuntimeError('engine is unhealthy')
        self.probes += 1
        self.probe_id, self.probe_done, self.probe_error = f'probe-{self.probes}', asyncio.Event(), None
        started = time.monotonic()
        try:
            self.control.push_op({'op': 'ping', 'id': self.probe_id})
            await asyncio.wait_for(self.probe_done.wait(), timeout)
        finally:
            self.probe_id = None
        if self.probe_error:
            raise RuntimeError(self.probe_error)
        return time.monotonic() - started

    async def reset_prefix_cache(self, timeout=30.0):
        if not self.healthy:
            raise RuntimeError('engine is unhealthy')
        self.resets += 1
        self.reset_id, self.reset_done, self.reset_error = f'reset-{self.resets}', asyncio.Event(), None
        try:
            self.control.push_op({'op': 'reset', 'id': self.reset_id})
            await asyncio.wait_for(self.reset_done.wait(), timeout)
        finally:
            self.reset_id = None
        if self.reset_error:
            raise RuntimeError(self.reset_error)
        self.images.held.clear()
        self.resident = 0

    def close_sync(self):
        if self._closed:
            return self.exit_codes
        self._closed = True
        self.ready = False
        t0 = time.monotonic()
        rec = self.teardown = dict(shutdown_sent=False, both_closed=False, released=False, escalated=[],
                                   dead=self.dead)
        if self._thread is not None and self._thread.is_alive():
            self.control.push_op({'op': 'shutdown'})
            rec['shutdown_sent'] = round(time.monotonic() - t0, 3)
            self._thread.join(timeout=self.close_timeout)
            if self._thread.is_alive():
                rec['escalated'].append('rank0:JOIN_TIMEOUT')
                self.exit_codes = [124]
            else:
                rec['both_closed'] = round(time.monotonic() - t0, 3)
                rec['released'] = True
        elif self._started:
            rec['both_closed'] = round(time.monotonic() - t0, 3)
            rec['released'] = bool(self._closed_event)
        self.control.close()
        gc.collect()
        ev = self._closed_event
        rec['seconds'] = round(time.monotonic() - t0, 3)
        rec['closed'] = [dict(graceful=bool(ev.get('graceful')), mesh_closed=bool(ev.get('mesh_closed')),
                              ok=bool(ev.get('ok')), signal=ev.get('signal'), error=ev.get('error'),
                              timeline=ev.get('timeline')) if ev else None]
        rec['graceful'] = bool(rec['released'] and ev and ev.get('graceful') and self.exit_codes == [0])
        rec['exit_codes'] = list(self.exit_codes)
        self._log_line(f'[direct] teardown {json.dumps({k: v for k, v in rec.items() if k != "closed"})}')
        with self._log_lock:
            if self._log is not None:
                self._log.close()
                self._log = None
        return self.exit_codes

    async def close(self):
        self.ready = False
        if self.loop is not None:
            await self.loop.run_in_executor(None, self.close_sync)
        else:
            self.close_sync()
