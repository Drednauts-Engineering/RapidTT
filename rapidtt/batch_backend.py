"""Frontend side of continuous batching: several requests run in the engine at once (``batch_driver``).

* ``BatchEngineService`` - the ``EngineService`` queue with up to ``max_running`` requests handed to the backend
  concurrently, by priority and then in the order in which they came; a finished request frees its place at once. Idle
  probes run only when nothing is running or waiting.
* ``BatchPairBackend`` - the two engine ranks. Every request goes into rank 1's control FIFO as a ``req`` record:
  the running loop polls it every tick; idle, rank 1 waits on it, forwards the first record to rank 0 and starts the
  batch loop. Events are routed to their request by id.
"""
from __future__ import annotations

import asyncio
import time

from .engine_service import EngineService, Handle, ImageStore
from .pair_transport import PairBackend
from .worker_proto import IMAGE_STORE_TOKENS, ProtocolError, request_record


class BatchEngineService(EngineService):
    def __init__(self, backend, metrics, *, max_running=8, **kw):
        super().__init__(backend, metrics, **kw)
        if not 1 <= max_running <= 32:
            raise ValueError('max_running must be in 1..32')
        self.max_running = max_running
        self.active: set[Handle] = set()

    @property
    def running_count(self):
        return len(self.active)

    def _probe_due(self):
        return super()._probe_due() and not self.active

    def _images_fit(self, h):
        """Whether the ranks can hold the images of h together with those of the running requests."""
        needed = ImageStore.positions([h.req, *(other.req for other in self.active)]) if h.req.images else {}
        return sum(needed.values()) <= IMAGE_STORE_TOKENS

    async def _loop(self):
        while True:
            while not self.waiting or len(self.active) >= self.max_running or not self._images_fit(self.waiting[0]):
                self.wakeup.clear()
                timeout = None
                if (not self.active and self.probe_interval > 0 and
                        callable(getattr(self.backend, 'probe', None))):
                    timeout = self.probe_interval
                    if self._probe_due():
                        wait = self.probe_interval - (time.monotonic() - self.last_activity)
                        if wait <= 0:
                            await self._probe()
                            self.last_activity = time.monotonic()
                            continue
                        timeout = wait
                try:
                    await asyncio.wait_for(self.wakeup.wait(), timeout)
                except asyncio.TimeoutError:
                    pass
            h = self.waiting.pop(0)
            self.metrics.waiting.set(len(self.waiting))
            if h.cancelled:
                continue
            h.state, h.started = 'running', time.monotonic()
            self.active.add(h)
            self.running = h
            self.metrics.running.set(len(self.active))
            self.metrics.queue_time.observe(h.started - h.arrived)
            asyncio.create_task(self._run_one(h), name=f'engine-{h.req.id}')

    async def _run_one(self, h):
        try:
            await self.backend.run(h)
        except asyncio.CancelledError:
            raise
        except Exception as exc:              # noqa: BLE001 - surfaced to the client as a 500
            self.log(f'engine error on {h.req.id}: {exc!r}')
            if not h.done:
                h.push('error', message=f'engine error: {exc}', fatal=not self.backend.healthy)
        finally:
            h.state, h.finished = 'done', time.monotonic()
            self.last_activity = h.finished
            self.active.discard(h)
            self.running = next(iter(self.active), None)
            self.served += 1
            self.metrics.running.set(len(self.active))
            self.metrics.ready.set(1 if self.ready else 0)
            self.metrics.healthy.set(1 if self.backend.healthy else 0)
            if not self.backend.healthy:
                self._fail_waiting('engine became unhealthy')
            self.wakeup.set()

    async def _deadlines(self):
        while True:
            await asyncio.sleep(0.25)
            t = time.monotonic()
            for h in list(self.waiting) + list(self.active):
                if h.req.timeout and t - h.arrived > h.req.timeout and not h.cancelled:
                    self.log(f'request {h.req.id} timed out after {h.req.timeout}s')
                    self.metrics.failures.inc(1, 'timeout')
                    self.cancel(h, 'timeout')

    async def shutdown(self, grace=30.0):
        self.stopping = True
        self.metrics.ready.set(0)
        self._fail_waiting('server is shutting down')
        for h in list(self.active):
            self.cancel(h, 'shutdown')
        t = time.monotonic()
        while self.active and time.monotonic() - t < grace:
            await asyncio.sleep(0.05)
        for task in self.tasks:
            task.cancel()
        await self.backend.close()


class BatchPairBackend(PairBackend):
    def __init__(self, transport, *, max_batch=8, **kw):
        super().__init__(transport, **kw)
        self.max_batch = max_batch
        self.handles: dict[str, Handle] = {}
        self.finished_events: dict[str, asyncio.Event] = {}
        self.sending = asyncio.Lock()          # one request after the other, as ImageStore wants it

    async def start(self):
        await super().start()
        self.info = dict(self.info, batch=self.max_batch)

    def _fifo(self, data: bytes):
        self.t.control_write(request_record(data))

    def cancel(self, request_id):
        if self.loop is not None:
            self.loop.run_in_executor(None, self.t.stop, request_id)

    # ---- events --------------------------------------------------------------------------------------------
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
        rid = ev.get('id')
        h = self.handles.get(rid)
        if h is None:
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
            if ev.get('paged_kv'):
                # Refresh the ready snapshot used by /health at each completion.
                self.info.update({k: ev[k] for k in ('pages_used', 'pages_free', 'swapped_active',
                                                     'preemptions', 'resumes', 'recomputes', 'kv_offload',
                                                     'step_to_step_ms', 'programs_made', 'broken', 'steps', 'chunks', 'pages_lent',
                                                     'experts_from_ram')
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
        if fatal := (kind == 'error' and ev.get('fatal')):
            for other in list(self.handles):
                oh = self.handles[other]
                if not oh.done:
                    oh.push('error', message=ev.get('message', 'engine error'), fatal=fatal)
                self._finish_one(other)

    def _finish_one(self, rid):
        self.handles.pop(rid, None)
        ev = self.finished_events.pop(rid, None)
        if ev is not None:
            ev.set()

    # ---- requests ------------------------------------------------------------------------------------------
    async def run(self, h: Handle):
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
                await self._deliver(h, self._fifo, [other.req for other in self.handles.values()])
            except ProtocolError:                                  # no message can hold this request
                self._finish_one(rid)
                raise
            except (OSError, ValueError, RuntimeError) as exc:     # rank 1's request channel is gone
                self.healthy = self.ready = False
                h.push('error', message=f'engine request channel failed: {exc}', fatal=True)
                self._finish_one(rid)
                return
        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                if time.monotonic() - self.last_event > self.stall_timeout:
                    self.healthy = self.ready = False
                    self.t.log(f'[pair] engine stalled: no event for {self.stall_timeout}s on {rid}')
                    h.push('error', message='engine stalled (no progress); see /health', fatal=True)
                    self._finish_one(rid)
