"""Engine service of the HTTP frontend: FIFO admission, one running request, cancellation, timeouts, metrics.

The 1M graph holds a single sequence, so requests run one at a time in arrival order (``priority`` breaks ties
only among waiting requests). Backends:

* ``MockBackend`` - in-process, deterministic, no device: scripted or echo replies, simulated DSpark blocks,
  the real ``prefix_cache.Resident`` decisions and the real ``host_sampler`` for sampled requests. Used by the
  offline HTTP tests and for harness integration rehearsals.
* ``pair_transport.PairBackend`` - the two real engine ranks (``serve_worker``) over SSH or local processes.

A backend runs one ``Handle`` at a time and pushes ``Event`` objects (start, prefill, tokens, done, error).
"""
from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from .host_sampler import EOS, HostSampler, SamplingParams
from .images import VISION
from .prefix_cache import REWIND_LIMIT, Resident
from .server_protocol import CONTEXT, VOCAB, APIError
from .worker_proto import IMAGE_STORE_TOKENS


@dataclass
class EngineRequest:
    id: str
    prompt: list
    max_tokens: int
    params: SamplingParams
    cache: bool = True
    priority: int = 0
    timeout: float | None = None
    images: tuple = ()              # image_input.Images of the prompt
    others: tuple = ()              # texts from which the reply may copy, as IDs: worker_proto.py

    @property
    def mode(self):
        return 'greedy' if self.params.device_greedy else 'sample'

    def header(self):
        return {'op': 'generate', 'id': self.id, 'max_tokens': int(self.max_tokens), 'mode': self.mode,
                'sampling': self.params.to_wire(), 'cache': bool(self.cache), **({'others': list(self.others)} if self.others else {})}


class ImageStore:
    """The images that the ranks hold: at most IMAGE_STORE_TOKENS positions, those used longest ago go first. The ranks only do
    what a request says (worker_proto.py), so the requests must reach them in the order in which they were planned here."""

    def __init__(self):
        self.held = {}              # base -> positions, the image used longest ago first

    @staticmethod
    def positions(requests):
        """{base: positions} of the images that these requests need."""
        return {image.base: image.grid.tokens for r in requests for image in r.images}

    def plan(self, req, running):
        """(what req says of its images in its header, the pixels that it brings, what the ranks hold once they have it).
        ``running``: the requests that the ranks have not finished, and req. Their images stay."""
        if not req.images:
            return {}, {}, self.held
        mine, used = {image.base: image for image in req.images}, self.positions(running)
        held = {base: n for base, n in self.held.items() if base not in mine} | self.positions([req])
        excess, drop = sum(held.values())-IMAGE_STORE_TOKENS, []
        for base in [base for base in held if base not in used]:
            if excess <= 0:
                break
            excess -= held.pop(base)
            drop.append(base)
        pixels = {base: image.pixels for base, image in mine.items() if base not in self.held}
        fields = {'images': [[base, image.grid.rows, image.grid.columns, image.pixels.nbytes if base in pixels else 0]
                             for base, image in mine.items()]}
        return fields | ({'drop': drop} if drop else {}), pixels, held


@dataclass
class Event:
    kind: str                     # start | prefill | tokens | done | error
    data: dict = field(default_factory=dict)


class Handle:
    _seq = itertools.count()

    def __init__(self, service, req: EngineRequest):
        self.service, self.req = service, req
        self.queue: asyncio.Queue = asyncio.Queue()
        self.state = 'queued'
        self.cancelled = None          # reason once cancelled
        self.order = next(self._seq)
        self.arrived = time.monotonic()
        self.started = self.first_token = self.finished = None
        self.cached = 0
        self.cache_reason = None
        self.generated = 0
        self.prefill_s = None
        self.finish = None

    def push(self, kind, **data):
        if kind == 'tokens' and self.first_token is None:
            self.first_token = time.monotonic()
        self.queue.put_nowait(Event(kind, data))

    async def events(self):
        while True:
            ev = await self.queue.get()
            yield ev
            if ev.kind in ('done', 'error'):
                return

    def cancel(self, reason='client'):
        self.service.cancel(self, reason)

    @property
    def done(self):
        return self.state == 'done'


class Backend:
    """Interface; see module docstring."""
    ready = False
    healthy = True
    info: dict = {}

    async def start(self):
        self.ready = True

    async def run(self, handle: Handle):
        raise NotImplementedError

    def cancel(self, request_id: str):
        pass

    async def close(self):
        self.ready = False


class EngineService:
    def __init__(self, backend: Backend, metrics, *, max_queue=64, request_timeout=None, log=None,
                 probe_interval=0.0):
        self.backend, self.metrics = backend, metrics
        # Idle probe: after probe_interval seconds without a request, one engine round trip (PairBackend: a digest
        # exchange over TT-Fabric) proves the fabric and lockstep still work and keeps /health truthful.
        self.probe_interval = probe_interval
        self.last_probe = None
        self.last_activity = time.monotonic()
        self.max_queue, self.request_timeout = max_queue, request_timeout
        self.waiting: list[Handle] = []
        self.running: Handle | None = None
        self.wakeup = asyncio.Event()
        self.stopping = False
        self.tasks = []
        self.log = log or (lambda *a: None)
        self.started_at = time.time()
        self.served = 0

    @property
    def ready(self):
        return bool(self.backend.ready and self.backend.healthy and not self.stopping)

    async def start(self):
        self.tasks.append(asyncio.create_task(self._loop(), name='engine-loop'))
        self.tasks.append(asyncio.create_task(self._deadlines(), name='engine-deadlines'))
        await self.backend.start()
        self.metrics.ready.set(1 if self.ready else 0)
        self.metrics.healthy.set(1 if self.backend.healthy else 0)

    def submit(self, req: EngineRequest) -> Handle:
        if self.stopping:
            raise APIError(503, 'server is shutting down', 'server_error', 'shutting_down')
        if not self.backend.healthy:
            raise APIError(503, 'engine is unhealthy; see /health', 'server_error', 'engine_unhealthy')
        if not self.backend.ready:
            raise APIError(503, 'engine is still loading or warming up; retry when /health returns 200',
                           'server_error', 'not_ready', headers={'Retry-After': '10'})
        if len(self.waiting) >= self.max_queue:
            self.metrics.failures.inc(1, 'queue_full')
            raise APIError(429, f'request queue is full ({self.max_queue} waiting)', 'rate_limit_error',
                           'queue_full', headers={'Retry-After': '1'})
        h = Handle(self, req)
        if req.timeout is None and self.request_timeout:
            req.timeout = self.request_timeout
        self.waiting.append(h)
        self.waiting.sort(key=lambda x: (-x.req.priority, x.order))
        self.metrics.waiting.set(len(self.waiting))
        self.wakeup.set()
        return h

    def cancel(self, handle: Handle, reason='client'):
        if handle.done or handle.cancelled:
            return
        handle.cancelled = reason
        if handle.state == 'queued':
            if handle in self.waiting:
                self.waiting.remove(handle)
                self.metrics.waiting.set(len(self.waiting))
                self.wakeup.set()          # the next one may not have to wait for the same thing
            handle.state = 'done'
            handle.finish = 'cancelled'
            handle.push('done', finish='cancelled', n=0, cached=0, reason=reason)
            self.metrics.failures.inc(1, 'cancelled_queued' if reason == 'client' else reason)
        elif handle.state == 'running':
            self.backend.cancel(handle.req.id)

    def _probe_due(self):
        return (self.probe_interval > 0 and callable(getattr(self.backend, 'probe', None)) and self.ready
                and not self.waiting)

    async def _probe(self):
        try:
            seconds = await self.backend.probe()
        except asyncio.CancelledError:
            raise
        except Exception as exc:          # noqa: BLE001 - a failed probe means the engine cannot serve
            self.log(f'engine probe failed: {exc!r}')
            self.backend.healthy = False
            self.last_probe = dict(ok=False, error=str(exc)[:300], at=time.time())
            self.metrics.probes.inc(1, 'error')
            self.metrics.healthy.set(0)
            self.metrics.ready.set(0)
            return
        self.last_probe = dict(ok=True, ms=round(1000 * seconds, 3), at=time.time())
        self.metrics.probes.inc(1, 'ok')
        self.metrics.probe_seconds.set(seconds)

    async def _loop(self):
        while True:
            while not self.waiting:
                self.wakeup.clear()
                timeout = None
                if self.probe_interval > 0 and callable(getattr(self.backend, 'probe', None)):
                    timeout = self.probe_interval        # also re-checks readiness while the engine starts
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
            self.running = h
            self.metrics.running.set(1)
            self.metrics.queue_time.observe(h.started - h.arrived)
            try:
                await self.backend.run(h)
            except asyncio.CancelledError:
                raise
            except Exception as exc:          # noqa: BLE001 - surfaced to the client as a 500
                self.log(f'engine error on {h.req.id}: {exc!r}')
                if not h.done:
                    h.push('error', message=f'engine error: {exc}', fatal=not self.backend.healthy)
            finally:
                h.state, h.finished = 'done', time.monotonic()
                self.last_activity = h.finished
                self.running = None
                self.served += 1
                self.metrics.running.set(0)
                self.metrics.ready.set(1 if self.ready else 0)
                self.metrics.healthy.set(1 if self.backend.healthy else 0)
                if not self.backend.healthy:
                    self._fail_waiting('engine became unhealthy')

    def _fail_waiting(self, why):
        for h in self.waiting:
            h.state = 'done'
            h.push('error', message=why, fatal=True)
        self.waiting.clear()
        self.metrics.waiting.set(0)

    async def _deadlines(self):
        while True:
            await asyncio.sleep(0.25)
            t = time.monotonic()
            for h in list(self.waiting) + ([self.running] if self.running else []):
                if h.req.timeout and t - h.arrived > h.req.timeout and not h.cancelled:
                    self.log(f'request {h.req.id} timed out after {h.req.timeout}s')
                    self.metrics.failures.inc(1, 'timeout')
                    self.cancel(h, 'timeout')

    async def shutdown(self, grace=30.0):
        self.stopping = True
        self.metrics.ready.set(0)
        self._fail_waiting('server is shutting down')
        if self.running is not None:
            self.cancel(self.running, 'shutdown')
            t = time.monotonic()
            while self.running is not None and time.monotonic() - t < grace:
                await asyncio.sleep(0.05)
        for task in self.tasks:
            task.cancel()
        await self.backend.close()

    def record(self, h: Handle):
        """Account a finished request (called by the HTTP layer with its final token count)."""
        m = self.metrics
        m.prompt_tokens.inc(len(h.req.prompt))
        m.generation_tokens.inc(h.generated)
        m.req_prompt.observe(len(h.req.prompt))
        m.req_gen.observe(h.generated)
        end = h.finished or time.monotonic()
        m.e2e.observe(end - h.arrived)
        if h.first_token is not None:
            m.ttft.observe(h.first_token - h.arrived)
            if h.generated > 1:
                m.tpot.observe((end - h.first_token) / (h.generated - 1))


# ---- the offline mock backend --------------------------------------------------------------------------------

class MockBackend(Backend):
    """Deterministic engine stand-in. ``responder(prompt_ids, request) -> list[int]`` gives the reply tokens
    (without EOS; EOS is appended unless the reply already ends with it). Replies are released in DSpark-like
    blocks of ``block_pattern`` tokens every ``block_delay`` seconds. Greedy requests return the reply verbatim;
    sampled requests draw from logits that strongly prefer the reply token (real ``HostSampler`` with exact
    speculative sampling), so logprobs, seeds and penalties are real computations."""

    def __init__(self, responder=None, *, block_delay=0.002, block_pattern=(6, 3, 5, 1, 4, 2), prefill_tps=None,
                 rewind_limit=REWIND_LIMIT, startup_delay=0.0):
        self.responder = responder or (lambda prompt, req: [100 + (prompt[-1] + i) % 1000 for i in range(8)])
        self.block_delay, self.pattern = block_delay, tuple(block_pattern)
        self.prefill_tps = prefill_tps
        self.resident = Resident(rewind_limit)
        self.startup_delay = startup_delay
        self.stops: set[str] = set()
        self.history = []          # (request id, cached, reason, prompt length, finish)
        self.info = {'backend': 'mock', 'context': CONTEXT, 'rewind_limit': rewind_limit,
                     'image_tokens': VISION.tokens if VISION else 0}
        self.fail_next = None
        self.fail_probe = None
        self.probes = 0
        self._rng = np.random.default_rng(1214)
        self._base = (self._rng.standard_normal(VOCAB).astype(np.float32) * 0.5)

    async def start(self):
        if self.startup_delay:
            await asyncio.sleep(self.startup_delay)
        self.ready = True

    def cancel(self, request_id):
        self.stops.add(request_id)

    def _logits(self, target, n):
        rows = np.repeat(self._base[None, :], n, axis=0)
        for i, t in enumerate(target[:n]):
            rows[i, t] += 40            # at temperature 1, any other token is less likely than 1e-11
        return rows

    async def probe(self):
        if self.fail_probe:
            raise RuntimeError(self.fail_probe)
        await asyncio.sleep(0.001)
        self.probes += 1
        return 0.001

    async def run(self, h: Handle):
        req = h.req
        if self.fail_next:
            msg, self.fail_next = self.fail_next, None
            h.push('error', message=msg, fatal=False)
            return
        cached, reason = self.resident.plan(req.prompt, enabled=req.cache)
        if not cached:
            self.resident.reset()
        h.cached, h.cache_reason = cached, reason
        h.push('start', cached=cached, reason=reason, prompt=len(req.prompt))
        todo = len(req.prompt) - 1 - cached
        tokens = list(req.prompt[:cached])
        if todo > 0 and self.prefill_tps:
            await asyncio.sleep(todo / self.prefill_tps)
        tokens.extend(req.prompt[cached:-1])
        self.resident.wrote(cached, todo)
        h.prefill_s = 0.0 if not self.prefill_tps else todo / self.prefill_tps
        reply = list(self.responder(req.prompt, req))
        if not reply or reply[-1] != EOS:
            reply.append(EOS)
        sampler = None if req.mode == 'greedy' else HostSampler(req.params, req.prompt)
        produced, finish, blocks = 0, 'length', itertools.cycle(self.pattern)
        last = req.prompt[-1]
        proposed = accepted = nblocks = 0
        while produced < req.max_tokens:
            await asyncio.sleep(self.block_delay)
            if req.id in self.stops:
                finish = 'cancelled'
                break
            size = min(next(blocks), req.max_tokens - produced)
            if sampler is None:
                out = reply[produced:produced + size] if produced < len(reply) else [EOS]
                if EOS in out and not req.params.ignore_eos:
                    out = out[:out.index(EOS) + 1]
                lps = None
            else:
                target = [reply[min(produced + i, len(reply) - 1)] for i in range(size)]
                drafts = target[:size - 1]
                out, lps = sampler.speculate(self._logits(target, size), drafts)
            # The engine writes the whole block, then keeps the committed rows.
            start = len(tokens)
            tokens.append(last)
            tokens.extend(out[:-1])
            self.resident.wrote(start, size)
            last = out[-1]
            produced += len(out)
            nblocks += 1
            proposed += size - 1
            accepted += len(out) - 1
            stop_hit = next((i for i, t in enumerate(out) if t in req.params.stop_token_ids), None)
            if stop_hit is not None:
                out = out[:stop_hit + 1]
            data = {'ids': out, 't': self.block_delay, 'p': size - 1}
            if lps is not None:
                data['lp'] = [[t, lp, [[i, v] for i, v in top]] for t, lp, top in lps[:len(out)]]
            h.push('tokens', **data)
            if stop_hit is not None:
                finish = 'stop'
                break
            if out[-1] == EOS and not req.params.ignore_eos:
                finish = 'eos'
                break
        self.stops.discard(req.id)
        self.resident.commit(tokens)
        self.history.append((req.id, cached, reason, len(req.prompt), finish))
        h.finish = finish
        h.push('done', finish=finish, n=produced, cached=cached, reason=reason, prompt=len(req.prompt),
               proposed=proposed, accepted=accepted, blocks=nblocks, resident=len(tokens), hw=self.resident.hw,
               prefill_s=h.prefill_s)
