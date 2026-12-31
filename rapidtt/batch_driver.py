"""Continuous-batching request loop of one engine rank (both ranks run it in lockstep) for a multi-slot graph.

The single-request ``serve_engine.Driver`` serves one request at a time on the 1M single-slot graph. With
``kv_slots > 1`` (the multi-slot graph) ``BatchDriver`` admits up to ``max_batch`` requests into separate KV slots
and advances all of them together. A long prompt is read in chunks, one request at a time. While others
want steps, a tick runs a piece of the chunk, a few layers, and then a step of the others (``_read_prompts``).
The composer handles shorter tails, final prompt logits and ordinary decode steps.

Channels (see ``batch_backend`` for the frontend side):

* Idle: both ranks print ``RAPIDTT_READY`` and read stdin, exactly like ``Driver`` (the frontend writes only at that
  barrier). ``generate`` there admits that request and starts the batch loop; ``batch`` starts it empty (requests
  are waiting in the control FIFO); ``ping`` / ``reset`` / ``shutdown`` keep their ``Driver`` meaning.
* Busy: new requests (``req <n>\\n`` + an ``encode_request`` record) and ``stop <id>`` lines arrive in rank 1's control
  FIFO only; rank 1 polls it without blocking once per tick.
* Every tick rank 1 sends one decision over the engine link (16-word IDS frame on layer ``BATCH_DECISION`` and, when
  needed, one payload frame): the requests to admit (headers + prompts), the requests to stop, the sampled tokens
  of the previous tick, and whether to go idle. The pixels of new images follow in frames of their own. Rank 0 applies
  exactly the same decision, so both ranks keep the same slots, rows and token histories; the engine's own HELLO-42
  staging signatures cross-check every step.

Greedy requests (``device_greedy``) commit the device argmax on both ranks. Sampled requests are read back as full
logits on rank 1 and drawn by that request's ``HostSampler``. Ordinary sampled rows are committed with the next
decision. A sampled speculative block exchanges one acceptance frame before either side trims its sequences.
Idle slots can retain prefixes. Paged graphs reclaim them before suspending a live request.

Only the chunked prefill feeds the rows of images (images.py), so an engine without it refuses them. The images of a
prompt are computed before its first chunk, in pieces like the chunk.
"""
from __future__ import annotations

import json
import os
import select
import struct
import sys
import time
from collections import deque
from functools import partial

import numpy as np

from . import batch_sched
from .batch_sched import PANEL, start_of
from .engine import Sequence
from .host_pool import HostKVPool
from .host_sampler import EOS, HostSampler, VOCAB
from .images import FIRST, Grid, pixels as pixels_of
from .link import Alone, IDS
from .lookup import Copies
from .pace import Pace
from .paged_kv import PAGE_TOKENS
from .radix_kv import BLOCK_TOKENS, ROOT_HASH, RadixKVTree, hash_block
from .serve_engine import HEAD, HISTORY, Driver
from .spec import LAYOUT, MODEL
from .worker_proto import READY, ControlSource, ProtocolError

BATCH_DECISION = 55        # IDS layer: per-tick decision header (16 words)
BATCH_PAYLOAD = 56         # IDS layer: per-tick decision payload (admits / stops / outs)
BATCH_PIXELS = 57          # IDS layer: the images of the admitted requests
MULTI_ACCEPT = 59
_ACCEPT_WORDS = 64         # k, group width, cancellation mask, k x (keep, padded tokens)
MAGIC = 0x44425452         # 'RTBD'
FLAG_IDLE = 1
FLAG_BACKLOG = 2  # only rank 1 has the FIFO, but mode selection must agree
REQ = b'req '
BLOCK = getattr(MODEL.draft, 'block', 0)            # proposals of a drafted block
COPIED = 7                                          # those that come from the text itself: with the last token as many rows as a step of eight people
INDEXED = 8192                                      # tokens of a long text that come into the index of these between two steps: 3 ms
DRAFTED = 1+BLOCK                                   # its rows: the last token and the proposals
# While a prompt is read, the others get a step before the next layer would make them wait longer than this, in ms by the tables of
# the engine, and two steps after a single layer that takes longer. One person alone takes 26 ms for a drafted block, and a change
# costs 5. So he keeps more than a third of his speed, and nobody waits longer than for the longest layer, 65 ms, and a step.
PIECE_MS = 44
STEP_MS = 24                                        # a step of a prompt that starts between two multiples of 32


def pack_multi_accept(k, gsize, outs, cancelled=0):
    """One fixed little-endian IDS frame, in verifier order."""
    if not (2 <= k <= 7 and 2 <= gsize <= DRAFTED and len(outs) == k and 0 <= cancelled < 1 << k):
        raise ProtocolError('invalid multi-accept geometry')
    words = np.zeros(_ACCEPT_WORDS, dtype='<i4')
    words[:3] = k, gsize, cancelled
    for i, row in enumerate(outs):
        if not 1 <= len(row) <= gsize or any(not 0 <= t < VOCAB for t in row):
            raise ProtocolError('invalid multi-accept tokens')
        at = 3 + i * (gsize + 1)
        words[at] = len(row)
        words[at+1:at+1+len(row)] = row
    return words.tobytes()


def unpack_multi_accept(data, k, gsize):
    if len(data) != 4 * _ACCEPT_WORDS or not (2 <= k <= 7 and 2 <= gsize <= DRAFTED):
        raise ProtocolError('invalid multi-accept size')
    words = np.frombuffer(data, dtype='<i4')
    if tuple(words[:2]) != (k, gsize):
        raise ProtocolError('unexpected multi-accept geometry')
    cancelled = int(words[2])
    outs = []
    for i in range(k):
        at = 3 + i * (gsize + 1)
        keep = int(words[at])
        if not 1 <= keep <= gsize:
            raise ProtocolError('invalid multi-accept count')
        outs.append(words[at+1:at+1+keep].tolist())
    if pack_multi_accept(k, gsize, outs, cancelled) != bytes(data):
        raise ProtocolError('invalid multi-accept padding')
    return outs, cancelled


def _prefill_width(lives, limit, short):
    """Use existing B8 status, ordinary B5-8, or solo B6/B1 plans.

    `short` is Engine.short_limit.
    A status-only run must leave at least one input pending per sequence.
    Long single-slot alignment uses B6 or B1 predictions whose unused
    logits are discarded. These shapes also serve full-index decoding.
    """
    if len(lives) == 1:
        live = lives[0]
        # As the chunks and run.generate do. Leave the final prompt token to
        # DSpark, so that the first verified block can commit multiple IDs.
        limit = min(limit, live.pending - 1)
        if live.fed + limit > short:
            return (DRAFTED if limit >= DRAFTED else 1), False
        if limit < DRAFTED:
            return 1, False
        if (rows := batch_sched.rows_now(limit)) < 8:
            return rows, False
    if limit >= 8 and sum(l.pending - 1 for l in lives) >= 8:
        return 8, True
    return min(8, limit), False


def _warm_prefill_runs(runs, tail, short):
    """Admit only the startup plan shapes for short and long alignment.

    Keep each sequence in at most one run per tick. Never pad into an
    unowned slot. Unscheduled prompt rows stay pending on that sequence.
    """
    if any(live.fed + n > short for run in runs for live,n in run):
        return [[(live, DRAFTED if n >= DRAFTED else 1)] for run in runs for live,n in run], False
    if tail:
        return runs, True
    result = []
    for run in runs:
        width = sum(n for _,n in run)
        if 1 < width < 5 or (len(run) == 1 and width == 5):
            result.extend([(live, 1)] for live,_ in run)
        else:
            result.append(run)
    return result, False


class BatchControl(ControlSource):
    """Rank 1's FIFO: ``stop <id>`` lines and ``req <n>`` records (``n`` bytes of ``encode_request``)."""

    def __init__(self, path=None):
        super().__init__(path)
        if path and self.keep is None:
            # A writer of our own: the FIFO never reads EOF between frontend writers, so select() blocks.
            self.keep = os.open(path, os.O_WRONLY | os.O_NONBLOCK)

    def wait(self, timeout):
        """Block up to ``timeout`` seconds for FIFO bytes (no busy loop)."""
        if self.fd is None or self.requests:
            return
        select.select([self.fd], [], [], timeout)

    def asked(self):
        """Whether the next request that was taken out of the FIFO is one for decide(). Other ops (ping, shutdown) stay queued for the READY barrier."""
        return bool(self.requests) and self.requests[0][0].get('op', 'generate') == 'generate'

    def news(self):
        """Whether something has come that nobody has read yet."""
        return self.fd is not None and bool(select.select([self.fd], [], [], 0)[0])


def pack_decision(counter, flags, admits, stops, outs):
    """(16-word header, payload bytes). admits: [(header, prompt, pixels)], stops: [id], outs: [(id, token)]."""
    heads, texts = [], []               # behind every prompt the other texts from which its reply may copy: worker_proto.py
    for h, p, _ in admits:
        others = h.get('others', ())
        heads.append([dict(h, others=[len(t) for t in others]) if others else h, len(p)])
        texts += [np.asarray(t, '<i4') for t in (p, *others)]
    meta = json.dumps({'a': heads, 's': list(stops), 'o': [[i, int(t)] for i, t in outs]}, separators=(',', ':'), sort_keys=True).encode()
    meta += b' ' * (-len(meta) % 4)
    prompts = np.concatenate(texts) if texts else np.zeros(0, '<i4')
    payload = struct.pack('<I', len(meta)) + meta + prompts.tobytes() if (admits or stops or outs) else b''
    w = np.zeros(16, '<u4')
    w[0], w[1], w[2], w[3], w[4], w[5], w[6] = (MAGIC, counter & 0xffffffff, flags, len(admits), len(stops),
                                                len(outs), len(payload) // 4)
    return w.tobytes(), payload


def unpack_header(data, counter):
    w = np.frombuffer(bytes(data), '<u4')
    if len(w) != 16 or int(w[0]) != MAGIC or int(w[1]) != counter & 0xffffffff:
        raise ProtocolError('out-of-sequence batch decision')
    return int(w[2]), int(w[3]), int(w[4]), int(w[5]), int(w[6])


def unpack_payload(payload, n_admit, n_stop, n_out):
    if not payload:
        if n_admit or n_stop or n_out:
            raise ProtocolError('missing batch decision payload')
        return [], [], []
    (size,) = struct.unpack_from('<I', payload)
    meta = json.loads(bytes(payload[4:4+size]))
    ids = np.frombuffer(bytes(payload[4+size:]), '<i4')
    admits, off = [], 0
    for header, n in meta['a']:
        prompt, others = ids[off:off+n].tolist(), []
        off += n
        for k in header.get('others', ()):
            others.append(ids[off:off+k].tolist())
            off += k
        admits.append((dict(header, others=others) if others else header, prompt))
    if off != len(ids) or (len(admits), len(meta['s']), len(meta['o'])) != (n_admit, n_stop, n_out):
        raise ProtocolError('inconsistent batch decision payload')
    return admits, list(meta['s']), [(i, int(t)) for i, t in meta['o']]


def send_pixels(link, header, pixels):
    """Hand the images of a request on: those that came with it, one behind the other."""
    data, words = b''.join(pixels[base].tobytes() for base, _, _, size in header.get('images', ()) if size), link.words
    for at in range(0, len(data), 4*words):
        link.send(IDS, BATCH_PIXELS, words, data[at:at+4*words].ljust(4*words, b'\0'))


def recv_pixels(link, header):
    """{base: pixels [height, width, 3]} from send_pixels()."""
    images = [(base, Grid(rows, columns), size) for base, rows, columns, size in header.get('images', ()) if size]
    frames = -(-sum(size for *_, size in images)//(4*link.words))
    data = b''.join(link.recv(IDS, BATCH_PIXELS, link.words, 4*link.words) for _ in range(frames))
    pixels, at = {}, 0
    for base, grid, size in images:
        pixels[base] = pixels_of(data, grid, at)
        at += size
    return pixels


class Request:
    """Where the time until its first token goes, in seconds: waited, until the first chunk began. chunks_s, what the chunks take by the tables of
    their times: `chunks` has the rows of each. The cards work ahead of the host, so its own clock does not say that. others_s, the steps of
    others between the pieces of the chunks. copies_s, copies of the slot. cooled_s, rests of the cards (pace.py). prefill_s is what the host was busy
    with the chunks.
    sent: when each chunk was on its way. Who reads alone sends one when the cards are nearly through with the one before it, so from one to the next it takes as
    long as a chunk does, and the rest behind it."""
    __slots__ = ('rid', 'prompt', 'count', 'mode', 'params', 'stop_ids', 'live', 'sampler', 'started', 'ttft',
                 'blocks', 'last_t', 'pending', 'prefill_s', 'next_draft', 'admit_seq', 'cache_ok', 'radix_wait', 'copies', 'others',
                 'images', 'images_end', 'waited', 'chunks', 'chunks_s', 'copies_s', 'others_s', 'cooled_s', 'sent')

    def __init__(self, rid, prompt, count, mode, params, stop_ids, seq, rank, images=()):
        self.rid, self.prompt, self.count, self.mode, self.params = rid, prompt, count, mode, params
        self.stop_ids = stop_ids
        self.images = images                                    # [(first position, the one behind the last)]
        self.images_end = images[-1][1] if images else 0        # from here on the prompt is text
        self.live = batch_sched.Live(self, prompt, count, seq, eos=not params.ignore_eos)
        self.sampler = HostSampler(params, prompt) if (mode == 'sample' and rank == HEAD) else None
        self.admit_seq = 0
        self.cache_ok = True
        self.radix_wait = None
        self.started = time.monotonic()
        self.ttft = None
        self.blocks = 0
        self.last_t = 0.0
        self.pending = None           # rank 1: a sampled token awaiting the next decision
        self.prefill_s = 0.0
        self.waited, self.chunks, self.chunks_s, self.copies_s, self.others_s, self.cooled_s, self.sent = 0.0, [], 0.0, 0.0, 0.0, 0.0, []
        self.next_draft = 1
        self.copies = None            # lookup.Copies of its text, once it decodes alone,
        self.others = []              # and the tokens of other texts that come before it there

    def send(self, rows):
        """A chunk with so many rows is on its way."""
        self.chunks.append(rows)
        self.sent.append(time.monotonic())

    @property
    def sampled(self):
        return self.mode == 'sample'


class Reading:
    """The prompt that is being read: its request, BatchDriver._read() for it, how long the next piece takes (None: that is not
    known before it starts), and whether the others have a second step before it."""
    __slots__ = 'req', 'work', 'ms', 'again'

    def __init__(self, req, work):
        self.req, self.work, self.ms, self.again = req, work, None, False


class BatchDriver(Driver):
    cached_from = BLOCK_TOKENS      # tokens of a prompt that can have something in the radix tree: more than these
    offload_early = True            # to host memory when a request ends, not only when its slot is wanted

    def __init__(self, model, link, *, max_batch=8, control=None, dspark_multi=False,
                 kv_offload_gb=0.0, kv_offload_min_tokens=512, kv_offload=None,
                 radix_cache=True, radix_snapshot_gb: float = 4.0, chunked_prefill=None, **kw):
        self.micro, self.max_rows = model.micro, model.max_rows
        super().__init__(model, link, control=control if control is not None else BatchControl(None), **kw)
        self.paged_kv = pool = model.paged_kv
        self._slots = slots = model.slot_count
        # Positions of one request, whoever holds the pages now.
        self._limit = model.slot_positions if pool is None else min(
            model.slot_positions, pool.total_pages * PAGE_TOKENS)
        self.swapped: deque[dict] = deque()
        self.preemptions = self.resumes = self.recomputes = self._admit_seq = 0
        self._backlog_pending = False
        self._agreed = False            # the last IDs came with the next decision: nobody comes or goes
        if chunked_prefill is not None and self.paged_kv is None:
            raise ValueError('the chunked prefill writes into the pages of a request: it needs a paged KV pool')
        self.chunked_prefill = chunked_prefill
        if chunked_prefill is not None:
            self.image_tokens = model.image_tokens
        self.images = set()        # bases of those that the engine keeps
        if not 1 <= max_batch <= min(32, slots):
            raise ValueError(f'max_batch must be within the {slots} KV slots of this graph')
        self.max_batch = max_batch
        self.dspark_multi = bool(dspark_multi)
        # An idle slot keeps its prefix for a later request.
        self.prefix_pool = batch_sched.SlotPrefixPool(
            self.resident.limit, release=self.paged_kv.free_slot if self.paged_kv is not None else None)
        self.radix_cache = self.paged_kv is not None and bool(radix_cache)
        if not np.isfinite(radix_snapshot_gb) or radix_snapshot_gb < 0:
            raise ValueError('radix_snapshot_gb must be finite and nonnegative')
        self.radix_tree = None
        if self.radix_cache:
            # Both ranks use the same allowance per node, independent of local plane sizes.
            self.radix_tree = RadixKVTree(max_snapshots=int(radix_snapshot_gb * (1 << 30) // self._snapshot_bytes()))
        self.radix_stager = None
        self.radix_hits = self.radix_dedups = self.radix_evictions = 0
        if kv_offload is not None:
            self.kv_offload = kv_offload
        elif float(kv_offload_gb) > 0.0:
            self.kv_offload = HostKVPool(
                max_bytes=int(float(kv_offload_gb) * (1 << 30)),
                min_tokens=int(kv_offload_min_tokens),
                rewind_limit=self.prefix_pool.limit,
                storage=model.storage,
                backend=self._transfer(),
            )
        else:
            self.kv_offload = None
        if self.paged_kv is not None and hasattr(self.kv_offload, 'bind_paged'):
            self.kv_offload.bind_paged(link, model.draft)
        self.reqs: dict[str, Request] = {}
        self._told = []                 # tokens that decide() has to write down
        self.backlog = deque()
        self.decisions = 0
        self.ticks = 0
        self.steps = 0
        self.solo_blocks = 0
        self.multi_blocks = 0
        self.chunks_read = 0
        self._reading = None
        self.pace = Pace(model.gauges() if LAYOUT.ranks == 1 else [], model.drain)          # two hosts would have to rest together: pace.py
        self._solo = None          # who decodes alone: {'rid', 'next_draft': the position from which a draft is allowed again}
        # What BatchPlanCache.warm_multi_dspark has recorded for prompts.
        self._reuse_prefill_plans = chunked_prefill is not None and self.dspark_multi and self.micro == 8
        self._dspark = 1 <= int(self.lookahead or 0) <= model.draft_block and self.micro >= 2
        self._profile = os.environ.get('RAPIDTT_STEP_TIMES') == '1'
        self._mode = None
        self._slot_hw: dict[int, int] = {}
        self._req_meta: dict[str, tuple[int, str, int, int]] = {}  # rid -> (cached, reason, proposed, accepted)

    # ---- copies of what the cards keep for a slot. nn/driver.py makes them in another way ----------------------
    @staticmethod
    def _snapshot_bytes():
        """Of host memory for the copy of a slot at a page boundary."""
        from .v41.kv_slot import snapshot_bytes
        return snapshot_bytes()

    def _stager(self):
        """Makes such copies and puts them back."""
        from .v41.kv_copies import BoundaryStager
        return None if self.model.storage is None else BoundaryStager(self.model.storage, self.model.draft)

    def _transfer(self):
        """The same with the pages of the slot, for the pool in host memory."""
        from .v41.kv_copies import DeviceKVTransfer
        return None if self.model.storage is None else DeviceKVTransfer(self.model.storage)

    def _fork(self, source, target, n):
        """Copy a slot at a page boundary to another one. The pages are shared."""
        from .v41.kv_copies import copy_boundary_on_device
        copy_boundary_on_device(self.model, source, target, n)

    def _solo_state(self, req):
        if self._solo is None or self._solo['rid'] != req.rid:
            self._flush_solo()
            self._solo = dict(rid=req.rid, next_draft=1)
        return self._solo

    def _flush_solo(self):
        """Forget what was drafted ahead before switching modes or retiring."""
        self._solo = None
        self.model.discard_drafts()

    def info(self):
        info = super().info()
        info.update(context=self._limit, batch=self.max_batch, kv_slots=self._slots,
                    dspark_solo=self._dspark, dspark_multi=self.dspark_multi,
                    chunked_prefill=self.chunked_prefill is not None, chunks_read=self.chunks_read)
        if self.kv_offload is not None:
            info['kv_offload'] = self.kv_offload.stats()
        info.update(self._page_stats())
        return info

    def _page_stats(self):
        pool = self.paged_kv
        radix = self.radix_tree.stats(pool) if self.radix_tree is not None else {}
        stats = dict(paged_kv=pool is not None, kv_pool_tokens=0, pages_total=0, pages_used=0, pages_free=0,
                     radix_cache=self.radix_cache, radix_nodes=radix.get('nodes', 0),
                     radix_snapshots=radix.get('snapshots', 0), radix_hits=self.radix_hits,
                     radix_dedups=self.radix_dedups, radix_evictions=self.radix_evictions,
                     radix_shared_pages=radix.get('shared_pages', 0),
                     swapped_active=len(self.swapped), preemptions=self.preemptions,
                     resumes=self.resumes, recomputes=self.recomputes, steps=self.steps, chunks=self.chunks_read)
        if pool is not None:
            stats.update(kv_slots=self._slots, kv_pool_tokens=pool.total_pages * PAGE_TOKENS,
                         pages_total=pool.total_pages, pages_used=pool.used_count, pages_free=pool.free_count)
        return stats

    def _reset_caches(self):
        self._stop_reading()
        self._flush_before_prefill()
        self.prefix_pool.clear()
        if self.radix_tree is not None:
            self.radix_tree.clear(self.paged_kv)
        if self.kv_offload is not None and hasattr(self.kv_offload, 'clear'):
            self.kv_offload.clear()
        self._slot_hw.clear()
        self.resident.reset()
        if self.paged_kv is not None:
            for slot in range(self._slots):
                self.paged_kv.free_slot(slot)
            self.model.sync_page_table()
        if getattr(self.model, 'drop_image', None) is not None:
            for base in list(self.images):
                self.model.drop_image(base)
        self.images.clear()

    def resident_digest(self):
        """What the ranks compare at shutdown: how far they came. Every step has compared its rows already."""
        return f'{self.decisions}:{self.ticks}:{self.steps}:{self.model.input_rows}'

    def shutdown(self, how):
        self._stop_reading()
        self._flush_before_prefill()
        if self.chunked_prefill is not None:
            self.chunked_prefill.close()
        self.prefix_pool.clear()
        if self.radix_tree is not None:
            self.radix_tree.clear(self.paged_kv)
        if self.kv_offload is not None:
            self.kv_offload.close()
        if self.radix_stager is not None:
            self.radix_stager.close()
        super().shutdown(how)

    # ---- loop ----------------------------------------------------------------------------------------------
    def serve_forever(self):
        td = self.teardown
        self.emit('ready', info=self.info())
        while True:
            td.check_stop()
            if self._emit is None:
                print(READY, file=self.out or __import__('sys').stderr, flush=True)
            with td.waiting():
                req = self.next_request()
            if req is None:
                self.shutdown('line')
                return
            header = req[0]
            op = header.get('op')
            if op == 'shutdown':
                self.shutdown('op')
                return
            if op == 'ping':
                self.ping(header)
                continue
            if op == 'reset':
                self._reset_caches()
                self.emit1('reset', id=header.get('id'))
                continue
            if op == 'generate':
                # Both ranks read these bytes at the barrier: admit without a decision frame.
                self.admit([req])
                self.batch_loop()
                continue
            if op == 'batch':
                self.batch_loop()
                continue
            self.emit1('error', id=header.get('id'), fatal=False, message=f'unknown op {op!r}')

    def batch_loop(self):
        td = self.teardown
        while True:
            if not self._agreed:        # the peer may already have launched this tick's vocabulary exchange
                td.check_stop()
            if self._profile:
                tick = time.monotonic()
            flags, admits, stops, outs = self.decide()
            if self._profile:
                self._decision_ms = (time.monotonic() - tick) * 1000
            self.apply_outs(outs)
            self.admit(admits)
            self.apply_stops(stops)      # also requests stopped before their first step (admitted, then stopped)
            if flags & FLAG_IDLE:
                if self.reqs or self.swapped:
                    raise RuntimeError('batch went idle with live requests')
                if self._solo is not None:
                    self._flush_solo()
                return
            if self.reqs or self.swapped:
                if self._profile and self.rank == HEAD:
                    active = [r for r in self.reqs.values() if r.live.pending == 1]
                    starts = sum(len(r.live.generated) for r in active)
                    builds = self.model.recorded
                self.tick()
                if self._profile and self.rank == HEAD and (active or self.model.recorded != builds):
                    print('BATCH_TICK ' + json.dumps(dict(t=tick, k=len(active),
                          ms=1000*(time.monotonic()-tick), mode=self._mode,
                          emitted=sum(len(r.live.generated) + int(r.pending is not None) for r in active)-starts,
                          built=self.model.recorded-builds, plan=self.model.last_step())),
                          file=sys.stderr, flush=True)

    # ---- decisions -------------------------------------------------------------------------------------------
    def decide(self):
        """Rank 1 builds the tick decision; both ranks return the same one."""
        counter = self.decisions
        self.decisions += 1
        if self._agreed:                # and the cards compute the next step already
            self._agreed = False
            self._tell()
            return 0, [], [], []
        if self.rank == HEAD:
            ctl = self.control
            single = isinstance(self.link, Alone)
            if not self.reqs and not self.swapped and not self.backlog:
                if isinstance(ctl, BatchControl) and not getattr(ctl, 'direct', False):
                    ctl.wait(0.05)
            if isinstance(ctl, BatchControl) or getattr(ctl, 'direct', False):
                ctl._drain()
                while ctl.requests and ctl.requests[0][0].get('op', 'generate') == 'generate':
                    self.backlog.append(ctl.requests.popleft())
            else:
                ctl._drain()
            stops = [rid for rid in self.reqs if ctl.should_stop(rid) or self.teardown.stop_requested]
            free = self.max_batch - (len(self.reqs) - len(stops))
            if self.paged_kv is not None and self.reqs and self.backlog:
                free = min(free, self._available_pages())
            stops.extend(s['rid'] for s in self.swapped
                         if ctl.should_stop(s['rid']) or self.teardown.stop_requested)
            admits = []
            while self.backlog and not self.swapped and len(admits) < max(0, free):
                admits.append(self.backlog.popleft())
            for header, *_ in admits:
                rid = header.get('id')
                if isinstance(rid, str) and (ctl.should_stop(rid) or self.teardown.stop_requested):
                    stops.append(rid)
            outs = [(r.rid, r.pending) for r in self.reqs.values() if r.pending is not None]
            for r in self.reqs.values():
                r.pending = None
            idle = not self.reqs and not self.swapped and not admits and not self.backlog
            flags = FLAG_IDLE if idle else 0
            self._backlog_pending = bool(self.backlog)
            if self._backlog_pending:
                flags |= FLAG_BACKLOG
            if single:
                return flags, admits, stops, outs
            head, payload = pack_decision(counter, flags, admits, stops, outs)
            self.link.send(IDS, BATCH_DECISION, 16, head)
            if payload:
                self.link.send(IDS, BATCH_PAYLOAD, len(payload)//4, payload)
            for header, _, pixels in admits:
                send_pixels(self.link, header, pixels)
            self._tell()
            return flags, admits, stops, outs
        head = self.link.recv(IDS, BATCH_DECISION, 16, 64)
        flags, n_admit, n_stop, n_out, words = unpack_header(head, counter)
        self._backlog_pending = bool(flags & FLAG_BACKLOG)
        payload = self.link.recv(IDS, BATCH_PAYLOAD, words, 4*words) if words else b''
        admits, stops, outs = unpack_payload(payload, n_admit, n_stop, n_out)
        return flags, [(header, prompt, recv_pixels(self.link, header)) for header, prompt in admits], stops, outs

    def _inflight_radix_leader(self, req, cached):
        """Choose the oldest producer that can improve on every restorable hit."""
        for r in sorted(self.reqs.values(), key=lambda x: x.admit_seq):
            if r is req or r.live.done or not r.cache_ok or len(r.prompt) <= self.cached_from:
                continue
            if r.live.pending <= self.cached_from and not (self._reading is not None and self._reading.req is r):
                continue
            common = min(len(r.prompt) - 1, len(req.prompt) - 1, batch_sched.common_prefix(r.prompt, req.prompt))
            target = self._shared(r, common)
            if target > max(cached, r.live.fed):
                return r, target
        return None

    def _shared(self, leader, common):
        """The last position up to `common` where others can go on with what a prompt that is still read leaves."""
        return common - common % BLOCK_TOKENS

    def _keep_images(self, header, pixels):
        """Drop and take the images that the frontend says. It alone counts them, so this must also happen for a request that
        is refused (worker_proto.py)."""
        for base in header.get('drop', ()):
            if base in self.images:
                self.images.remove(base)
                self.model.drop_image(base)
        for base, rows, columns, _ in header.get('images', ()):
            if base in pixels and base not in self.images:
                self.images.add(base)
                self.model.add_image(base, Grid(rows, columns), pixels[base])

    def _find_images(self, header, prompt):
        """[(first position, the one behind the last)] of the images in a prompt."""
        tokens = {base: Grid(rows, columns).tokens for base, rows, columns, _ in header.get('images', ())}
        if not tokens:
            return ()
        if missing := tokens.keys() - self.images:
            raise ProtocolError(f'the pixels of image {min(missing)} did not come')
        ids, found = np.asarray(prompt), []
        at = np.flatnonzero(ids >= FIRST)
        while len(at):
            first = int(at[0])
            base, n = prompt[first], tokens.get(prompt[first], 0)
            if not n or not np.array_equal(ids[at[:n]], np.arange(base, base+n)):       # text can stand between the rows of an image
                raise ProtocolError(f'only a part of an image is at position {first} of the prompt')
            found.append((first, int(at[n-1])+1))
            at = at[n:]
        if found and found[-1][1] == len(prompt):
            raise ProtocolError('a prompt must end with text: the last position is fed by a step, which has no rows of images')
        return found

    def admit(self, admits):
        max_slots = self._slots
        for header, prompt, pixels in admits:
            if self.image_tokens:
                self._keep_images(header, pixels)
            try:
                rid, count, mode, params, cache_ok, stop_ids = self._validate(header, prompt)
                images = self._find_images(header, prompt)
                if rid in self.reqs or any(s['rid'] == rid for s in self.swapped):
                    raise ProtocolError(f'request {rid} is already running')
            except (ProtocolError, ValueError) as exc:
                self.emit1('error', id=header.get('id'), fatal=False, message=str(exc))
                continue
            if self.paged_kv is not None:
                self._flush_before_prefill()
            seq = Sequence()
            req = self._request(rid, list(prompt), count, mode, params, stop_ids, seq, images)
            req.cache_ok = cache_ok
            req.others = [t for text in header.get('others', ()) for t in (*text, Copies.BETWEEN)]
            cached, reason = 0, 'batch'
            if cache_ok:
                used = set(self.model.slots.values())
                free = [s for s in range(max_slots) if s not in used]
                start = partial(start_of, images=images) if images else None
                v_slot, v_cached, v_reason = self._match_idle(prompt, free, start)
                if self.kv_offload is not None:
                    kv_mode, slot, cached, reason, entry_id = self.kv_offload.sync_admit(
                        self.link, prompt, free,
                        vram_slot=v_slot, vram_cached=v_cached, vram_reason=v_reason,
                        vram_cached_slots=set(self.prefix_pool.entries.keys()),
                        min_reuse=self.prefix_pool.min_reuse, start=start,
                    )
                else:
                    kv_mode, slot, cached, reason = 'vram', v_slot, v_cached, v_reason
                # IDS:61 has already agreed on the idle/host winner. Radix is entirely rank-local.
                attached = None
                if self.radix_tree is not None and len(prompt) > self.cached_from:
                    match = self.radix_tree.match(prompt, live_match_fn=self._radix_live_src, tick=self.ticks)
                    req.radix_wait = self._inflight_radix_leader(req, max(cached, match[2]))
                    if req.radix_wait is None and free and (match[2] > cached or
                            (match[2] == cached and kv_mode == 'offload' and cached)):
                        attached = self._attach_radix(seq, prompt, *match)
                if req.radix_wait is not None:
                    # Counts against max_batch immediately, without consuming a slot or a page.
                    cached, reason = 0, 'radix_dedup'
                elif attached is not None:
                    cached, reason = attached
                elif kv_mode == 'offload' and slot is not None and cached > 0:
                    if self._restore_prefix(seq, slot, entry_id, cached):
                        seq.tokens = list(prompt[:cached])
                    else:
                        cached, reason = 0, 'batch'
                elif kv_mode == 'vram' and slot is not None and cached > 0 and slot in self.prefix_pool.entries:
                    entry = self.prefix_pool.take(slot)  # transfer page ownership intact
                    if self.paged_kv is not None:
                        self._slot_hw[slot] = entry[1]
                    self.model.reserve([seq], preferred={seq: slot})
                    seq.tokens = list(prompt[:cached])
                    self.model.kv_changed()
                else:
                    cached, reason = 0, 'batch'
            self._admit_seq += 1
            req.admit_seq = self._admit_seq
            self.reqs[rid] = req
            self._req_meta[rid] = (cached, reason, 0, 0)
            self.emit1('start', id=rid, cached=cached, prompt=len(prompt), reason=reason)

    def _request(self, rid, prompt, count, mode, params, stop_ids, seq, images):
        return Request(rid, prompt, count, mode, params, stop_ids, seq, self.rank, images)

    def apply_outs(self, outs):
        finished = []
        for rid, token in outs:
            req = self.reqs.get(rid)
            if req is None or req.live.done:
                raise ProtocolError(f'sampled output for an unknown request {rid}')
            req.pending = None
            if self._commit(req, token):
                finished.append(req)
        self._retire(finished)

    def apply_stops(self, stops):
        if not stops:
            return
        finished = []
        stop_set = set(stops)
        if self._reading is not None and self._reading.req.rid in stop_set:
            self._stop_reading()
        for item in list(self.swapped):
            if item['rid'] in stop_set:
                self.swapped.remove(item)
                if item['swap_id'] is not None:
                    self.kv_offload.discard_swap(item['swap_id'])
                item['req'].live.stop('cancelled')
                finished.append(item['req'])
        for rid in stops:
            req = self.reqs.get(rid)
            if req is None:
                continue
            req.live.stop('cancelled')
            finished.append(req)
        self._retire(finished)

    # ---- Shared prefixes. No rank-local byte budgets or additional link messages. ----
    def _match_idle(self, prompt, free, start):
        pool = self.paged_kv
        if pool is None:
            return self.prefix_pool.match(prompt, free)
        best = None, 0, 'batch'
        for sl in free:
            if sl not in self.prefix_pool.entries:
                continue
            hit = self.prefix_pool.match(prompt, [sl], is_shared_page=lambda lp: pool.has_shared_page(sl, lp), start=start)
            # Even at an exact boundary the next logical page must be private or absent.
            if hit[1] > best[1] and not pool.has_shared_page(sl, hit[1] // PAGE_TOKENS):
                best = hit
        return best

    def _radix_live_src(self, node):
        """A canonical page identifies its entire chained prefix, including all ancestor blocks."""
        n = node.n_tokens

        def valid(sl, tokens, hw):
            if sl is None or not n <= len(tokens) <= hw <= n + self.prefix_pool.limit:
                return False
            if self.paged_kv.page_table_host[sl, node.depth - 1] == node.phys_page:
                return True
            # A duplicate prefill or swap-in can have identical rings on different physical pages.
            key = ROOT_HASH
            for i in range(0, n, BLOCK_TOKENS):
                key = hash_block(key, tokens[i:i + BLOCK_TOKENS])
            return key == node.block_hash

        for req in self.reqs.values():
            live = req.live
            sl = self.model.slots.get(live.seq)
            if (not live.done and not live.seq.failed
                    and valid(sl, live.seq.tokens, self._slot_hw.get(sl, live.fed))):
                return sl
        for sl, (tokens, hw) in self.prefix_pool.entries.items():
            if valid(sl, tokens, max(hw, self._slot_hw.get(sl, 0))):
                return sl
        return None

    def _attach_radix(self, seq, prompt, node, pages, cached, fast_src_slot, tail, reason_override=None):
        """Transfer a new slot reference to each pinned page. Never preempt to serve a hit."""
        if (seq in self.model.slots or seq.tokens or node is None
                or cached != node.n_tokens + (0 if tail is None else len(tail.tokens)) or not 0 < cached < len(prompt)):
            return None
        self._flush_before_prefill()
        dst = self._free_slot()  # may have reclaimed the matched idle source
        pool = self.paged_kv
        if tail is not None:
            self._reclaim_pages(1)
        if (dst is None or dst in self.model.slots.values() or pool.pages_of(dst)
                or not self.radix_tree.contains_path(node, pages)):
            return None
        fast = (fast_src_slot is not None and fast_src_slot != dst
                and self._radix_live_src(node) == fast_src_slot)
        ready = node.snapshot is not None if tail is None else pool.free_count > 0
        if not fast and (self.radix_stager is None or not ready):
            return None
        self.model.reserve([seq], preferred={seq: dst})
        try:
            pool.adopt_shared(dst, pages)
            if fast:
                self._fork(fast_src_slot, dst, cached)
            elif tail is not None:
                self.radix_stager.unpack_tail(dst, tail.snapshot, pool.allocate_for_slot(dst, cached)[-1])
            else:
                chunks, payloads, _ = node.snapshot
                self.radix_stager.unpack_boundary(dst, cached, chunks, payloads)
                self.model.kv_changed()
            self._slot_hw[dst] = cached
            self.model.sync_page_table()
            seq.tokens = list(prompt[:cached])
        except Exception:
            pool.free_slot(dst)
            self._slot_hw.pop(dst, None)
            self.model.retire([seq])
            raise
        if reason_override is None:
            self.radix_hits += 1
        reason = reason_override or ('radix_hit' if cached == len(prompt) - 1 else 'radix_extend')
        return cached, reason

    def _capture_boundary(self, sl, n):
        if self.radix_stager is None:
            self.radix_stager = self._stager()
        return None if self.radix_stager is None else self.radix_stager.pack_boundary(sl, n)

    def _register_radix_blocks(self, req, *, start=None):
        tree, live = self.radix_tree, req.live
        if (tree is None or not req.cache_ok or live.finish == 'error'
                or live.seq.failed or live.fed < BLOCK_TOKENS
                or (start is not None and start // BLOCK_TOKENS == live.fed // BLOCK_TOKENS)):
            return
        sl = self.model.slots.get(live.seq)
        if sl is None:
            return
        tokens = live.seq.tokens
        pages = self.paged_kv.pages_of(sl)
        hw = self._slot_hw.get(sl, len(tokens))
        tree.register_chain(tokens, pages, paged_kv=self.paged_kv, tick=self.ticks, hw=hw,
                            capture_fn=lambda n: self._capture_boundary(sl, n), rewind_limit=self.prefix_pool.limit)

    def _try_radix_reattach(self, req) -> bool:
        if (self.radix_tree is None or not req.cache_ok or req.live.fed
                or req.live.done or req.live.seq in self.model.slots or len(req.prompt) <= self.cached_from):
            return False
        match = self.radix_tree.match(req.prompt, live_match_fn=self._radix_live_src, tick=self.ticks)
        if not match[2]:
            return False
        hit = self._attach_radix(req.live.seq, req.prompt, *match, reason_override='radix_dedup')
        if hit is None:
            return False
        self._req_meta[req.rid] = (*hit, 0, 0)
        self.radix_dedups += 1
        self.radix_tree.dedups += 1
        return True

    def _radix_ready(self, lives):
        """Hold a prompt back until its leader has filled the pages they share."""
        leaders, waiting = {}, set()
        for live in sorted(lives, key=lambda l: l.key.admit_seq):
            req = live.key
            if (live.done or live.fed or not req.cache_ok or len(req.prompt) <= self.cached_from
                    or live.seq in self.model.slots):
                continue
            if req.radix_wait is not None:
                leader, end = req.radix_wait
                if self.reqs.get(leader.rid) is leader and not leader.live.done and leader.live.fed < end:
                    waiting.add(req)
                    continue
                req.radix_wait = None
                # A cancelled producer may have published no usable boundary.
                self._req_meta[req.rid] = (0, 'batch', 0, 0)
            if self._try_radix_reattach(req):
                continue
            key = hash_block(ROOT_HASH, req.prompt[:BLOCK_TOKENS])
            leader = leaders.setdefault(key, req)
            if leader is not req:
                common = min(len(leader.prompt) - 1, len(req.prompt) - 1,
                             batch_sched.common_prefix(leader.prompt, req.prompt))
                if target := self._shared(leader, common):
                    req.radix_wait = leader, target
                    waiting.add(req)
        return [live for live in lives if live.key not in waiting]

    # ---- Paged ownership. These operations must run in identical order on both ranks. ----
    def _idle_slots(self):
        used = set(self.model.slots.values())
        return [sl for sl in self.prefix_pool.entries if sl not in used]

    def _available_pages(self):
        pool = self.paged_kv
        evictable = self.radix_tree.evictable_count(pool) if self.radix_tree is not None else 0
        return pool.free_count + sum(len(pool.pages_of(sl)) for sl in self._idle_slots()) + evictable

    def _reclaim_idle_slot(self, sl):
        if sl in self.model.slots.values():
            raise RuntimeError('cannot reclaim an active KV slot')
        tokens, hw = self.prefix_pool.entries[sl]
        if self.kv_offload is not None:
            self.kv_offload.sync_and_offload(self.link, sl, tokens, hw, phys_pages=self.paged_kv.pages_of(sl))
        self.prefix_pool.invalidate(sl)  # release callback returns the physical pages
        self._slot_hw.pop(sl, None)

    def _reclaim_pages(self, needed):
        for sl in self._idle_slots():
            if self.paged_kv.free_count >= needed:
                break
            self._reclaim_idle_slot(sl)
        while self.paged_kv.free_count < needed and self.radix_tree is not None:
            if self.radix_tree.evict_one_leaf(self.paged_kv) is None:
                break
            self.radix_evictions += 1

    def _free_slot(self):
        used = set(self.model.slots.values())
        for sl in range(self._slots):
            if sl not in used and sl not in self.prefix_pool.entries:
                return sl
        idle = self._idle_slots()
        if idle:
            self._reclaim_idle_slot(idle[0])
            return idle[0]
        return None

    def _reserve_paged(self, seq):
        if seq not in self.model.slots:
            sl = self._free_slot()
            if sl is None:
                raise RuntimeError('no usable paged KV slot')
            self.model.reserve([seq], preferred={seq: sl})
            self._slot_hw[sl] = 0
        return int(self.model.slots[seq])

    def _restore_prefix(self, seq, slot, eid, cached):
        pool = self.paged_kv
        mark = cached
        kwargs = {}
        if pool is not None:
            # A rewind still restores the entire entry, including its tail page.
            entries = getattr(self.kv_offload, 'entries', {})
            ent = entries.get(eid)
            n = getattr(ent, 'n', cached)
            mark = getattr(ent, 'hw', cached)
            need = pool.needed_pages(n)
            if self._available_pages() < need:
                return False  # an idle hit must never displace a live request
            self._reclaim_pages(need)
            if pool.free_count < need:  # idle slots may have shared pages with active requests
                return False
            slot = self._free_slot()
            if slot is None or (hasattr(self.kv_offload, 'entries') and eid not in entries):
                return False  # reclamation displaced this hit from the host LRU
        else:
            self.prefix_pool.invalidate(slot)
        self.model.reserve([seq], preferred={seq: slot})
        if pool is not None:
            kwargs['dst_phys_pages'] = pool.allocate_for_slot(slot, n)
        self.kv_offload.restore(eid, slot, draft=self.model.draft, **kwargs)
        self._slot_hw[slot] = mark
        self.model.sync_page_table()
        return True

    def _preempt(self, req):
        live, pool = req.live, self.paged_kv
        if req.pending is not None or live.pending < 1:
            raise ProtocolError('apply sampled outputs before preemption')
        self._flush_before_prefill()
        sl = self.model.slots[live.seq]
        # fed is the accepted input length. The last emitted token is still
        # pending in live.generated. Rejected draft rows only count toward hw.
        n = live.fed
        tokens = tuple(live.seq.tokens)
        hw = max(n, self._slot_hw.pop(sl, 0))
        swap_id = None
        offload = self.kv_offload
        if offload is not None and n >= offload.min_tokens:
            swap_id = offload.swap_out(sl, n, pool.pages_of(sl), tokens, hw=hw)
        if swap_id is None:
            self.recomputes += 1
        pool.free_slot(sl)
        self.model.retire([live.seq])
        live.seq.tokens = []  # Executor.reserve requires a fresh sequence
        self.reqs.pop(req.rid)
        self.swapped.append(dict(rid=req.rid, req=req, swap_id=swap_id, tokens=tokens, n_tokens=n,
                                 needed_pages=pool.needed_pages(n), recompute_only=swap_id is None,
                                 admit_seq=req.admit_seq, swapped_at=self.ticks, hw=hw))
        self.preemptions += 1

    def _resume_oldest(self):
        if not self.swapped or len(self.reqs) >= self.max_batch:
            return
        item = self.swapped[0]
        need = item['needed_pages']
        target = need + int(bool(self.reqs))
        if self._available_pages() < target:
            return
        self._flush_before_prefill()
        self._reclaim_pages(need)
        if self.paged_kv.free_count < need or self._available_pages() < target:
            return
        sl = self._free_slot()
        if sl is None:
            return
        req = item['req']
        seq = req.live.seq
        self.model.reserve([seq], preferred={seq: sl})
        pages = self.paged_kv.allocate_for_slot(sl, item['n_tokens'])
        if item['recompute_only']:
            # Live.fed is derived from seq.tokens. Replay prompt + generated
            # inputs without re-drawing, re-emitting or resetting the sampler.
            seq.tokens = []
            self._slot_hw[sl] = 0
        else:
            self.kv_offload.swap_in(item['swap_id'], sl, pages, draft=self.model.draft)
            seq.tokens = list(item['tokens'])
            self._slot_hw[sl] = item['hw']
        self.model.sync_page_table()
        self.swapped.popleft()
        self.reqs[req.rid] = req
        self.resumes += 1

    def _capacity_error(self, req, end):
        req.live.stop('error')
        self.emit1('error', id=req.rid, fatal=False,
                   message=f'cannot reserve {end} KV positions within the available page pool')
        self._retire([req])

    def _ensure_pages(self, demand_by_req, shield_rids=()):
        """Reserve a whole tick before its first launch. Return False if the plan lost a member."""
        pool = self.paged_kv
        if pool is None:
            return True
        demand = dict(demand_by_req)
        limit = self._limit
        for req, end in list(demand.items()):
            if end > limit:
                self._capacity_error(req, end)
                del demand[req]
        slots = {req: self._reserve_paged(req.live.seq) for req in demand}
        extra = {r: max(0, pool.needed_pages(end) - len(pool.pages_of(slots[r])))
                 for r, end in demand.items()}
        need = sum(extra.values())
        if need > pool.free_count:
            self._reclaim_pages(need)
        while need > pool.free_count:
            victims = [r for r in self.reqs.values() if r.rid not in shield_rids and
                       r.live.seq in self.model.slots and
                       (extra.get(r) or pool.pages_of(self.model.slots[r.live.seq]))]
            if len(self.reqs) == 1 or not victims:
                # No other owner can release pages. Suspending and immediately
                # resuming the sole request would repeat this tick forever.
                victim = max((r for r in demand if extra[r]), key=lambda r: r.admit_seq)
                self._capacity_error(victim, demand[victim])
            else:
                victim = max(victims, key=lambda r: (r.admit_seq, -r.live.fed, r.rid))
                self._preempt(victim)
            need -= extra.pop(victim, 0)
            demand.pop(victim, None)
            if need > pool.free_count:
                self._reclaim_pages(need)  # the last slot reference may have just left a pinned leaf
        for req, end in demand.items():
            first = req.live.fed // PAGE_TOKENS
            if any(pool.has_shared_page(slots[req], lp) for lp in range(first, pool.needed_pages(end))):
                raise RuntimeError('cannot write into a shared KV prefix')
            if extra[req]:
                pool.allocate_for_slot(slots[req], end)
        self.model.sync_page_table()
        return len(demand) == len(demand_by_req)

    # ---- Mode 0: Zero-penalty Solo DSpark B=6 fast-path ---------------------------------------------------
    def _log_solo(self, req, width, last, start, before_run, after_run, emitted, sample_s=0.):
        """last: the position after the block's last row."""
        # Only read host clocks and already-collected draft data. No CQ drains.
        end = time.monotonic()
        draft = self.model.draft_times() if width == DRAFTED else None
        print('SOLO_SPLIT_MS ' + json.dumps(dict(id=req.rid, t=start, width=width,
              step=len(req.live.generated)-emitted, emitted=emitted,
              sampled=req.sampled, small=last <= self.model.short_limit,
              overlap_us=draft[0]/1e3 if draft else None, draft_us=draft[1]/1e3 if draft else None,
              before=1000*(before_run-start), run=1000*(after_run-before_run),
              after=1000*(end-after_run), sample=1000*sample_s, decision=self._decision_ms,
              block=1000*req.last_t, wall=1000*(end-start))), file=sys.stderr, flush=True)

    def _copied(self, req, last, remaining, add=False):
        """The next proposals of who decodes alone if his text goes on as it did before (lookup.Copies), or none. Then nobody asks the draft model, whose block takes as long.
        Both ranks find the same. add: his text has gone on, and nothing is drafted ahead yet."""
        seq, model = req.live.seq, self.model
        start = len(seq.tokens)
        if req.copies is None:
            req.copies, add = Copies(), True
        known, other = len(req.copies.text), len(req.others)
        if add and known < other+start:
            req.copies.add(req.others[known:known+INDEXED] if known < other else seq.tokens[known-other:known-other+INDEXED])
        if (len(req.copies.text) != other+start or not COPIED < min(remaining, self.micro) or start+COPIED+1 > self._limit
                or not model.is_recorded(1+COPIED, 0, short=start+COPIED < model.short_limit)):
            return []
        drafts, _ = req.copies.propose(last, COPIED)
        return drafts if all(t < VOCAB for t in drafts) else []         # the places of an image have no words

    def _solo_block(self, req, *, shield_rids=()):
        if self._profile:
            start_call = time.monotonic()
        from .lookup import accepted
        model, micro, ctx_limit = self.model, self.micro, self._limit
        st = self._solo_state(req)
        seq = req.live.seq
        if self.paged_kv is not None:
            slot = self._reserve_paged(seq)
        else:
            model.reserve([seq])
            slot = int(model.slots[seq])
        start = len(seq.tokens)
        if start == 0:
            self._slot_hw[slot] = 0
        self.prefix_pool.invalidate(slot)
        last = req.live.inputs(1)[0]
        remaining = req.count - len(req.live.generated)
        if remaining <= 0:
            req.live.stop('length')
            self._retire([req])
            return
        lookahead = int(self.lookahead)
        tree_tail = model.tree and lookahead < micro
        draft, comb, eos_cap, proposals = [], None, None, 0
        can_draft = (lookahead < min(remaining, micro)
                     or (tree_tail and not model.draft_cold
                         and remaining >= 2 and start + lookahead + 1 <= ctx_limit))
        copied = self._copied(req, last, remaining)
        if self.paged_kv is not None:
            can_draft = can_draft and start + lookahead + 1 <= ctx_limit
            depth = len(copied) or (lookahead if can_draft and start >= st['next_draft'] else 0)
            if not self._ensure_pages({req: start + depth + 1}, shield_rids=shield_rids):
                return
        begin = time.monotonic()
        if copied:
            draft, proposals = copied, COPIED
        elif start >= st['next_draft'] and can_draft:
            was_cold = model.draft_cold
            draft, comb = model.draft_tree(start, last, lookahead, slot=slot)
            if EOS in draft:
                eos_idx = draft.index(EOS)
                if tree_tail and not was_cold and eos_idx >= 1 and len(draft) == BLOCK:
                    if comb is not None and comb.k <= eos_idx and EOS not in comb.tokens:
                        pass
                    else:
                        comb = None
                        draft = [0 if i >= eos_idx else draft[i] for i in range(len(draft))]
                        eos_cap = eos_idx
                else:
                    st['next_draft'] = start + eos_idx + 1
                    draft, comb = [], None
            proposals = len(draft)
            if comb is not None and not ((comb.is_tree or comb.k < proposals) and proposals == BLOCK):
                comb = None
        chunk = [last, *(comb.tokens if comb is not None else draft)]
        if not 1 <= len(chunk) <= micro or any(not 0 <= t < VOCAB for t in chunk):
            raise ValueError('invalid solo DSpark inputs')
        ids, keep, rows, leaf = [], 0, None, None

        def accept(ids):
            """How many tokens the text gets, their rows, and the leaf of the tree with the last one."""
            if comb is not None:
                return comb.accept(ids)
            n = accepted(ids, draft[:eos_cap] if eos_cap is not None else draft)
            return n, range(n), None

        def settle(keep, leaf):
            """The text without the proposals that were wrong."""
            if leaf is not None:
                del seq.tokens[start + keep - 1:]
                seq.tokens.append(leaf[2])
            else:
                del seq.tokens[start + keep:]

        def follow(token, remaining):
            """The next draft, unless the text goes on as it did before."""
            if self._copied(req, token, remaining, add=True) or len(seq.tokens) < st['next_draft']:
                return
            if (lookahead < min(remaining, micro)
                    or (tree_tail and not model.draft_cold
                        and remaining >= 2 and len(seq.tokens) + lookahead + 1 <= ctx_limit)):
                model.draft_ahead(len(seq.tokens), seq.tokens[HISTORY] + [token], slot=slot)

        def move(leaf):
            if leaf is not None and leaf[0] != leaf[1]:
                model.relocate(start + leaf[0], start + leaf[1], slot=slot)
        known = []

        def said(ids):
            n, at, end = accept(ids)
            known[:] = n, end, ids[at[-1]]
            return [[ids[r] for r in at]]

        def launch():
            n, end, token = known
            settle(n, end)
            move(end)
            follow(token, remaining-n)
        model.certain = None if shield_rids or len(chunk) == 1 else self._certain([(req.live, micro)], said)
        model.launch_next = launch
        try:
            if self._profile:
                before_run = time.monotonic()
            model.run([seq], [chunk], True, tree=comb)
            if self._profile:
                after_run = time.monotonic()
            ids = list(model.last_ids)
            if len(ids) != len(chunk) or any(not 0 <= t < VOCAB for t in ids):
                raise FloatingPointError('invalid graph verifier predictions')
            self._agreed = model.again
            keep, rows, leaf = accept(ids)
            if keep > remaining:
                keep, rows, leaf = remaining, range(remaining), None
        finally:
            self._slot_hw[slot] = max(self._slot_hw.get(slot, 0), start + len(chunk))
            settle(keep, leaf)
        emitted = [int(ids[r]) for r in rows]
        launched = model.again and bool(known)          # launch() has done that already, on the rank with the draft model
        if not launched:
            move(leaf)
        # Commit tokens (truncating reported output at stop_ids/EOS/length).
        block_out = []
        done = False
        for tok in emitted:
            block_out.append(tok)
            if self._commit(req, tok):
                done = True
                break
        if len(block_out) < keep:
            # The verifier can accept past an application stop token.
            del seq.tokens[start + len(block_out):]
        self._register_radix_blocks(req, start=start)
        remaining_after = req.count - len(req.live.generated)
        if not done and remaining_after > 0 and not launched:
            follow(block_out[-1], remaining_after)
        elapsed = time.monotonic() - begin
        self.steps += 1
        self.solo_blocks += 1
        req.blocks += 1
        req.last_t = elapsed
        if req.ttft is None:
            req.ttft = time.monotonic() - req.started
        cached, reason, prop_tot, acc_tot = self._req_meta.get(req.rid, (0, 'batch', 0, 0))
        if proposals:
            prop_tot += proposals
            acc_tot += min(len(block_out) - 1, proposals)
        self._req_meta[req.rid] = (cached, reason, prop_tot, acc_tot)
        if self.rank == HEAD:
            self.emit('tok', id=req.rid, ids=block_out, t=round(elapsed, 6), p=proposals)
            if self._profile:
                self._log_solo(req, len(chunk), start + len(chunk), start_call, before_run, after_run, len(block_out))
        if done:
            self._retire([req])

    def _solo_sampled_block(self, req, *, shield_rids=()):
        """Zero-penalty Solo DSpark B=6 speculative sampling block on slot_k (matches serve_engine._decode_sampled)."""
        if self._profile:
            start_call = time.monotonic()
        model, micro, ctx_limit = self.model, self.micro, self._limit
        seq = req.live.seq
        if self.paged_kv is not None:
            slot = self._reserve_paged(seq)
        else:
            model.reserve([seq])
            slot = int(model.slots[seq])
        start = len(seq.tokens)
        if start == 0:
            self._slot_hw[slot] = 0
        self.prefix_pool.invalidate(slot)
        last = req.live.inputs(1)[0]
        remaining = req.count - len(req.live.generated)
        if remaining <= 0:
            req.live.stop('length')
            self._retire([req])
            return
        lookahead = int(self.lookahead)
        begin = time.monotonic()
        draft = self._copied(req, last, remaining) if lookahead > 0 else []
        can_draft = not draft and (start >= req.next_draft and lookahead > 0 and lookahead < min(remaining, micro)
                                   and start + lookahead + 1 <= ctx_limit)
        if self.paged_kv is not None and not self._ensure_pages(
                {req: start + (lookahead if can_draft else len(draft)) + 1}, shield_rids=shield_rids):
            return
        if can_draft:
            draft = model.draft_proposal(start, last, lookahead, slot=slot)
            if EOS in draft:
                req.next_draft = start + draft.index(EOS) + 1
                draft = []
        chunk = [last, *draft]
        if not 1 <= len(chunk) <= micro or any(not 0 <= t < VOCAB for t in chunk):
            raise ValueError('invalid solo sampled DSpark inputs')
        keep, outs, lps, stop = 0, [], None, False
        try:
            if self._profile:
                before_run = time.monotonic()
            logits = model.run([seq], [chunk], True, full=True)
            if self.rank == HEAD:
                if self._profile:
                    after_run = time.monotonic()
                outs, lps = req.sampler.speculate(np.asarray(logits), draft, direct_draw=self.paged_kv is not None)
                if self._profile:
                    sample_s = time.monotonic() - after_run
                hit = next((i for i, t in enumerate(outs) if t in req.stop_ids), None)
                if hit is not None:
                    outs = outs[:hit + 1]
                    if lps is not None:
                        lps = lps[:hit + 1]
                stop, keep, outs = self.exchange(req.rid, len(outs), outs, stop=hit is not None)
                stop = stop or hit is not None
            else:
                stop, keep, outs = self.exchange(req.rid)
            if keep != len(outs) or not 1 <= keep <= len(chunk):
                raise RuntimeError('invalid sampled block decision')
        finally:
            self._slot_hw[slot] = max(self._slot_hw.get(slot, 0), start + len(chunk))
            del seq.tokens[start + keep:]
        elapsed = time.monotonic() - begin
        self.steps += 1
        self.solo_blocks += 1
        req.blocks += 1
        req.last_t = elapsed
        if req.ttft is None:
            req.ttft = time.monotonic() - req.started
        block_out = []
        done = False
        for tok in outs:
            block_out.append(int(tok))
            if self._commit(req, int(tok)):
                done = True
                break
        if stop and not done:
            req.live.stop('cancelled')
            done = True
        self._register_radix_blocks(req, start=start)
        remaining_after = req.count - len(req.live.generated)
        copied = not done and remaining_after > 0 and lookahead > 0 and self._copied(req, block_out[-1], remaining_after, add=True)
        if (not done and remaining_after > 0 and lookahead > 0 and not copied and len(seq.tokens) >= req.next_draft
                and lookahead < min(remaining_after, micro) and len(seq.tokens) + lookahead + 1 <= ctx_limit):
            model.draft_ahead(len(seq.tokens), seq.tokens[HISTORY] + [outs[-1]], slot=slot)
        cached, reason, prop_tot, acc_tot = self._req_meta.get(req.rid, (0, 'batch', 0, 0))
        if draft:
            prop_tot += len(draft)
            acc_tot += min(len(block_out) - 1, len(draft))
        self._req_meta[req.rid] = (cached, reason, prop_tot, acc_tot)
        if self.rank == HEAD:
            fields = dict(id=req.rid, ids=block_out, t=round(elapsed, 6), p=len(draft))
            if lps is not None:
                fields['lp'] = [[t, round(lp, 6), [[i, round(v, 6)] for i, v in top]] for t, lp, top in lps]
            self.emit('tok', **fields)
            if self._profile:
                self._log_solo(req, len(chunk), start + len(chunk), start_call, before_run, after_run,
                               len(block_out), sample_s)
        if done:
            self._retire([req])

    def _run_step_runs(self, runs, *, shield_rids=(), prefill_only=False):
        model = self.model
        finished = []
        if self.paged_kv is not None:
            # Plan every group together. No preemption between sampled logits
            # and their decision frame, even with separate prefill runs.
            demand = {live.key: live.fed + n for run in runs for live, n in run}
            if not self._ensure_pages(demand, shield_rids):
                runs = [[(l, n) for l, n in run if l.key.rid in self.reqs] for run in runs]
        for run in runs:
            if not run:
                continue
            full = any(l.key.sampled and l.pending == n for l, n in run)
            fresh = {id(live.seq) for live, _ in run if live.fed == 0}
            begin = time.monotonic()
            model.certain = self._certain(run) if len(runs) == 1 and not (full or prefill_only) else None
            ids, logits, outputs = batch_sched.execute(model, run, full=full, prefill_only=prefill_only)
            self._agreed = model.again
            elapsed = time.monotonic() - begin
            self.steps += 1
            for live, n in run:
                sl = model.slots.get(live.seq)
                if sl is not None:
                    self.prefix_pool.invalidate(sl)
                    if id(live.seq) in fresh:
                        self._slot_hw[sl] = len(live.seq.tokens)
                    else:
                        self._slot_hw[sl] = max(self._slot_hw.get(sl, 0), len(live.seq.tokens)+self._agreed)
                    self._register_radix_blocks(live.key, start=live.fed - n)
            for live, row in outputs:
                req = live.key
                req.blocks += 1
                req.last_t = elapsed
                if req.ttft is None:
                    req.ttft = time.monotonic() - req.started
                if req.sampled:
                    if self.rank == HEAD:
                        outs, lps = req.sampler.speculate(np.asarray(logits)[row:row+1], [])
                        req.pending = int(outs[0])
                        self._emit_tok(req, [req.pending], elapsed, lps)
                    continue
                token = int(ids[row])
                self._emit_tok(req, [token], elapsed, None)
                if self._commit(req, token):
                    finished.append(req)
        self._retire(finished)
        if self._reading is not None:           # the next chunk may come before the next decision
            self._tell()

    def _certain(self, run, said=None):
        """Before a step, on the rank that has its IDs first: a function that says of these whether the same people go on with them and nobody else, whatever there is. None: that cannot be. With
        the IDs it tells the other rank, and there is no decision to send. Behind a step of one row for everybody both begin the next one at once (Executor.run). said: of a drafted block, what
        each of them gets by the IDs, or None. Then the next draft goes in one piece (Draft.confirm). All cards wait for the answer, so what does not depend on the IDs is looked at here. Who hangs up
        behind it is in one more step."""
        ctl, pool, last = self.control, self.paged_kv, []
        if (self.rank != HEAD or not (isinstance(ctl, BatchControl) or getattr(ctl, 'direct', False)) or len(run) != len(self.reqs) or not said and len(run) <= len(batch_sched.WIDTHS) and self._dspark
                or self._reading or self.swapped or self.backlog and len(run) < self.max_batch):
            return None
        for live, rows in run:
            req, end, slot, left = live.key, live.fed+2*rows, self.model.slots.get(live.seq), live.limit-len(live.generated)       # end: behind this step and the next one
            if (live.pending != 1 or left < 2 or end > self._limit or req.rid in ctl.stopped
                    or pool is not None and (slot is None or pool.needed_pages(end) > len(pool.pages_of(slot)))):
                return None
            last.append(({*req.stop_ids, EOS} if live.eos else req.stop_ids, left))

        def certain(ids):
            texts = said(ids) if said else [[t] for t in ids]
            return bool(texts and all(len(text) < left and not any(t in some for t in text) for text, (some, left) in zip(texts, last)) and not (ctl.news() or self.teardown.stop_requested))
        return certain

    def _flush_before_prefill(self):
        if (self._solo is not None or self._mode in (batch_sched.MODE_SOLO_DSPARK_SAMPLED,
                                                    batch_sched.MODE_MULTI_DSPARK) or self.model.drafting_ahead()):
            self._flush_solo()
        self._mode = None

    def _on_chunk_committed(self, req):
        """Publish only committed rows, before the next chunk overwrites the rings."""
        begin = time.monotonic()
        self._register_radix_blocks(req)
        req.copies_s += time.monotonic()-begin
        if self.radix_tree is None or not req.cache_ok:
            return
        for follower in self.reqs.values():
            wait = follower.radix_wait
            if wait is not None and wait[0] is req and req.live.fed >= wait[1]:
                follower.radix_wait = None
                if not self._try_radix_reattach(follower):
                    self._req_meta[follower.rid] = (0, 'batch', 0, 0)

    def _takes_chunks(self, live):
        """Whether the chunked prefill reads its prompt from here on."""
        req = live.key
        return live.fed < req.images_end or len(req.prompt)-1-live.fed >= self.chunked_prefill.MIN_TOKENS

    def _others(self, req):
        """The sequences that steps serve while the prompt of a request is read, those with a short prompt of their own too."""
        return [r.live for r in self.reqs.values()
                if r is not req and r.radix_wait is None and not r.live.done and not self._takes_chunks(r.live)]

    def _read_prompts(self, lives):
        """Go on with a prompt that is long or has images, then a step of the others. False: there is no such prompt.

        Without others the tick ends with the chunk, or earlier when a request comes in. Both ranks end it at the same place:
        they have the same requests, and take the same times from the same tables."""
        reading = self._reading
        if reading is not None and (reading.req.live.done or self.reqs.get(reading.req.rid) is not reading.req):
            self._stop_reading()
        if self._reading is None:
            req = next((live.key for live in lives if not live.done and self._takes_chunks(live)), None)
            if req is None:
                return False
            self._reading, req.waited = Reading(req, self._read(req)), time.monotonic()-req.started
        reading = self._reading
        req, others, chunks = reading.req, bool(self._others(reading.req)), self.chunks_read
        steps = others and reading.again        # and nothing else in this tick
        if not steps:
            req.cooled_s += self._cool()
        begin, spent = time.monotonic(), 0
        if not steps:
            try:
                ms = next(reading.work) if reading.ms is None else reading.ms
                while ms is not None and (not others or not spent or spent+ms <= PIECE_MS):
                    spent += ms
                    ms = next(reading.work)
                reading.ms = ms
            except StopIteration:
                self._reading = None
                if req.rid in self.reqs:
                    self.chunked_prefill.finish()
        reading.again = others and spent > PIECE_MS
        middle = time.monotonic()
        self._step(self._others(req), shield_rids={req.rid})
        req.prefill_s, req.chunks_s = req.prefill_s+middle-begin, req.chunks_s+spent/1e3
        end = time.monotonic()
        if others:                              # their step waited for the pieces before it
            req.others_s += max(0., end-middle-spent/1e3)
        self.pace.reads(end-begin, req.chunks[-1] if self.chunks_read > chunks else 0)
        return True

    def _cool(self):
        """A rest for the cards behind a chunk, if they need one."""
        return self.pace.rest(sum(len(r.prompt)-r.live.fed for r in self.reqs.values() if not r.live.done and self._takes_chunks(r.live)))

    def _stop_reading(self):
        """Leave a prompt where it is, because its request is over. What a chunk has written so far goes with the slot."""
        reading, self._reading = self._reading, None
        if reading is not None:
            self.model.drain()          # the cards may still read what the host holds for them
            reading.work.close()
            self.chunked_prefill.finish()

    def _read(self, req):
        """Read a prompt up to its last position, or until too little is left for a chunk: its images, then the chunks.

        A generator: before each piece of work it yields the ms that this takes, by a table, or None where the tick should
        end in any case. The others may get a step there, and nothing that they do reaches this slot: it is shielded."""
        chunked, live, shield = self.chunked_prefill, req.live, {req.rid}
        left = -live.fed % PANEL        # up to the next multiple there is text (start_of)
        while left:
            align, status = (_prefill_width([live], left, self.model.short_limit) if self._reuse_prefill_plans
                             else (min(self.max_rows, left), True))
            yield STEP_MS
            self._run_step_runs([[(live, align)]], shield_rids=shield, prefill_only=status)
            if req.rid not in self.reqs:
                return
            left -= align
        for first, stop in req.images:
            if stop > live.fed:
                yield from self.model.encode_image(req.prompt[first:stop])
        start = live.fed
        chunks = chunked.plan_chunks(len(req.prompt), start=start, least=1 if start < req.images_end else chunked.MIN_TOKENS)
        if not chunks:
            return
        # For an interior slot hit stop at the next page boundary first.
        # Otherwise a full chunk can overwrite its rewind window before publication.
        if self.radix_tree is not None and req.cache_ok and start % BLOCK_TOKENS:
            boundary = start + BLOCK_TOKENS - start % BLOCK_TOKENS
            if boundary < len(req.prompt) - 1:
                # A suffix below the admission threshold is still part of the admitted job.
                chunks = [(start, boundary - start), *chunked.plan_chunks(len(req.prompt), start=boundary, least=1)]
        self._ensure_pages({req: start + sum(fill or chunked.rows for _, fill in chunks)}, shield_rids=shield)
        if req.rid not in self.reqs:
            return
        slot = int(self.model.slots[live.seq])
        chunked.start(req.prompt, chunks)
        for i, (first, fill) in enumerate(chunks):
            end = first + (fill or chunked.rows)
            assert len(live.seq.tokens) == first and self.model.slots[live.seq] == slot
            self.model.sync_page_table()
            # From the first layer on the windows of the slot are no longer those of position `first`, so nobody may copy them.
            self._slot_hw[slot] = max(self._slot_hw.get(slot, 0), end)
            # The active slot owns these pages. Dropping stale metadata
            # must never invoke the idle-slot release callback.
            self.prefix_pool.take(slot)
            yield from chunked.run_chunk(req.prompt, first, fill, slot=slot, following=chunks[i+1:], news=self._news)
            end = min(end, len(req.prompt)-1)           # a step still gives the logits, even if the chunk has the last row (chunk_last_row.py)
            live.seq.tokens.extend(req.prompt[first:end])
            self.chunks_read += 1
            req.send(end-first)
            self._on_chunk_committed(req)
            self.emit1('prefill', id=req.rid, done=end, total=len(req.prompt) - 1)
            if i+1 < len(chunks):
                yield None

    def _news(self):
        return (isinstance(self.control, BatchControl) or getattr(self.control, 'direct', False)) and self.control.news()

    def _multi_block(self, active_reqs, *, shield_rids=()):
        """A step of five to eight rows: the last token of everybody, and the proposals that are worth a row (Engine.draft_multi). Only sampled blocks need an acceptance frame."""
        from .lookup import accepted
        model, k, limit = self.model, len(active_reqs), self._limit
        depth = min(batch_sched.draft_width(active_reqs[0].live, k), int(self.lookahead))
        if k < 2 or depth < 1:
            return False
        most = 1 + depth
        seqs = [r.live.seq for r in active_reqs]
        starts = [r.live.fed for r in active_reqs]
        remain = [r.count - len(r.live.generated) for r in active_reqs]
        if (any(l < 1 for l in remain) or any(pos < 1 or pos + most > limit for pos in starts)
                or any(r.live.pending != 1 for r in active_reqs)):
            return False
        if self.paged_kv is not None:
            demand = {r: r.live.fed + most for r in active_reqs}
            if (not self._ensure_pages(demand, shield_rids=shield_rids)
                    or any(r.rid not in self.reqs for r in active_reqs)):
                return False
        else:
            model.reserve(seqs)
        entries = [(int(model.slots[r.live.seq]), r.live.fed, int(r.live.inputs(1)[0])) for r in active_reqs]
        begin = time.monotonic()
        drafts = model.draft_multi(entries, depth)
        if drafts is None or len(drafts) != k:
            return False
        if any(len(row) > depth or any(not 0 <= t < VOCAB or t == EOS for t in row) for row in drafts) or sum(map(len, drafts)) > self.micro-k:
            raise ValueError('invalid multi-slot draft')
        chunks, group = batch_sched.blocks([last for _, _, last in entries], drafts, depth)
        ends = np.cumsum([len(chunk) for chunk in chunks]).tolist()
        rows = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)]

        sampled = any(r.sampled for r in active_reqs)
        lps, cancelled, texts = [None] * k, 0, []

        def said(ids):
            texts[:] = [ids[r][:accepted(ids[r], row)] for r, row in zip(rows, drafts)]
            return texts
        model.certain = None if sampled or shield_rids else self._certain([(r.live, most) for r in active_reqs], said)
        launch = model.launch_next = lambda: model.draft_multi_ahead([(slot, start+len(text), int(text[-1])) for (slot, start, _), text in zip(entries, texts)], depth)
        try:
            logits = model.run(seqs, chunks, True, full=sampled, group=group)
            ids = list(model.last_ids)
            if len(ids) != ends[-1] or any(not 0 <= t < VOCAB for t in ids):
                raise FloatingPointError('invalid multi-slot verifier predictions')
            if sampled and self.rank != HEAD:
                raw = self.link.recv(self.IDS, MULTI_ACCEPT, _ACCEPT_WORDS, 4*_ACCEPT_WORDS)
                outs, cancelled = unpack_multi_accept(raw, k, most)
            else:
                frame = bytes(4 * _ACCEPT_WORDS)
                try:
                    if sampled:
                        logits = np.asarray(logits)
                        if logits.shape != (ends[-1], VOCAB):
                            raise ValueError('invalid multi-slot logits')
                    outs = []
                    for i, req in enumerate(active_reqs):
                        proposal = drafts[i]
                        if req.sampled:
                            tokens, lps[i] = req.sampler.speculate(
                                logits[rows[i]], proposal, direct_draw=self.paged_kv is not None)
                        else:
                            predictions = ids[rows[i]]
                            tokens = list(map(int, predictions[:accepted(predictions, proposal)]))
                        tokens = tokens[:remain[i]]
                        hit = next((j for j, t in enumerate(tokens) if t in req.stop_ids), None)
                        if hit is not None:
                            tokens = tokens[:hit+1]
                        if lps[i] is not None:
                            lps[i] = lps[i][:len(tokens)]
                        outs.append(tokens)
                        if sampled and (self.control.should_stop(req.rid) or self.teardown.stop_requested):
                            cancelled |= 1 << i
                    if sampled:
                        frame = pack_multi_accept(k, most, outs, cancelled)
                finally:
                    if sampled:
                        # An invalid header releases the peer on sampler failure.
                        self.link.send(self.IDS, MULTI_ACCEPT, _ACCEPT_WORDS, frame)
            for i, tokens in enumerate(outs):
                if (not 1 <= len(tokens) <= min(remain[i], 1 + len(drafts[i]))
                        or tokens[:-1] != drafts[i][:len(tokens)-1]
                        or any(t in active_reqs[i].stop_ids for t in tokens[:-1])
                        or (not active_reqs[i].sampled and tokens != ids[rows[i]][:len(tokens)])):
                    raise ProtocolError('inconsistent multi-slot decision')
        finally:
            for (sl, _, _), start, chunk in zip(entries, starts, chunks, strict=True):
                self._slot_hw[sl] = max(self._slot_hw.get(sl, 0), start + len(chunk))
                self.prefix_pool.invalidate(sl)
        elapsed = time.monotonic() - begin
        self._agreed = model.again
        if model.again and not texts:           # the other rank has launched the next draft already
            texts[:] = outs
            launch()
        finished = []
        for i, req in enumerate(active_reqs):
            tokens, proposed = outs[i], len(drafts[i])
            del seqs[i].tokens[starts[i] + len(tokens):]
            self._register_radix_blocks(req, start=starts[i])
            for tok in tokens:
                if self._commit(req, int(tok)):
                    break
            if cancelled & (1 << i) and not req.live.done:
                req.live.stop('cancelled')
            req.blocks += 1
            req.last_t = elapsed
            if req.ttft is None:
                req.ttft = time.monotonic() - req.started
            cached, reason, total, kept = self._req_meta.get(req.rid, (0, 'batch', 0, 0))
            self._req_meta[req.rid] = (cached, reason, total + proposed, kept + len(tokens) - 1)
            if req.live.done:
                finished.append(req)
        # Launch before SSE formatting and the next admission decision. The
        # next draft exchange validates every seed again after any slot changes.
        if (not model.again and not finished
                and all(r.count > len(r.live.generated) and r.live.fed + most <= limit
                        for r in active_reqs)):
            next_entries = [(int(model.slots[r.live.seq]), r.live.fed, int(r.live.generated[-1]))
                            for r in active_reqs]
            model.draft_multi_ahead(next_entries, depth)
        for i, req in enumerate(active_reqs):
            self._emit_tok(req, outs[i], elapsed, lps[i], proposed=len(drafts[i]))
        self.steps += 1
        self.multi_blocks += 1
        self._retire(finished)
        return True

    # ---- one scheduler tick ------------------------------------------------------------------------------
    def tick(self):
        if not hasattr(self.link, 'hold'):
            return self._tick()
        # A step may leave its message with the IDs for behind the launch of the next draft. If there is none, it goes now.
        self.model.holds_ids = True
        try:
            self._tick()
        finally:
            self.model.holds_ids = False
            self.link.release()

    def _tick(self):
        self.ticks += 1
        if self.paged_kv is not None:
            if any(r.pending is not None for r in self.reqs.values()):
                raise ProtocolError('apply sampled outputs before scheduling a paged tick')
            self._resume_oldest()
        lives = [r.live for r in self.reqs.values()]
        if self.radix_tree is not None:
            lives = self._radix_ready(lives)
        if self.chunked_prefill is not None and self._read_prompts(lives):
            return
        full = len(self.reqs) >= self.max_batch or bool(self.swapped)
        self._step(lives, backlog=0 if full else self._backlog_pending or len(self.backlog))

    def _step(self, lives, *, backlog=0, shield_rids=()):
        """The next step of these sequences: a drafted block if all of them decode, else rows of some or all of them.
        shield_rids: requests that must keep their pages meanwhile."""
        if not lives:
            return
        model = self.model
        mode = batch_sched.select_mode(lives, dspark_ready=self._dspark, backlog=backlog,
                                       multi_dspark=self.dspark_multi)
        prev_mode = self._mode
        if prev_mode == batch_sched.MODE_MULTI_DSPARK and mode != prev_mode:
            self._flush_solo()
        self._mode = mode
        if mode == batch_sched.MODE_SOLO_DSPARK:
            if prev_mode == batch_sched.MODE_SOLO_DSPARK_SAMPLED:
                model.discard_drafts()
            req = next(l.key for l in lives if not l.done)
            self._solo_block(req, shield_rids=shield_rids)
            return
        if mode == batch_sched.MODE_SOLO_DSPARK_SAMPLED:
            if self._solo is not None:
                self._flush_solo()
            req = next(l.key for l in lives if not l.done)
            self._solo_sampled_block(req, shield_rids=shield_rids)
            return
        if self._solo is not None:
            self._flush_solo()
        elif prev_mode == batch_sched.MODE_SOLO_DSPARK_SAMPLED:
            model.discard_drafts()
        if mode == batch_sched.MODE_MULTI_DSPARK:
            active_reqs = [l.key for l in lives if not l.done]
            if self._multi_block(active_reqs, shield_rids=shield_rids):
                return
            self._flush_solo()
            self._mode = batch_sched.MODE_BATCH_DECODE
            lives = [l for l in lives if l.key.rid in self.reqs]
        has_prefill = any(not l.done and l.pending > 1 for l in lives)
        pure = has_prefill and self.max_rows > self.micro and not any(l.pending == 1 for l in lives)
        # Small runs can include their final logits. Larger ones leave that
        # token pending so the whole run can use a single status-only Group.
        tail = pure and sum(l.pending for l in lives) > self.micro
        width = self.max_rows if pure else self.micro
        if pure and self._reuse_prefill_plans:
            width, tail = _prefill_width(lives, sum(l.pending for l in lives), model.short_limit)
        runs = batch_sched.compose(lives, width, prefill_only=tail, recorded=self._reuse_prefill_plans)
        if has_prefill and self._reuse_prefill_plans:
            runs, tail = _warm_prefill_runs(runs, tail, model.short_limit)
        self._run_step_runs(runs, shield_rids=shield_rids, prefill_only=tail)

    def _commit(self, req, token):
        done = req.live.commit(token)
        if not done and token in req.stop_ids:
            req.live.stop('stop')
            done = True
        return done

    def _emit_tok(self, req, ids, elapsed, lps, *, proposed=0):
        if self.rank != HEAD:
            return
        fields = dict(id=req.rid, ids=ids, t=round(elapsed, 6), p=proposed)
        if lps is not None:
            fields['lp'] = [[t, round(lp, 6), [[i, round(v, 6)] for i, v in top]] for t, lp, top in lps]
        self._told.append(fields)

    def _tell(self):
        """Write down the tokens of the last step. To do so for eight people takes 0.1 ms, for which rank 0 would wait for the next decision."""
        told, self._told = self._told, []
        for fields in told:
            super().emit('tok', **fields)

    def emit(self, kind, **fields):
        self._tell()
        super().emit(kind, **fields)

    def _retire(self, finished):
        if not finished:
            return
        self._flush_before_prefill()
        slots = self.model.slots
        for req in finished:
            live = req.live
            sl = slots.get(live.seq)
            if sl is None:
                continue  # cancelled before first row, or already swapped
            valid = req.cache_ok and live.finish != 'error' and not live.seq.failed
            safe_len = min(live.fed, len(req.prompt) + max(0, len(live.generated) - 1))
            hw = max(self._slot_hw.get(sl, 0), live.fed)
            if self.paged_kv is not None:
                self._register_radix_blocks(req)
                if not valid or live.finish == 'cancelled' or not safe_len or hw - safe_len > self.prefix_pool.limit:
                    self.paged_kv.free_slot(sl)
                    self._slot_hw.pop(sl, None)
                    continue
            if valid:
                tokens = live.seq.tokens[:safe_len]
                self.prefix_pool.record(sl, tokens, hw=hw)
                if self.kv_offload is not None and self.offload_early:
                    kwargs = {} if self.paged_kv is None else dict(phys_pages=self.paged_kv.pages_of(sl))
                    self.kv_offload.sync_and_offload(self.link, sl, tokens, hw, **kwargs)
        resident = [r.live.seq for r in finished if self.paged_kv is None or r.live.seq in slots]
        if resident:
            self.model.retire(resident)
        now = time.monotonic()
        if self._profile:
            print(f'FREE_POOLS rank={self.rank} pools={self.model.pools()}', file=sys.stderr, flush=True)
        for req in finished:
            self.reqs.pop(req.rid, None)
            self.control.forget(req.rid)
            cached, reason, prop_tot, acc_tot = self._req_meta.pop(req.rid, (0, 'batch', 0, 0))
            self.served += 1
            if req.live.finish == 'error' and self.paged_kv is not None:
                continue  # the nonfatal error was the terminal event
            counters = self._page_stats() if self.paged_kv is not None else {}
            if counters and self.kv_offload is not None:
                counters['kv_offload'] = self.kv_offload.stats()
            if self._profile and self.rank == HEAD:
                import hashlib
                digest = hashlib.sha256(np.asarray(req.live.generated, '<i4').tobytes()).hexdigest()
                print('BLOCK_IDS ' + json.dumps(dict(id=req.rid, digest=digest, chunks_read=self.chunks_read)),
                      file=sys.stderr, flush=True)
            if req.chunks:
                counters = dict(counters, read=dict({k: round(getattr(req, k), 6) for k in ('waited', 'chunks_s', 'others_s', 'copies_s', 'cooled_s')},
                                                    chunks=req.chunks, ms=[round(1e3*(b-a)) for a, b in zip(req.sent, req.sent[1:])]))
            self.emit1('done', id=req.rid, finish=req.live.finish, n=len(req.live.generated), cached=cached,
                       reason=reason, prompt=len(req.prompt), prefill_s=round(req.prefill_s, 6),
                       ttft_s=None if req.ttft is None else round(req.ttft, 6), total_s=round(now - req.started, 6),
                       resident=0, hw=0, proposed=prop_tot, accepted=acc_tot, blocks=req.blocks, **counters)
