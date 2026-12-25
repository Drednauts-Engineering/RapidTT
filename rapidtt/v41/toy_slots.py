"""An Executor without cards that has slots, for tests of several requests.

``ToyMultiExecutor`` subclasses the real ``execution.Executor`` like ``toy.ToyExecutor`` and replaces only
``run``: the real ``reserve`` / ``retire`` assign and free 32 KV slots of 2,048 positions. Each slot owns a
``toy.ToyState`` (160-row window rings, 17-row pair carries, append-only compressed values, 32-key tiles
rebuilt from a 256-key ring), indexed by the row's own position exactly as ``kv_plan.DSAPlan.rows``. A row reads only
its own slot at positions <= its own, as the device does, so stale rows left by an earlier occupant of a reused slot
are never read - and any cross-slot or off-by-one access changes every later output (64-bit hashes of everything a row
reads).

Rows are independent of the other rows of the same step and of the step's width, so "this request in a mixed
concurrent batch" versus "this request alone" is a bit-exact comparison of the scheduler and slot handling.
The limits of ``Executor.run`` are enforced: at most ``micro`` rows in one
group with any mix of causal runs, or up to 32 rows when every sequence has exactly one row.

With ``pool_tokens`` the slots share a pool of pages: compressed values and tiles are where the real page table says.
Then there is also a chunked prefill (``ToyPrefill``), and with it images: their ``ImageRows`` are the real ones, on an
encoder that hashes pixels. A step refuses the rows of images, as the real one has nothing for them.
"""
from __future__ import annotations

import hashlib
import time
from weakref import WeakKeyDictionary

import numpy as np

from ..image_rows import ImageRows
from ..images import FIRST
from ..link import HELLO, IDS
from ..paged_kv import PAGE_TOKENS, PagedKVAllocator
from ..spec import MODEL
from .executor import Executor
from .prefill import MIN_TOKENS, N, PANEL, Prefill
from .toy import Source, ToyState
from .toy_hash import fold, mix


class PagedSource(Source):
    """Its values and tiles are in the pages of all slots."""
    def __init__(self, ratio, table, values, tiles):
        super().__init__(ratio)
        self.table, self.per, self.values, self.tiles = table, PAGE_TOKENS//ratio, values, tiles

    def at(self, records):
        if isinstance(records, slice):
            records = np.arange(records.start, records.stop)
        return self.table[records//self.per]*np.int64(self.per) + records % self.per


class ToyEncoder:
    """Rows of eight BF16 numbers, from a hash of the image."""
    def __init__(self, delay=0.0):
        self.delay = delay

    def rows(self, grid, pixels):
        if pixels.shape != (*grid.size, 3) or pixels.dtype != np.uint8:
            raise ValueError('the pixels do not fill the grid')
        for _ in range(2):
            yield 40                    # ms: the others get a step after each
            time.sleep(self.delay)
        start = np.frombuffer(hashlib.sha256(repr(grid).encode()+pixels.tobytes()).digest(), np.uint64, 1)
        return mix(start+np.arange(2*grid.tokens, dtype=np.uint64)).view(np.uint16).reshape(grid.tokens, 8)

    def close(self):
        pass


def row_inputs(tokens, position, images):
    """What the first layer gets for a position of a text: a number for the embedding, and the tokens before it that its
    n-grams have. images: base -> rows of embeddings."""
    token, before = tokens[position], tokens[max(0, position-3):position]
    if token >= FIRST:
        base = max(b for b in images if b <= token)
        return fold(images[base][token-base], 2), ()
    while any(t >= FIRST for t in before):
        before = before[1:]
    return token, before


class ToyMultiExecutor(Executor):
    @classmethod
    def create(cls, link, *, step_delay=0.0, row_delay=0.0, eos=True, pool_tokens=None, slots=8):
        """pool_tokens: the size of the pool that the slots share, instead of 32 slots with positions of their own."""
        e = cls.__new__(cls)
        e.link, e.slots = link, WeakKeyDictionary()
        e.max_rows, e.slot_count, e.slot_positions, e.short_limit = e.micro, 32, 2048, 2048
        e.failed, e.prefetched, e.input_rows = False, None, 0
        e.prefetch_queue = ()
        e.recorded = e.replays = 0
        e.engram = None
        e.eos = eos
        e.states = {}
        e.step_delay, e.row_delay = step_delay, row_delay
        e.last_ids = []
        e.runs = []              # (rows, slots, positions, full) per step, for tests
        e.ahead = []             # for each step that has begun before run(): whether run() has asked for the same
        if pool_tokens is not None:
            e.slot_count, e.slot_positions = slots, min(MODEL.context, pool_tokens)
            e.paged_kv = PagedKVAllocator(pool_tokens//PAGE_TOKENS, slots)
            e.pages = {}         # layer -> values and tiles of all pages
            e.images, e.image_tokens = ImageRows(ToyEncoder(step_delay)), MODEL.vision.tokens
        return e

    def _state(self, slot):
        if slot not in self.states:
            self.states[slot] = state = ToyState(self.link.rank, eos=self.eos)
            if self.paged_kv is not None:
                table, size = self.paged_kv.page_table_host[slot], self.paged_kv.total_pages*PAGE_TOKENS
                for layer, source in state.sources.items():
                    planes = self.pages.setdefault(layer, np.zeros((2, size//source.ratio), np.uint64))
                    state.sources[layer] = PagedSource(source.ratio, table, *planes)
        return self.states[slot]

    def sync_page_table(self):
        if self.paged_kv is not None:
            self.paged_kv.dirty = False

    def prefetch(self, prompts, start, stop):
        return None

    def agree(self, rows, *facts, news=False):
        """Both ranks are about to do the same. Returns whether one of them has news (chunk_agree.status)."""
        signature = hashlib.sha256(repr(facts).encode()).digest()[:31]
        self.link.send(HELLO, 42, rows, signature+bytes([news]))
        peer = bytes(self.link.recv(HELLO, 42, rows, 32))
        if peer[:31] != signature:
            raise RuntimeError('peer failed staging or sequence identities differ')
        return news or bool(peer[31])

    def layers(self, rows, fed):
        """Run the layers of this rank for rows [(slot, position)] and give what the head reads. fed: their inputs, on the
        rank with the first layers."""
        n = len(rows)
        if self.link.rank == 0:
            hs = [self._state(sl).row(p, *x, 0) for (sl, p), x in zip(rows, fed, strict=True)]
            self.link.send(IDS, 60, 2 * n, np.asarray(hs, np.uint64).view('<i4').tobytes())
            return None
        hs = np.frombuffer(bytes(self.link.recv(IDS, 60, 2 * n, 8 * n)), np.uint64)
        return [self._state(sl).row(p, None, None, int(h)) for (sl, p), h in zip(rows, hs)]

    def run(self, seq, chunks, predict, full=False, *, group=0, tree=None, short=None):
        n = sum(map(len, chunks))
        if n > 32 or (n > self.micro and (not predict or n != len(seq))):
            raise ValueError('oversized causal group')
        if self.failed:
            raise RuntimeError('cannot reuse a failed executor')
        self.failed = True
        link = self.link
        rows, tokens, fed = [], [], []          # (slot, position), its token, its inputs
        for s, chunk in zip(seq, chunks, strict=True):
            s.failed = True
            slot = self.slots[s]
            for token in chunk:
                pos = len(s.tokens)
                if pos >= self.slot_positions or token >= FIRST:
                    raise ValueError('a position beyond the slot, or a row of an image in a step')
                s.tokens.append(int(token))
                rows.append((slot, pos))
                tokens.append(int(token))
                fed.append(row_inputs(s.tokens, pos, None))
        begun, self.begun = self.begun, None
        if ready := bool(begun and predict and not full and begun[0] == (rows, tokens)):
            out = begun[1]
        else:
            self.agree(n, predict, full, rows, tokens)
            out = self.layers(rows, fed)
        if begun:
            self.ahead.append(ready)
        if link.rank == 0:
            *ids, again = np.frombuffer(bytes(link.recv(IDS, 40, n+1, 4 * n + 4)), '<i4')
            ids, logits = np.asarray(ids), None
        else:
            z = np.stack([self._state(sl).logits(h, t) for (sl, _), h, t in zip(rows, out, tokens)]) if predict else None
            ids = z.argmax(axis=-1).astype('<i4') if predict else np.zeros(n, '<i4')
            delay = self.step_delay + self.row_delay * n
            if delay:
                time.sleep(delay)
            again = bool(self.certain and predict and not full and self.certain(ids.tolist()))
            link.send(IDS, 40, n+1, ids.tobytes() + int(again).to_bytes(4, 'little'))
            logits = z if full else None
        self.runs.append((n, [r[0] for r in rows], [r[1] for r in rows], full))
        self.again, self.failed = bool(again), False
        if link.rank and self.again and self.launch_next:
            self.launch_next()
        self.last_ids = ids.tolist() if predict else []
        self.input_rows += n
        link.step += 1
        for s in seq:
            s.failed = False
        self.certain = self.launch_next = None
        if self.again and n == len(seq):        # as Executor._begin_next(): the rows are there before run() asks for them
            rows, tokens = [(self.slots[s], len(s.tokens)) for s in seq], self.last_ids
            fed = [row_inputs([*s.tokens, t], len(s.tokens), None) for s, t in zip(seq, tokens)]
            self.begun = (rows, tokens), self.layers(rows, fed)
        return logits if full else self.last_ids

    def drain(self):
        return 0

    def gauges(self):
        return []

    def close(self):
        pass


class ToyPrefill:
    """The chunked prefill of a toy with pages, as prefill.Prefill. Between two pieces of a chunk its slot is as useless as
    the real one between two layers: some rows of the chunk have written over the windows, the others have not."""
    MIN_TOKENS, rows = MIN_TOKENS, N
    PIECE, MS = 512, 30                 # rows, and what the batch driver is told that they take
    plan_chunks = Prefill.plan_chunks

    def __init__(self, model):
        self.model = model
        self.reading = False
        self.chunks = []                # (slot, first, rows), for tests

    def start(self, prompt, chunks):
        """The real one reads all inputs of the first chunk now."""
        if self.reading:
            raise RuntimeError('one prompt at a time')
        self.reading = True
        first, fill = chunks[0]
        for position in range(first, first+(fill or N)):
            row_inputs(prompt, position, self.model.images.ready)

    def run_chunk(self, prompt, first, fill=None, *, slot=0, following=(), news=lambda: False):
        e, n = self.model, fill or N
        if not self.reading or first % PANEL or not 0 < n <= N or first+n >= len(prompt):
            raise ValueError('invalid chunk')
        for start in range(first, first+n, self.PIECE):
            yield self.MS
            rows = range(start, min(start+self.PIECE, first+n))
            told = e.agree(len(rows), slot, start, prompt[rows.start:rows.stop], news=news())
            e.layers([(slot, p) for p in rows], [row_inputs(prompt, p, e.images.ready) for p in rows] if e.link.rank == 0 else None)
            e.link.step += 1
            if told:
                yield None
        e.input_rows += n
        self.chunks.append((slot, first, n))

    def finish(self):
        self.reading = False

    def close(self):
        pass
