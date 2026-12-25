"""The prefill engine that the batch driver feeds: 4,096 rows of a prompt per chunk, into the pages of its own slot."""
from __future__ import annotations

from contextlib import contextmanager
import gc
import os
import sys
import time

import numpy as np

from . import kv_plan
from ..batch_sched import PANEL
from ..spec import LAYOUT
from .chunk_agree import Words, agree

N, BLOCK = 4096, 512     # rows of a chunk, and of what its programs take at once
MIN_TOKENS = 128        # a chunk of so many rows takes 0.35 s, as long as the four steps that it replaces


def _ensure_planes(storage):
    """Allocate the missing planes before the page table is sent."""
    from .graph import Graph
    replicas = {}
    for rank in range(LAYOUT.ranks):
        replicas |= kv_plan.replica_pages(rank)
    owner = replicas.copy()
    for layer in LAYOUT.layers(storage.rank):
        owner.update(kv_plan.plan(layer, 1).pages())
    for card, shapes in zip(range(LAYOUT.cards), (owner, replicas)):
        if shapes.keys() <= storage.pages[card].keys():
            continue
        g = Graph(storage, card, 1, [])
        try:
            for key, shape in shapes.items():
                g.cache(key, *shape)
        finally:
            g.close()


class Prefill:
    """The chunks of one prompt at a time, for ``BatchDriver``: start(), run_chunk() for each, finish().

    Between two layers of a chunk, and between two chunks, steps of other sequences may run (chunk_run.apply)."""

    MIN_TOKENS, rows = MIN_TOKENS, N
    last_row = None         # chunk_last_row.LastRow: then the last chunk has the last row of the prompt, too

    def __init__(self, model):
        self.model = model
        model.chunk_fill = None        # rows of the masked chunk that runs, None: all
        model.chunk_quiet = os.environ.get('RAPIDTT_CHUNK_TIMES') != '1'
        self.slots, self.slot_ctx = int(model.storage.slots), kv_plan.SLOT_CONTEXT
        if not kv_plan.PAGED_KV or self.slots != kv_plan.SLOTS:
            raise ValueError('chunks need a paged KV pool with the slots of this graph')
        self.chunk = None
        self.words = Words()
        self.pins = []
        self.primed = False
        self._sockets_open = False
        self.chunks_run = 0
        self.tokens_prefilled = 0

    def plan_chunks(self, prompt_len, start, least=MIN_TOKENS):
        """The logits are those of a step with the last token. It computes the whole row, or what a chunk with this row has left out (chunk_last_row):
        the last chunk has it if that takes no other block. All offsets are absolute. No chunk for fewer rows than `least`."""
        if start < 0 or start % PANEL:
            raise ValueError('expected a 32-aligned start')
        hi = min(int(prompt_len) - 1, int(self.model.context))
        if hi - start < least:
            return []
        full, rem = divmod(hi - start, N)
        plan = [(start + i*N, None) for i in range(full)]
        if rem:     # once admitted, finish even a short suffix
            rem += getattr(self, 'last_row', None) is not None and hi == prompt_len-1 < self.model.context and rem % BLOCK > 0
            plan.append((start + full*N, rem if rem < N else None))
        return plan

    @contextmanager
    def _prime_slot(self):
        e, slot = self.model, 0
        pool = e.paged_kv
        if pool.pages_of(slot) or slot in e.slots.values():
            raise RuntimeError('priming the chunks needs an idle slot')
        pool.allocate_for_slot(slot, N)
        try:
            e.sync_page_table()
            yield slot
        finally:
            pool.free_slot(slot)
            e.sync_page_table()
            e.kv_changed()

    def prime(self):
        """Allocate the mailboxes, the sockets and their FIFOs, and prime all 40 layers once, for whole chunks and for short ones."""
        from . import gc_quiet, chunk_router, chunk_heads_pool, parallel, chunk_exchange, chunk_fifos as fifo, chunk_expert_products, chunk_prime, chunk_run
        from .executor import Graph
        from .chunk_edges import local_pairs
        from .chunk_layer_four import Chunk

        e = self.model
        if self.primed:
            return
        t0 = time.monotonic()
        _ensure_planes(e.storage)
        with self._prime_slot() as slot:
            # Reserve persistent multicast mailboxes before L1 headroom measurement / FIFO reservation.
            for c in range(LAYOUT.cards):
                q = Graph(e.storage, c, 32, [])
                try:
                    chunk_expert_products.mailbox(q)
                    parallel._slab(q)
                    chunk_heads_pool.mailbox(q)
                    chunk_router.mailbox(q)
                finally:
                    q.close()
            e.chunk_sockets = fifo.open_sockets(e)
            e.chunk_local = local_pairs(e.device)
            self._sockets_open = True
            self.pins, before_l1 = fifo.reserve(e)
            free = fifo.l1(e)
            if min(free) < chunk_run.cb_guard():
                raise MemoryError(f'no room for the circular buffers of the chunks: free={free} < {chunk_run.cb_guard()}')
            self.words.open(e)
            dummy_ids = [100 + (i % 997) for i in range(N)]
            quiet, e.chunk_quiet = e.chunk_quiet, True
            if LAYOUT.shards < LAYOUT.parts:        # each card computes several
                from . import chunk_layer_few
                from .chunk_last_row import LastRow
                self.chunk = chunk_layer_few.Chunk(e)
                chunk_layer_few.prime(e, dummy_ids, self.chunk, slot, self.words)
                e.chunk_quiet = quiet
                self.last_row = e.last_row = LastRow(e, self.chunk)
                self.last_row.prime(dummy_ids, slot)
            else:
                self.chunk = Chunk(e)
                if self.chunk.lots:
                    self.chunk.lots.chunk(None, ())
                chunk_prime.prime(e, dummy_ids, self.chunk, chunk_run.controls(self.chunk, dummy_ids, 0, slot=slot), self.words)
                e.chunk_quiet = quiet
                with agree(e.link, 53):         # what the last layer found is still there: the streams of all rows
                    if not all(np.isfinite(t.h.cpu().to_numpy().view(np.float32)).all() for t in self.chunk.t):
                        raise ValueError('the rows that primed the prefill are not finite before the last layer')
                chunk_prime.prime_short(e, self.chunk, lambda rows: chunk_run.controls(self.chunk, dummy_ids, 0, slot=slot, fill=rows), self.words)
                if self.chunk.lots:
                    self.chunk.lots.give_back()
            chunk_exchange.overdue(self.chunk.base)
            del e.device.chunk_images
        gc_quiet.install()
        gc_quiet.retired()
        self.primed = True
        print(
            f'rank={e.link.rank} chunk_prefill_primed slots={self.slots} ctx={self.slot_ctx} '
            f'elapsed={time.monotonic() - t0:.2f}s before_l1={before_l1} fifo_l1={free} pools={e.plans._pools()}',
            file=sys.stderr,
            flush=True,
        )

    def start(self, prompt, chunks):
        """These chunks of a prompt come next: read ahead what the host sends for them."""
        from .chunk_run import EmbeddingAhead, plan_prefetch
        a = EmbeddingAhead(self.model.embedding_rows, self.model.link.rank)
        self.chunk.embedding_ahead = a
        self.chunk.next_input = None
        a.start_next(prompt, *chunks[0])
        if self.chunk.lots:
            self.chunk.lots.begin(chunks[0][1])
        try:
            plan_prefetch(self.model, prompt, chunks)
        except Exception:
            pass                        # each chunk reads what is missing

    def run_chunk(self, prompt, first, fill=None, *, slot=0, following=(), news=lambda: False):
        """4,096 rows of the prompt into the pages of a slot, or the last `fill` rows. A generator: before each piece of work
        it yields the ms that this takes, by a table, or None (chunk_run.apply).

        following: the chunks of the prompt after this one."""
        from . import chunk_run
        e = self.model
        if self.last_row:
            self.last_row.forget()
        if self.chunk.lots:
            self.chunk.lots.chunk(fill, following)
        self.chunk.next_input = following[0] if following else None
        yield from chunk_run.apply(e, prompt, int(first), self.chunk, self.words, fill=fill, slot=int(slot), news=news)
        if e.draft is not None:
            e.draft.mark_ring_dirty(slot=int(slot))
        rows = int(N if fill is None else fill)
        if self.last_row and first+rows == len(prompt):
            self.last_row.offer(next((s for s, at in e.slots.items() if at == slot), None), first+rows-1, prompt[-1], rows-1)
        self.chunks_run += 1
        self.tokens_prefilled += rows
        e.input_rows += rows

    def finish(self):
        """The prompt is read, or nobody wants it any more. The cards have to be idle in the second case."""
        self._drop_inputs()
        if self.chunk.lots:
            self.chunk.lots.give_back()

    def _drop_inputs(self):
        from . import chunk_run
        chunk_run.close_prefetches()
        a = self.chunk and self.chunk.embedding_ahead
        if a is not None:
            a.close()
            self.chunk.embedding_ahead = self.chunk.next_input = None

    def close(self):
        """Release the traces, sockets and what is read ahead, before the mesh closes."""
        e = self.model
        try:
            self._drop_inputs()
            from .chunk_engram import close_tables
            close_tables(e.device.store)
        except Exception:
            pass
        if self.last_row:
            self.last_row.close()
            self.last_row = e.last_row = None
        if self.chunk is not None:
            try:
                try:
                    e.device.stages.close()     # before the tensors go to which it copies
                finally:
                    self.chunk.close()
            finally:
                self.chunk = None
        self.words.close()
        self.pins.clear()
        if self._sockets_open:
            for sockets in (e.chunk_local, e.chunk_sockets, getattr(e, 'chunk_duplex', {})):     # reserve() may have failed
                sockets.clear()
            e.chunk_duplex_local = None
            self._sockets_open = False
        self.primed = False
        gc.collect()
