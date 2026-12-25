"""Run the primed plans (chunk_prime.prime) over the chunks of a prompt.

Host and devices overlap:
  * the images of layer l+1 come to the cards beside the programs of layer l (chunk_weight_feed.py: layer l+1
    never writes what layer l reads),
  * the experts of a layer are queued behind its front, and what they say of themselves is read after the tail is queued (chunk_experts_host),
  * one host barrier per layer.
"""
import time
import numpy as np
from . import chunk_engram, chunk_log as log, chunk_agree as u, chunk_prime, chunk_experts_host
from ..images import FIRST
from .chunk_layer_four import N, M, SHORTS, DEPTH, LAST
from .chunk_exchange import overdue
from .chunk_expert_products import TOP_K
from ..spec import LAYOUT, MODEL

# The driver runs for every chunk, layer and token: it does not go through the description each time.
NGRAM_RANK = LAYOUT.ngram_rank
NGRAM_LAYERS = MODEL.ngram_layers
BEFORE = MODEL.ngram.order-1  # tokens before its own that a row looks up in the n-gram table
SELECTORS = MODEL.selectors
WAIT = 131      # stage of the ranks (chunk_agree.Words): whether the n-gram rows of the next layer are still on their way
NEWS, LATE = 1, 2       # what a rank says before a layer (chunk_agree.Words): news() has said yes; the n-gram rows of the layer that
                        # follows when the word counts are still on their way

# Rank 0 only: the Engram tables of the next two chunks of the same prompt are
# computed on host threads while this chunk runs (same rows, same reader).
_ahead = {}


def cb_guard():
    """Per-core L1 a prefill program may use once the receive FIFO is reserved: 1,015,808 B."""
    from . import chunk_fifos
    return 1_146_880 - chunk_fifos.SIZE


def plan_rows(fill):
    """The rows for which the plans are made that a chunk takes."""
    return N if fill is None else next((n for n in SHORTS if fill <= n), N)


def short(fill):
    """Whether a chunk takes the plans of the short ones."""
    return plan_rows(fill) < N


def histories(ids, first, rows=N):
    return [ids[max(0, j-BEFORE):j+1] for j in range(first, first+rows)]


class Prefetch(chunk_engram.Prefetch):
    def __init__(self, store, rows):
        super().__init__(store, rows)
        self.rows = rows
        self.next = None        # reads ahead for the chunks that follow


_admitted = {}
# The batch driver can split at a radix boundary and may start well inside
# the prompt. This map holds only offsets for the one prompt that is being read.
_plan = {}


class EmbeddingAhead:
    """One immutable host input per rank. No TT handles on the worker."""

    def __init__(self, reader, rank):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='chunked-input')
        self.reader, self.rows = reader, N//LAYOUT.ranks
        self.start = rank*self.rows
        self.future = self.expected = None

    def _read(self, tokens):
        return [self.reader(list(tokens[i:i+M])) for i in range(0, self.rows, M)]

    def start_next(self, prompt, first, fill):
        if self.future is not None:
            raise RuntimeError('these rows are being read ahead already')
        n = N if fill is None else fill
        if not 0 < n <= N or first+n > len(prompt):
            raise ValueError('invalid lookahead interval')
        end = first+n
        a = min(first+self.start, end)
        real = tuple(prompt[a:min(a+self.rows, end)])
        self.expected = real + (prompt[end-1],)*(self.rows-len(real))
        self.future = self.pool.submit(self._read, self.expected)

    def take(self, ids, first):
        i = first+self.start
        tokens = tuple(ids[i:i+self.rows])
        future,self.future = self.future,None
        if future is None:
            return self._read(tokens)
        if tokens != self.expected:
            raise ValueError('other rows than were read ahead')
        return future.result()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.future = self.expected = None


def _planned_rows(ids, first, fill):
    if fill is None:
        return histories(ids, first)
    end = first + fill
    if not (0 < fill <= N and end <= len(ids)):
        raise ValueError('masked Engram rows outside prompt')
    # Match apply's padding precisely, including the preceding three IDs.
    skip, rows = max(0, first-BEFORE), plan_rows(fill)
    padded = list(ids[skip:end]) + [ids[end-1]] * (rows-fill)
    return histories(padded, first-skip, rows)


def _upcoming(store, key):
    """Fill the two following offsets without duplicating admitted work."""
    for _ in range(2):
        following = _plan.get(key)
        if not following:
            break
        ids, (offset, fill) = following
        key = (key[0], offset)
        if key not in _ahead:
            _ahead[key] = Prefetch(store, _planned_rows(ids, offset, fill))


def plan_prefetch(e, ids, chunks):
    if e.link.rank != NGRAM_RANK or not chunks:
        return
    close_prefetches()
    _plan.update({(id(ids), first): (ids, following)
                  for (first, _), following in zip(chunks, chunks[1:])})
    first, fill = chunks[0]
    key = id(ids), first
    try:
        _admitted[key] = Prefetch(e.device.store, _planned_rows(ids, first, fill))
        _upcoming(e.device.store, key)
    except BaseException:
        close_prefetches()
        raise


def close_prefetches():
    pending = [*_ahead.values(), *_admitted.values()]
    _ahead.clear(); _admitted.clear(); _plan.clear()
    # Signal every task first, so queued reads cannot start while draining.
    for f in pending:
        f.cancel()
    for f in pending:
        f.close()


def engram_tables(e, ids, first, key, live):
    """The n-gram rows of a chunk: read ahead by plan_prefetch, or from now on. key: the prompt before it was padded."""
    rows = histories(ids, first, plan_rows(live))
    k = key, first
    fetch = _admitted.pop(k, None) or _ahead.pop(k, None)
    n = N if live is None else live
    if fetch is not None and fetch.rows[:n] != rows[:n]:
        fetch.close()
        close_prefetches()
        fetch = None
    if fetch is None:
        fetch = Prefetch(e.device.store, rows)
    if k in _plan:
        def advance():
            _upcoming(e.device.store, k)
            _plan.pop(k, None)
        fetch.next = advance
    return fetch


def stage(e, p, fetch, l):
    """The n-gram rows, if layer l adds some. They wait for the programs in the queue, because all these layers have one table."""
    if fetch and l in NGRAM_LAYERS:
        words, st = fetch.get(l)
        for some, t in zip(np.split(words, len(p.table)), p.table) if p.short else ((words, p.table),): chunk_prime.upload(e, p.hold, some, t)
        if l == NGRAM_LAYERS[0] and fetch.next: fetch.next()
        return st


IMAGE = 5       # word of a control row: the row is an image's, and the router takes its bias for those (v41_expert_router_io.cpp)


def controls(chunk, ids, first, *, slot=0, fill=None):
    """Of the rows ids[first:first+4096], or the first `fill` of them. Word 4 stays zero. Each 32-row panel has
    independent causal links."""
    from . import kv_plan, executor
    if fill is not None and not 0 < fill < N:
        raise ValueError('partial chunk fill must be 1..4095')
    context = chunk._e.context
    limit = kv_plan.slot_positions(context)
    if (first < 0 or first % 32 or first + (fill or N) > limit or
            not 0 <= slot < kv_plan.SLOTS):
        raise ValueError('invalid slot or span')
    # A masked chunk may straddle the context boundary. The last legal panel stands in for what is behind it.
    c = executor.panel_controls(np.minimum(np.arange(first, first+N, 32), limit-32), slot)
    if c.shape != (N, 256) or c[:, 4].any():
        raise ValueError('control word 4 must stay 0')
    rows = np.asarray(ids[first:first+(fill or N)])
    c[:len(rows), IMAGE] = rows >= FIRST
    if fill is not None:
        c[fill:, 1] = kv_plan.SLOTS
        c[fill:, 2:4] = 0
        c[fill-1, 3] = 0
    return c


def layer_ms(l, rows):
    """About how long a layer takes with so many rows of a chunk, in ms. The batch driver stops a chunk between two layers for
    the others by these numbers and not by a clock, so that both ranks stop at the same one. Measured on four cards with
    the level standard: 19 to 22 ms with all rows, 35 to 41 for a layer that looks for records. With fewer cards every one computes several
    parts, and reads more experts from host RAM: the sum over the layers is that of whole chunks as measured then, less a tenth."""
    parts = 4//LAYOUT.shards
    if short(rows) and parts == 1:
        return (9 if l in SELECTORS else 7.5)*(1 if rows <= SHORTS[0] else 1.4)
    blocks = parts*-(-rows//512)
    return (8+3.9*blocks if l in SELECTORS else 6+1.8*blocks)*(1.3 if LAYOUT.shards == 2 else 1)


def apply(e, ids, first, chunk, words, *, fill, slot, news=lambda: False):
    """One 4,096-row chunk at a panel boundary.

    fill=None: rows ids[first:first+4096]. fill=k (1..4095): a masked partial
    chunk; only rows ids[first:first+k] are real and only they write state.
    The caller runs the rows after it on the narrow plans, at least the last
    row, which produces the logits.

    A generator. Before every layer it yields what the layer will take (layer_ms), and None as well some layers after `news`, which
    is asked before every layer, has said yes on one of the ranks. words: chunk_agree.Words, for that. Between two layers the caller may
    run steps of other sequences, and whatever else leaves the pages and the rings of this slot alone:
      * the queue of each card keeps the order in which the host submits, on both ranks the same one, so the programs of a
        layer are over before those of a step begin;
      * what a layer leaves for the next one is in buffers of the chunk (H, gates, the normalized rows, the images of its
        weights, the experts that have come to borrowed homes, chunk_expert_fetch.py). A step has others, and it finds the L1 that both
        use (mailboxes, parallel._slab) as at the end of a chunk: a program leaves zeros there, or what the next program of the same
        layer reads;
      * the FIFOs of the links are empty, and nothing else ever uses their place (chunk_fifos);
      * the guard words of the last layer are already on their way to the host (chunk_experts_host.prefetch).

    No drain between layers: layer l+1's front is queued right after layer l's
    tail. Layer l's guard words (read non-blocking in queue order) are checked
    after that, and the chunk drains once at the end.

    The images of a layer wait for no program, so the host keeps their order (chunk_weight_feed.py): it asks for those of layer l+1 when
    layer l-1 is over, which was the last one to read their bank, and queues layer l+1 when they are there. A chunk begins with idle
    cards, even if the one before it was left in the middle."""
    rows = N if fill is None else fill
    plans = chunk.short[plan_rows(fill)] if short(fill) else chunk.cache
    yield layer_ms(0, rows)
    image = controls(chunk, ids, first, slot=slot, fill=fill)
    rank = e.link.rank; end = first+N
    orig = ids
    if fill is not None:
        if first+fill > len(ids): raise ValueError('partial chunk beyond the prompt')
        ids = list(ids[:first+fill])+[ids[first+fill-1]]*(N-fill)
    if end > len(ids): raise ValueError("chunk beyond the prompt")
    e.chunk_fill = fill
    stages = e.device.stages
    setup = time.perf_counter_ns()
    def late(l):
        """Whether layer l adds n-gram rows that are still on their way from the drive. One rank knows."""
        return fetch is not None and l in NGRAM_LAYERS and not fetch.wait(l, 0)
    with words.agree(51):
        fetch = engram_tables(e, ids, first, id(orig), fill) if rank == NGRAM_RANK else None
        if tuple(e.storage.fixed[0]["links.rx"]) != chunk.rx: raise ValueError("stale RX address in retained program")
        hold = []
        for t in chunk.ctrl: chunk_prime.upload(e, hold, image, t)
        ahead = chunk.embedding_ahead
        wait = time.perf_counter_ns()
        inputs = ahead.take(ids, first)
        input_ns = time.perf_counter_ns() - wait
        for x, t, n in zip(inputs, chunk.t, plans[0].mine, strict=True):
            if n: chunk_prime.upload(e, hold, x, t.emb)
        if chunk.next_input is not None:
            ahead.start_next(orig, *chunk.next_input)
        local_ns = time.perf_counter_ns()-setup
    try:
        stage(e, plans[0], fetch, 0)
        for q in chunk.base: q.tt.synchronize_device(q.device)
        hold.clear(); plans[0].hold.clear()
        stages.ask(plans[0])
        log.emit(e, 'chunk', first=first, prime=False, fill=fill, pools=None, ns=time.perf_counter_ns()-setup,
                 input_ns=input_ns, local_ns=local_ns)
        built = time.perf_counter_ns()
        prev = None
        facts, _ = words.both(50, LATE*late(1))     # what counts now of what the ranks have said
        pairs = 0       # of the rows and their experts, on this rank
        away = 0        # ns that the caller has kept for others since the last layer: no part of the times in the log
        def pause(ms):
            nonlocal away
            asked = time.perf_counter_ns()
            yield ms
            away += time.perf_counter_ns()-asked
        def finish(item, next_submit=None):
            nonlocal pairs
            l, p, pending, over, ready, submit, surveyed, ep, queued, staged, b = item
            batches, stats = pending()
            for q, event in zip(chunk.base, over): q.tt.event_synchronize(event)
            done = time.perf_counter_ns()-away
            pairs += sum(card['pairs'] for card in stats)
            p.hold.clear()
            log.emit(e, 'layer_done', n=end, l=l, period_ns=(next_submit or done)-submit, build=submit-b, images=submit-ready, front=surveyed-submit,
                     ep=ep-surveyed, tail=done-ep, stage_next=staged-queued, batches=batches, stats=stats, pools=None)
        for l in range(DEPTH):
            p = plans[l]
            if l:
                if facts and facts & NEWS:
                    yield from pause(None)
                    words.settle()
                yield from pause(layer_ms(l, rows))
            heard = words.say(90+l, NEWS*bool(news()) | LATE*late(l+1+words.LAG))
            if l: facts = heard
            ready = time.perf_counter_ns()
            stages.wait(p)
            submit = time.perf_counter_ns()
            p.front(rows, image).submit()
            if prev is not None: finish(prev, submit-away); prev = None; away = 0
            # Behind the last layer come the images for the first one of the next chunk.
            following = plans[l+1] if l < LAST else chunk.cache[0]
            if (following.layer-l) % 2: stages.ask(following, e.device.fetch)
            if l == LAST: break
            pending, surveyed = chunk_experts_host.admit(e, p, words)
            ep = time.perf_counter_ns()
            p.tail.submit()
            over = chunk_experts_host.prefetch(p)
            # Bound the number of outstanding cross-card operations before
            # the next layer reuses the heavy full-index front's queues.
            if l in SELECTORS and not p.short:
                u.drain(p)
            queued = time.perf_counter_ns()
            if l+1 in NGRAM_LAYERS and (facts is None or facts & LATE):
                while words.both(WAIT, fetch is not None and not fetch.wait(l+1, .02))[0]:
                    yield from pause(None)          # nobody else has to wait for the drive
            st = stage(e, plans[l+1], fetch, l+1)
            if st: log.emit(e, 'engram', l=l+1, **st)
            staged = time.perf_counter_ns()
            prev = (l, p, pending, over, ready, submit, surveyed, ep, queued, staged, built)
            built = time.perf_counter_ns()
        # The last layer has only its windows (chunk_layer_four.Rows) and the seed of the draft.
        seed(p, fill)
        u.drain(p)
        overdue(chunk.base)
        _, pairs = words.both(LAST, n=pairs)
        done = time.perf_counter_ns()
        log.emit(e, 'layer_done', n=end, l=LAST, period_ns=done-submit, build=submit-built, images=submit-ready, front=done-submit, ep=0, tail=0,
                 stage_next=0, batches=[], stats=[], pools=None)
        if pairs != rows*TOP_K*LAST:
            raise ValueError(('dropped pairs', first, rows, pairs))
    finally:
        e.chunk_fill = None
        chunk_experts_host.forget()
        for p in plans.values(): p.hold.clear()
        if fetch: fetch.close()


def seed(p, fill):
    """DSpark seed of the rows that survive in the 160-row draft ring (rank 1)."""
    if p.seed_cmds:
        from .chunk_extras import seed_blocks
        for b in seed_blocks(fill): p.seed_cmds[b].submit()
