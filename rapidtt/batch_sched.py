"""What the next step of several requests has: rows for the sequences that generate, and pieces of prompts. No device, no link: both ranks compute the same.

One ``Live`` per admitted sequence. Its known tokens are prompt + generated; ``fed`` positions are in the KV. Every
step feeds each live sequence a contiguous run of its next known tokens:

* a decoder (exactly one unfed token: the last generated one, or the final prompt token) gets one row;
* a prefiller (more than one unfed token) gets a chunk of its prompt, as many rows as the step has left.

The prediction of a run's last row is the sequence's next output iff the run feeds every known token ("the run
reaches the end"), so a prompt's final chunk yields the first generated token directly (no extra decode step).

* ``select_mode()`` chooses between ``MODE_SOLO_DSPARK`` (one sequence generates and nobody waits: blocks of one token and
  five proposals), ``MODE_BATCH_DECODE`` (several generate) and ``MODE_MIXED_PD`` (and prompts are read).
* ``draft_width()`` bounds the draft of every sequence by how many run.
* ``SlotPrefixPool`` knows the tokens of the KV slots that nobody uses, and how far each can go back (``REWIND_LIMIT``).
"""
from __future__ import annotations

from .paged_kv import PAGE_TOKENS
from .prefix_cache import REWIND_LIMIT, common_prefix
from .spec import LAYOUT, MODEL, STATE

EOS = MODEL.eos
RANKS = LAYOUT.ranks
GRAIN = STATE.grain
PANEL = 32                      # a chunk of a prompt starts at a multiple of so many rows
MODE_SOLO_DSPARK = 'SOLO_DSPARK'
MODE_SOLO_DSPARK_SAMPLED = 'SOLO_DSPARK_SAMPLED'
MODE_MULTI_DSPARK = 'MULTI_DSPARK'
MODE_MIXED_PD = 'MIXED_PD'
MODE_BATCH_DECODE = 'BATCH_DECODE'


class Live:
    __slots__ = ('key', 'prompt', 'limit', 'seq', 'generated', 'done', 'eos', 'finish')

    def __init__(self, key, prompt, limit, seq, *, eos=True):
        if not prompt or limit < 1:
            raise ValueError('a live sequence needs a prompt and at least one token')
        self.key, self.prompt, self.limit, self.seq = key, list(prompt), int(limit), seq
        self.generated = []
        self.done = False
        self.eos = eos            # EOS ends the sequence (False: ignore_eos)
        self.finish = None

    @property
    def fed(self):
        return len(self.seq.tokens)

    @property
    def known(self):
        return len(self.prompt) + len(self.generated)

    @property
    def pending(self):
        return self.known - self.fed

    def inputs(self, n):
        start, p = self.fed, len(self.prompt)
        if not 1 <= n <= self.pending:
            raise ValueError('run exceeds the known tokens')
        return [self.prompt[i] if i < p else self.generated[i-p] for i in range(start, start+n)]

    def commit(self, token):
        """Append one output; returns True when the sequence finished."""
        self.generated.append(int(token))
        if self.eos and token == EOS:
            self.done, self.finish = True, 'eos'
        elif len(self.generated) >= self.limit:
            self.done, self.finish = True, 'length'
        return self.done

    def stop(self, reason='cancelled'):
        self.done, self.finish = True, reason


def select_mode(lives, *, dspark_ready=False, backlog=0, multi_dspark=False):
    """Select Mode 0 (SOLO_DSPARK), Multi-DSpark, or Mode 1 (BATCH_DECODE / MIXED_PD) deterministically on both ranks."""
    active = [l for l in lives if not l.done]
    if (dspark_ready and not backlog and len(active) == 1 and active[0].pending == 1):
        if getattr(active[0].key, 'sampled', False):
            return MODE_SOLO_DSPARK_SAMPLED
        return MODE_SOLO_DSPARK
    if (dspark_ready and multi_dspark and not backlog and 2 <= len(active) <= 8
            and all(l.pending == 1 for l in active)
            and draft_width(active[0], len(active)) >= 1):
        return MODE_MULTI_DSPARK
    if active and all(l.pending == 1 for l in active):
        return MODE_BATCH_DECODE
    return MODE_MIXED_PD


# Draft tokens for each of so many sequences: eight in all at most. More people have none. A step of several people takes those of them that are most likely right (draft_tree.likely).
WIDTHS = 5, 4, 2, 2, 1, 1
LEAST = 5                           # rows of such a step at least: with fewer it is not quicker
EACH = 4                            # rows of each of two people: this step is recorded for itself, too, and there the index reads the keys of a sequence once for all of its rows


def draft_width(live, active_count):
    """Draft tokens for each of so many sequences."""
    if live.done or live.pending != 1 or not 1 <= active_count <= len(WIDTHS):
        return 0
    return WIDTHS[active_count - 1]


def blocks(lasts, rows, depth):
    """(the rows of a step behind these proposals, Engine.run's group of it): for each sequence its last token and the proposals. Zeros fill it up to LEAST rows, but nobody gets more than
    1+depth."""
    chunks = [[last, *row] for last, row in zip(lasts, rows, strict=True)]
    for chunk in chunks:
        chunk += [0]*min(1+depth-len(chunk), LEAST-sum(map(len, chunks)))
    return chunks, EACH if list(map(len, chunks)) == [EACH, EACH] else 1


def rows_now(waiting, most=8, least=6, seats=0):
    """So many of the prompt rows that wait go in the next run: as many as it takes, but the others have to go in runs of `least` to
    `most` rows, too, and up to `seats` of them where there is room anyway. Fewer have no recorded step and go one by one: behind two
    runs of eight the last five of 21 rows took five steps more, and all who wrote waited in each for a run of one row. Now: 8, 7, 6."""
    def fit(rest):
        return any(least*-(-n//most) <= n for n in range(max(0, rest-seats), rest+1))
    top = min(most, waiting)
    return next((n for n in range(top, least-1, -1) if fit(waiting-n)), top)


def compose(lives, micro=8, *, prefill_only=False, recorded=False):
    """Runs of one tick: [[(live, rows), ...], ...] in execution order. While a prompt waits, a tick has at least
    half a group of its rows. recorded: the only steps are those of five rows or more, six if one sequence has them all, and of one."""
    if micro < 1:
        raise ValueError('invalid group width')
    floor = max(1, micro // 2)
    step = RANKS*micro              # one group in the layers of each rank
    active = [l for l in lives if not l.done]
    decoders = [l for l in active if l.pending == 1]
    prefill = [l for l in active if l.pending > 1]
    if any(l.pending < 1 for l in active):
        raise ValueError('a live sequence has no unfed token')
    runs = []

    def fill(rows, free):
        for l in prefill:
            if free <= 0:
                break
            n = min(l.pending - int(prefill_only), free)
            rows.append((l, n))
            free -= n
        return rows

    seats, waiting = max(0, micro-len(decoders)), sum(l.pending for l in prefill)
    recorded = recorded and bool(decoders) and not prefill_only
    apart = len(decoders) > micro or (prefill and seats < floor)
    if not apart:
        if recorded and prefill:
            seats = rows_now(waiting, seats, max(1, 5-len(decoders)), 1)
        rows = fill([(l, 1) for l in decoders], seats)
        return [rows] if rows else []
    if recorded and seats and (waiting <= seats or waiting < 6):
        return [fill([(l, 1) for l in decoders], seats)]        # too few for a run of their own
    for i in range(0, len(decoders), step):
        runs.append([(l, 1) for l in decoders[i:i+step]])
    if prefill:
        runs.append(fill([], rows_now(waiting, micro, seats=seats) if recorded else micro))
    return runs


def start_of(cached, images):
    """Where a prompt goes on behind a prefix of `cached` positions. images: [(first position, the one behind the last)].

    Steps feed the rows up to the next multiple of 32, where a chunk can start. They have no rows of images, so if there is
    one among those, the chunk starts at the multiple before and computes up to 31 rows again."""
    low = cached - cached % PANEL
    return low if any(first < low+PANEL and cached < stop for first, stop in images) else cached


class SlotPrefixPool:
    """Idle KV-slot prefix reuse tracker (ring-safe rewind bounded by ``REWIND_LIMIT``)."""

    min_reuse = 16              # a shorter prefix is not worth its slot

    def __init__(self, limit=REWIND_LIMIT, *, release=None):
        if not 0 <= limit <= REWIND_LIMIT:
            raise ValueError(f'rewind limit must be in [0, {REWIND_LIMIT}]')
        self.limit = int(limit)
        self.release = release  # paged idle slots own pages even after Executor.retire
        self.entries: dict[int, tuple[list[int], int]] = {}

    def record(self, slot, tokens, hw=None):
        toks = list(tokens)
        mark = len(toks) if hw is None else max(int(hw), len(toks))
        if toks:
            self.entries.pop(int(slot), None)  # insertion order is idle LRU order
            self.entries[int(slot)] = (toks, mark)
        else:
            self.invalidate(slot)

    def invalidate(self, slot):
        if self.take(slot) is not None and self.release is not None:
            self.release(int(slot))

    def clear(self):
        for slot in list(self.entries):
            self.invalidate(slot)

    def match(self, prompt, free_slots, *, is_shared_page=None, start=None):
        """Return ``(slot_or_None, cached_len, reason)`` for the best ring-safe idle slot.

        start: gives the position where the prompt goes on behind so many cached ones, that or an earlier one."""
        target = len(prompt) - 1
        if target < self.min_reuse or not free_slots:
            return None, 0, 'batch'
        best_slot, best_p, best_reason = None, 0, 'batch'
        for slot in sorted(free_slots):
            ent = self.entries.get(int(slot))
            if ent is None:
                continue
            tokens, hw = ent
            p = common_prefix(tokens, prompt[:target])
            # A host restore need not have copied the carries of unfinished records.
            if self.release is not None and p < len(tokens):
                p -= p % GRAIN
            if start is not None:
                p = start(p)
            if is_shared_page is not None and p % PAGE_TOKENS and is_shared_page(p // PAGE_TOKENS):
                p -= p % PAGE_TOKENS
            if p < self.min_reuse or hw - p > self.limit:
                continue
            if p > best_p:
                best_slot, best_p = int(slot), p
                if p == target and p == len(tokens):
                    best_reason = 'slot_hit'
                elif p == len(tokens):
                    best_reason = 'slot_extend'
                else:
                    best_reason = 'slot_rewind'
        return best_slot, best_p, best_reason

    def take(self, slot):
        return self.entries.pop(int(slot), None)


def execute(model, run, *, full=False, prefill_only=False):
    """One ``Engine.run`` for a composed run. Returns (ids, logits, outputs) where outputs lists
    (live, row index) for each run that reached its sequence's end; the caller commits the tokens."""
    seqs = [l.seq for l, _ in run]
    chunks = [l.inputs(n) for l, n in run]
    model.reserve(seqs)
    if prefill_only:
        if full or any(n >= l.pending for l, n in run):
            raise ValueError('pure prefill must leave the logits row')
        model.run(seqs, chunks, False)
        return [], None, []
    result = model.run(seqs, chunks, True, full=full)
    ids = list(model.last_ids)
    if len(ids) != sum(n for _, n in run):
        raise FloatingPointError('missing step predictions')
    outputs, offset = [], 0
    for l, n in run:
        offset += n
        if l.pending == 0:
            outputs.append((l, offset-1))
    return ids, (result if full else None), outputs
