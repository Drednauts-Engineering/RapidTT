"""The vocabulary head on all cards: first the greedy IDs, and then the logits, if somebody needs them.

Every card selects within its own columns first (v41_greedy stage 0 with SAMPLE_OFFSET = its first global column, 128
windows per row). The (score, ID) tables of these windows, one KB for each row and card, travel to the first card of rank
1 (those of a leaf through its hub, as every packet), and one merge over the windows of all cards, in the order of the
vocabulary, gives the IDs. To gather all FP32 logits first, 774 KB from every card for six rows, would take longer than
all of this.

The choice does not depend on the division: poison (non-finite -> UINT32_MAX) wins, then the first maximum in
sign-magnitude order, and of equal ones the lowest ID. The logits are those of parallel.linear.

The Step cuts its trace behind the IDs (execution.Step): what the draft model needs of these rows (before_collect), and the
gather of the logits (parallel._collect), only when somebody asks for them or while the step is recorded, are traces of their
own, behind the message of rank 1 with the IDs.
"""
import sys

import numpy as np

from . import parallel
from ..spec import HUB, LAYOUT, LEAF
from .greedy import VOCAB
from .index import program

PARTS = 128            # v41_greedy windows per card and row (the one-card select's own count)
NAME = 'output.weight'


def geometry(stripes=None):
    """(widths, first columns) of the cards' parts in global vocabulary order r0c0, r0c1, r1c0, r1c1."""
    stripes = parallel.VOCAB_STRIPES if stripes is None else stripes
    widths = [s*32 for s in stripes]
    if len(widths) != LAYOUT.shards or sum(widths) != VOCAB:
        raise ValueError('invalid 4-way vocabulary split')
    return widths, [sum(widths[:i]) for i in range(LAYOUT.shards)]


def _stage0(c, src, table, width, offset, paged):
    """Window maxima of one card's quarter (row-major on a hub, linear wire pages on a leaf) -> its wire table."""
    u32 = c.tt.uint32
    program(c, 'v41_greedy', [src, table], work=c.batch*PARTS,
            buffers={0: (u32, 4096, 2), 16: (u32, 4096, 2), 9: (u32, 64, 2)},
            config={'SAMPLE_WIDTH': width, 'SAMPLE_PARTS': PARTS, 'SAMPLE_CHECK': 0, 'SAMPLE_MERGE': 0,
                    'SAMPLE_OFFSET': offset, 'SAMPLE_PAGED': 1 if paged else 2}, unpack=(0,))


def _merge(g, tables, ids):
    """First maximum over the PARTS windows of every card for each row (tables in ascending vocabulary order) -> [1, b] IDs."""
    u32 = g.tt.uint32
    if len(tables) != LAYOUT.shards or tuple(ids.shape) != (1, g.batch):
        raise ValueError('invalid head-first merge')
    config = {'SAMPLE_WIDTH': VOCAB, 'SAMPLE_PARTS': len(tables)*PARTS, 'SAMPLE_CHECK': 0, 'SAMPLE_MERGE': 1, 'SAMPLE_QUAD': 1}
    if len(tables) != 4:
        config['SAMPLE_TABLES'] = len(tables)
    program(g, 'v41_greedy', [*tables, ids], work=g.batch,
            buffers={0: (u32, 4096, 2), 16: (u32, 4096, 2)}, config=config, unpack=(0,))


def head(group, x, dst, owner):
    """parallel.linear(group, 'output.weight', x, dst, owner) with the IDs first.

    Returns (ids, collect): ids = [1, b] uint32 on the owner hub (None elsewhere); collect() appends the gather of the
    FP32 logits into dst (parallel._collect). Nothing between the two touches a head buffer."""
    g, own, edges = group.g, parallel.cards(group), group.edges
    stripes = parallel.partition(NAME)
    parallel.check(group, NAME)
    if owner != LAYOUT.head_rank:
        raise ValueError('invalid head-first split')
    widths, first = geometry(stripes)
    b = g.batch
    ys = parallel.linear_parts(group, NAME, x, owner)
    # ---- head-first: per-card window tables, relayed to the owner hub, one merge ----
    pages = parallel.wire_pages(b, PARTS*8)
    tables = []
    for c, y in zip(own, ys):
        j = LAYOUT.shard(g.rank, c.card)
        t = c.temp(('hf.table', 0), pages, parallel.PITCH//4)
        _stage0(c, y, t, widths[j], first[j], paged=bool(c.card))
        tables.append(t)
    if g.rank != owner:         # the hub's is on its way before the leaf's comes
        edges.across(g, g.rank, tables[HUB], ('hf.remote', HUB))
    here = tables[:1]           # the hub's table first, then the leaf's: ascending vocabulary order on the owner
    if group.peer is not None:
        here.append(g.temp(('hf.table', 1), pages, parallel.PITCH//4))
        edges.between(group.peer, g, tables[LEAF], here[LEAF], 'hf.table')
    ids = None
    if g.rank == owner:
        remote = [g.temp(('hf.remote', i), pages, parallel.PITCH//4) for i in range(LAYOUT.cards*(LAYOUT.ranks-1))]
        if remote:
            edges.direct.wait(g, *(edges.direct.across(g, 1-owner, t, ('hf.remote', i)) for i, t in enumerate(remote)))
        ids = g.empty(1, b)
        _merge(g, remote+here, ids)
    elif group.peer is not None:
        edges.across(g, g.rank, here[LEAF], ('hf.remote', LEAF))

    def collect():
        if g.rank != owner:
            parallel._collect(group, owner, 'head', [s*128 for s in stripes], ys, dst, cross=edges.logits)
            return
        # Only the other rank's columns (its v41_columns_join: r0c0 + r0c1 rows, unchanged) cross the host link; the parts of
        # this rank stay on their cards and the host joins [pair | r1c0 quarter | r1c1 quarter] in vocabulary order.
        parts, far = [], first[LAYOUT.shard(owner, HUB)]
        if far:
            pair = g.temp('tp.collect.head.pair', parallel.wire_pages(b, far*4), parallel.PITCH//4)
            edges.logits(g, 1-owner, pair)
            parts.append((g, pair, True, 0, far))
        for c, y in zip(own, ys):
            i = LAYOUT.shard(owner, c.card)
            parts.append((c, y, bool(c.card), first[i], widths[i]))
        group.logit_pieces = Pieces(b, parts)
    return ids, collect


class Pieces:
    """Rank 1's FP32 logits of one head-first step as device pieces: (graph, tensor, wire, first column, width).

    wire: rows of `width` FP32 values are contiguous in linear 2 KiB pages (v41_columns_join's pair, a TP4 leaf output);
    otherwise the tensor is row-major [b, width]. join() returns the row-major [b, VOCAB] float32 array."""
    def __init__(self, batch, parts):
        self.batch, self.parts = batch, parts
        self._buf = np.empty((batch, VOCAB), np.float32)
        if sorted(c0 for *_, c0, _ in parts) != [c0 for *_, c0, _ in parts] or \
                sum(n for *_, n in parts) != VOCAB:
            raise ValueError('logit pieces must tile the vocabulary in order')

    def join(self, words):
        """words: one host array per piece (any dtype/shape, the tensor's bytes) -> [b, VOCAB] float32."""
        b = self.batch
        # Most callers sample synchronously. A split verifier, deferred
        # Verify ticket, or external caller may still own the array or a
        # slice of it. Only reuse when self and getrefcount own all refs.
        if sys.getrefcount(self._buf) > 2:
            self._buf = np.empty((b, VOCAB), np.float32)
        out = self._buf
        for (_, _, wire, c0, n), raw in zip(self.parts, words, strict=True):
            flat = np.ascontiguousarray(raw).reshape(-1).view(np.float32)
            if wire:
                out[:, c0:c0+n] = flat[:b*n].reshape(b, n)
            else:
                out[:, c0:c0+n] = flat.reshape(b, n)
        return out

    def read(self):
        """Blocking read of every piece (the capture run and runs without late_logits.Verify)."""
        return self.join([np.asarray(t.cpu().to_numpy()) for _, t, *_ in self.parts])


def read_logits(group):
    """Rank 1's [b, VOCAB] FP32 logits of a group: its pieces when the head ran head-first, else group.logits."""
    pieces = getattr(group, 'logit_pieces', None)
    if pieces is not None:
        return pieces.read()
    return group.logits.cpu().to_numpy()
