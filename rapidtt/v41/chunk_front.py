"""Row-local front of the layers that read a KV plane without a lookup: each card projects its own 1,024 rows.

The owner's hub sends the packed Q_a + KV weights to all cards. Each card computes both projections for its rows and
prepares the delta packets of their panels, 16 panels per launch. Then the cards gather, so that all of them hold Q_a's
output and the deltas of the 4,096 rows before attention starts. The bytes are those of the hub path.
"""
from types import SimpleNamespace as NS
from . import weight_stream, parallel, chunk_send, chunk_matrix
from .panel import Panel as Base
from .chunk_matrix_shapes import QKV_ROW
from .chunk_views import Panel, View
from .chunk_edges import sides
from .chunk_layer_four import card, gather
from ..spec import HUB, LAYOUT, LEAF, MODEL

QUARTER = 1024*MODEL.hidden*2  # one 1,024-row BF16 X quarter of t.packet (all banks)
W_PAGES = 5008                 # 2 KiB pages per weight image: 626/bank >= 147 x 8,704 B, halves 8-aligned


def eligible(spec):
    """Window-only layers and the learned-lookup layers keep the hub path."""
    return not spec.lookup and bool(spec.capacity)


def gamma_image(layer):
    """Name of the KV-A gamma image every card of an eligible layer needs (chunk_weights.images), or None."""
    from .kv_plan import plan
    if not 0 <= layer < MODEL.depth or not eligible(plan(layer, 32)):
        return None
    return f'blk.{layer}.attn_kv_a_norm.weight'


class Alias(Base):
    """A window on an existing DRAM-interleaved buffer at a given per-bank base."""
    def __init__(self, backing, address, rows, width, dtype, page):
        self.backing, self.dtype, self.shape, self.first = backing, dtype, (rows, width), 0
        self._address, self._page = address, page

    def buffer_address(self):
        return self._address

    def buffer_page_size(self):
        return self._page


def layout(k):
    """(first quarter of the [qa|delta] plane, weight quarter) in card k's X gather plane."""
    free = [j for j in range(LAYOUT.shards) if j != k]
    pair = next(j for j in free if j+1 in free)
    return pair, next(j for j in free if j not in (pair, pair+1))


def pinned(hub, name):
    _, _, _, ptr = hub.dev.pinned[name]
    for w in hub.dev.weights:
        if w.buffer_address() == ptr:
            return w, ptr
    raise ValueError(f'unpinned {name}')


def broadcast(p, prefix, regions):
    """Owner hub -> all: halves over the four edges in two rounds (one direction per edge)."""
    qs, edges = p.ep, p.edges
    rank, o = qs[0].rank, LAYOUT.layer_rank(p.layer)
    own, far = sides(o)
    if rank == o:
        w, ptr = pinned(qs[0], prefix+'attn_q_a.weight')
        src = [Alias(w, ptr, W_PAGES, 512, qs[0].tt.uint32, 2048), regions[1]]
    else:
        src = regions
    def half(t, i):
        return Panel(t, i, 2)
    def pair(q, local, cross):
        # local leg first (LOCAL lanes), cross leg piped on WIDE lanes.
        sock = edges.local[HUB, 2048][q.card]
        desc = chunk_send.program(q, sock, local, LAYOUT.shard(q.rank, HUB), LAYOUT.shard(q.rank, LEAF), defer=True)
        chunk_send.program(q, edges.host[q.card, o], cross, own[q.card], far[q.card], pipe=desc)
    if rank == o:
        pair(qs[0], half(src[0], 1), half(src[0], 0))          # hub: hi -> leaf, lo -> other c0
        chunk_send.program(qs[1], edges.local[HUB, 2048][LEAF], half(src[1], 1), own[HUB], own[LEAF])
    else:
        chunk_send.program(qs[0], edges.host[HUB, o], half(src[0], 0), own[HUB], far[HUB])
    if rank == o:
        pair(qs[0], half(src[0], 0), half(src[0], 1))          # hub: lo -> leaf, hi -> other c0
        pair(qs[1], half(src[1], 0), half(src[1], 1))          # leaf: lo <- hub, hi -> other c1
    else:
        pair(qs[0], half(src[0], 0), half(src[0], 1))          # c0: lo -> c1, hi <- hub
        pair(qs[1], half(src[1], 0), half(src[1], 1))          # c1: lo <- c0, hi <- leaf
    return ptr if rank == o else None


def _project(p, q, b, x, qa, delta, ptr, spec, prefix):
    """Q_a and KV of the 512 rows of block b, and their deltas."""
    from . import attention_inputs
    g = p.make(q.card, 512, p.arena)
    g.ctrl = Panel(p.chunk.ctrl[q.card], b, 8)
    g.in_panels = True
    g.panel_shared = g.locals
    g.weights = q.weights
    merged = g.temp('panels.raw', 512, QKV_ROW)
    chunk_matrix.dense(g, weight_stream.QKV[0], [x], [Panel(qa, i, 16) for i in range(16)], ptr,
                    joined=[Panel(merged, i, 16) for i in range(16)], bits=8, raw_x=True)
    attention_inputs.prepare_batch(g, merged, None, g.temp('panels.unpublished', 160, 512), spec.config, fan=delta,
                              panel_pages=(parallel.delta_layout(spec)[1]+7)//8*8)       # as in chunk_attention.prefix


def start(p, spec, prefix):
    """Build the row-local stage of an eligible follower layer; None keeps the hub path."""
    if not eligible(spec):
        return None
    from .l1_gammas import code
    qs, layer = p.ep, p.layer
    rank, o = qs[0].rank, LAYOUT.layer_rank(layer)
    name = gamma_image(layer)
    for q in qs:
        if not code(q, name) and name not in q.weights:
            raise ValueError(f'missing layer image {name} on card {card(q)}')
        if tuple(p.t[q.card].packet.shape) != (4096*MODEL.hidden//1024, 1024) or p.t[q.card].packet.buffer_page_size() != 2048:
            raise ValueError('unexpected X gather plane')
    if p.short:
        return _short(p, spec, prefix)
    planes, regions = [], []
    for q, t in zip(qs, p.t, strict=True):
        first, wq = layout(card(q))
        planes.append(View(t.packet, 2*QUARTER//2048, 1024, q.tt.bfloat16, 2048, first*QUARTER))
        regions.append(View(t.packet, W_PAGES, 512, q.tt.uint32, 2048, wq*QUARTER))
    hub = broadcast(p, prefix, regions)
    ptrs = [hub if rank == o and not q.card else r.buffer_address() for q, r in zip(qs, regions)]
    def region(c, b, part):
        return Panel(Panel(Panel(planes[c], b//2, LAYOUT.shards), part, 2), b % 2, 2)

    for j in range(2):
        for a in p.arena:a.rewind()
        for q, t in zip(qs, p.t, strict=True):
            b = 2*card(q)+j
            _project(p, q, b, Panel(t.packet, b, 8), region(q.card, b, 0), region(q.card, b, 1), ptrs[q.card], spec, prefix)
    gather(p.edges, qs, planes)
    return NS(qa=lambda b: [region(q.card, b, 0) for q in qs],
              delta=lambda b: [region(q.card, b, 1) for q in qs],
              qb_done=None)


def _short(p, spec, prefix):
    """All rows of a short chunk are on one card. So they go to the weights, not the weights to them."""
    p.to_owner()
    blocks = p.rows//512
    planes = [View(t.packet, 2*QUARTER*blocks//8//2048, 1024, q.tt.bfloat16, 2048, QUARTER) for q, t in zip(p.ep, p.t)]
    q, o = p.ep[HUB], LAYOUT.layer_rank(p.layer)
    def region(c, b, part):
        return Panel(Panel(planes[c], part, 2), b, blocks)
    for b in range(blocks) if q.rank == o else ():
        for a in p.arena:a.rewind()
        _project(p, q, b, Panel(p.t[HUB].packet, b, 8), region(HUB, b, 0), region(HUB, b, 1), pinned(q, prefix+'attn_q_a.weight')[1], spec, prefix)
    p.edges.fan(*p.ep, o, *planes)
    return NS(qa=lambda b: [region(q.card, b, 0) for q in p.ep], delta=lambda b: [region(q.card, b, 1) for q in p.ep], qb_done=None)
