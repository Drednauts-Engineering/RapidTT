"""The learned selection of a lookup layer on all four cards: each one projects, rotates and ranks 128 of the 512 queries
of a block.

refresh() sends the key tiles to the three cards that do not own the plane: the whole prefix once per layer, then the
tiles of each block. owner_block() and other_block() bring the selections back to the owner's hub in two rounds.
"""
from . import chunk_index_score, chunk_send
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .chunk_edges import sides
from .chunk_views import Panel, View

ROWS = 512//LAYOUT.parts        # of a 512-row block: the queries of a part, which one card projects and ranks
PARTS = 8*LAYOUT.parts          # of a chunk: 8 blocks, each shared by all cards
OWN = LAYOUT.parts//LAYOUT.shards       # parts of a card


class Wide(View):
    """The key tiles in a buffer of 2 KiB pages, declared with the shape and the page of the plane that they copy."""
    def __init__(self, t, rows, width, dtype, pitch):
        from . import graph
        self.backing, self.shape, self.dtype = graph._backing(t), (rows, width), dtype
        self.addr = t.buffer_address()
        self.pitch = pitch


def _query(chunk, spec, card, k):
    """Rotate this card's four panels (128 rows) of projected queries (independent of key tiles!)."""
    from .compressor import query
    big = chunk.make(card, ROWS)
    big.in_panels = True; big.panel_shared = (chunk.peer if card else chunk.g).locals
    big.ctrl = Panel(chunk.chunk_ctrl[card], LAYOUT.parts*chunk.block+k, PARTS)
    rotated = big.buffer('ranking.rot.dist', ROWS*MODEL.index.heads, MODEL.index.dim, big.tt.uint32)
    query(big, chunk.chunk_qbuf[card], rotated, spec.config, index_start=MODEL.layers[spec.layer].mixer.lookup.ranked_from)
    return rotated


def owner_block(chunk, spec, rank_own):
    """Owner rank: pre-rotate the leaf's queries before the refresh; the hub ranks panels 0-3 (rank_own), the leaf 4-7;
    gather the selections in 2 rounds of equal size (128p) over the 2x2 torus."""
    E, g, p = chunk.edges, chunk.g, chunk.peer
    rot1 = _query(chunk, spec, 1, 1)
    refresh(chunk, spec)
    rank_own()
    score(chunk, spec, 1, 1, rot1)
    # The rows of a block: ranked by the owner's hub, its leaf, the other hub, its leaf.
    b = LAYOUT.shards*chunk.block
    owner, other = g.rank, 1 - g.rank
    own, far = sides(owner)
    tx_l, rx_l = E.local[1, 2048]  # c1 -> c0 (LOCAL[1])
    p_relay = p.temp('ranking.sel.relay', ROWS, MODEL.index.keep)
    # Round 1 (128p): B->A sel1 piped C->A sel2 on A, AND B->A sel1 piped D->B sel3 on B!
    dg = chunk_send.program(g, rx_l, Panel(chunk.chunk_selected[0], b+1, PARTS), own[LEAF], own[HUB], defer=True)
    chunk_send.program(g, E.host[HUB, other], Panel(chunk.chunk_selected[0], b+2, PARTS), far[HUB], own[HUB], pipe=dg)
    dp = chunk_send.program(p, tx_l, Panel(chunk.chunk_selected[1], b+1, PARTS), own[LEAF], own[HUB], defer=True)
    chunk_send.program(p, E.host[LEAF, other], p_relay, far[LEAF], own[LEAF], pipe=dp)
    # Round 2 (128p): B->A sel3!
    E.between(p, g, p_relay, Panel(chunk.chunk_selected[0], b+3, PARTS), 'ranking.sel3')


def other_block(chunk, spec):
    """Other rank: pre-rotate the queries on both cards while the tiles are on their way, score and rank panels 8-11 and
    12-15, send both 128p slices in parallel in round 1."""
    E, g, p = chunk.edges, chunk.g, chunk.peer
    rot0 = _query(chunk, spec, 0, 2)
    rot1 = _query(chunk, spec, 1, 3)
    refresh(chunk, spec)
    score(chunk, spec, 0, 2, rot0)
    score(chunk, spec, 1, 3, rot1)
    b = LAYOUT.shards*chunk.block
    other = g.rank
    far, own = sides(other)
    # Round 1 (128p): C->A sel2 AND D->B sel3 in parallel (both cards DONE after Round 1!)
    chunk_send.program(g, E.host[HUB, other], Panel(chunk.chunk_selected[0], b+2, PARTS), far[HUB], own[HUB])
    chunk_send.program(p, E.host[LEAF, other], Panel(chunk.chunk_selected[1], b+3, PARTS), far[LEAF], own[LEAF])


def refresh(chunk,spec):
    """Stream the prefix once per lookup, then refresh the dirty tiles.
    The receiving plane is private to this layer and survives block rewinds.
    The two source links share one launch. The far hub relays without packing.
    """
    from . import kv_plan
    g,p,E=chunk.g,chunk.peer,chunk.edges
    owner=LAYOUT.layer_rank(spec.source)
    own,far=sides(owner)
    unit=272//MODEL.layers[spec.source].mixer.lookup.ratio  # 2 KiB pages of keys in one page of the pool
    pages=unit*256
    def stream(c,source=False):
        return (chunk.control[c],kv_plan.page_table(g) if source else None,
                unit,chunk.block,kv_plan.TOTAL_PHYS_PAGES)
    def tiles():
        return View(g.cache(f'attn.tiles.{spec.source}',*spec.tiles_shape),pages,512,g.tt.uint32,2048,0)
    leaf=chunk.record_keys[1]
    if LAYOUT.cards==1:         # the leaf is the card of the other host (chunk_layer_few.py)
        q,x,part=(g,tiles(),stream(0,True)) if g else (p,leaf,stream(1))
        chunk_send.program(q,E.host[HUB,owner],x,own[HUB],far[HUB],stream=part)
        return
    tx,rx=E.local[0,2048]
    if g.rank==owner:
        wire=tiles()
        if LAYOUT.ranks==1:
            chunk_send.program(g,tx,wire,own[HUB],own[LEAF],stream=stream(0,True))
            chunk_send.program(p,rx,leaf,own[HUB],own[LEAF],stream=stream(1))
            return
        pipe=chunk_send.program(g,tx,wire,own[HUB],own[LEAF],defer=True,stream=stream(0,True))
        chunk_send.program(g,E.host[HUB,owner],wire,own[HUB],far[HUB],pipe=pipe,stream=stream(0,True))
        chunk_send.program(p,rx,leaf,own[HUB],own[LEAF],stream=stream(1))
    else:
        hub=chunk.record_keys[0]
        chunk_send.program(g,E.host[HUB,owner],hub,own[HUB],far[HUB],stream=stream(0))
        chunk_send.program(g,tx,hub,far[HUB],far[LEAF],stream=stream(0))
        chunk_send.program(p,rx,leaf,far[HUB],far[LEAF],stream=stream(1))


def score(chunk,spec,card,k,rotated):
    """Each card handles 128 queries. Local L20 candidates keep this order
    at all four later subset layers.
    """
    from . import chunk_index_top
    from .index_top import top512
    nominates=spec.layer in MODEL.nominators
    subset=bool(MODEL.layers[spec.layer].mixer.lookup.candidates)
    n=4 if subset else 2
    g=chunk.make(card,ROWS//n)
    parent=chunk.peer if card else chunk.g
    g.panel_shared=parent.locals
    g.in_panels=True
    if k==0:
        packed=g.cache(f'attn.tiles.{spec.source}',*spec.tiles_shape)
    else:
        rep=chunk.record_keys[card]
        packed=Wide(rep,*spec.tiles_shape,g.tt.uint32,1088)
        g.record_pages=chunk.record_pages[card]
    idx=chunk.block*LAYOUT.parts+k
    wt=chunk.chunk_leaf_weights if card else chunk.chunk_head_weights
    for j in range(n):
        g.ctrl=Panel(chunk.chunk_ctrl[card],idx*n+j,PARTS*n)
        weights=Panel(wt,idx*n+j,PARTS*n)
        out=Panel(chunk.chunk_selected[card],idx*n+j,PARTS*n)
        query=Panel(rotated,j,n)
        blocks=Panel(chunk.record_blocks[card],(chunk.block*OWN+k%OWN)*n+j,8*OWN*n) if nominates or subset else None
        if n==2:
            chunk_index_top.windows(g,spec,query,weights,packed,out,blocks)
        else:
            scores=g.temp('attn.subscores',256,2048)
            chunk_index_score.paged(g,query,weights,packed,scores,spec,blocks=blocks)
            top512(g,scores,out,spec.config,'subset',remap=blocks)
