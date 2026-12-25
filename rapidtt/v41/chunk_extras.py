"""What some layers do besides attention and experts: the n-gram rows, the draft's features and seed.
Transfer only complete pages; destination offsets are always 8-bank aligned.
"""
from types import SimpleNamespace as NS
from . import weight_stream, parallel, chunk_matrix, chunk_draft_seed, draft_features, draft_fold, engram_gates
from .chunk_matrix import ENGRAM_KV
from .chunk_views import Panel, View, Device, check_programs
from .step_commands import Commands
from .chunk_layer_four import card, CARDS, N, M
from ..spec import HUB, LAYOUT, LEAF, MODEL

NGRAM = MODEL.ngram.width


def move(p,qs,src,dst,buf):
    # buf: outgoing/incoming/relay, one view per local card. Each side
    # already knows which worker will perform the next action.
    if src==dst:return
    rank=qs[0].rank
    (r,i),(s,j)=divmod(src,LAYOUT.cards),divmod(dst,LAYOUT.cards)
    if i!=j and rank==r:p.edges.between(qs[i],qs[j],buf[i],buf[j],'mean')
    if r!=s:p.edges.edge(qs[j],r,buf[j])


def _claim(p, y, middle):
    """Reserve the first MiB of the experts' two dead planes on each card, for buffers at fixed offsets."""
    for a, sizes in zip(p.arena, zip(y, middle), strict=True):
        for i, mib in enumerate(sizes):
            if a.buffers[i].shape[0]*a.buffers[i].buffer_page_size() < mib << 20:
                raise MemoryError(('n-gram scratch', i, mib))
            a.used[i] = mib << 20
        a.peak = max(a.peak, sum(a.used))


def _tilize_256(table, g, chunk256, dst_half):
    view = View(table, 256, NGRAM, g.tt.bfloat16, 2 * NGRAM, chunk256 * 256 * 2 * NGRAM)
    g.op('v41_chunk_tilize', [*[Panel(view, i, 8) for i in range(8)], *[Panel(dst_half, i, 8) for i in range(8)]],
         [NGRAM, 1], work=8 * NGRAM // 32, scratch=4096, dual=True, defines={'CHUNK_PANELS': 8})


def _engram_all(p, key):
    """The projection on all four cards, a quarter of its columns each: two halves of 512 rows per card, two rounds of
    256 rows of every card. All cards add their rows at the same time."""
    dims = (ENGRAM_KV // LAYOUT.shards, NGRAM, 1, weight_stream.LINEAR)
    ptrs = [p.ep[c].dev.pinned[key + parallel.SUFFIX * c][-1] for c in CARDS]
    for half in range(2):
        for a in p.arena:
            a.rewind()
        qs = g, b = [p.make(i, 512, p.arena) for i in CARDS]
        # Explicit non-overlapping Views inside zpf.y (buffers[0]) + scratch=zpf.mid (buffers[1]):
        #   zpf.y[0..50 MiB]  = merged[c] (512 x 25600 u32, pitch 102400)
        #   zpf.y[50..75 MiB] = planes[c] (12800 x 512 u32, pitch 2048 -> 4 shards x 256 rows x 25600 B)
        #   zpf.y[75..81 MiB] = X[c]      (3072 x 1024 bf16, pitch 2048 -> 512 rows)
        #   zpf.mid[0..34.375 MiB] = scatter_duplex scratch
        _claim(p, (81, 81), (35, 35))
        merged = [View(p.arena[c].buffers[0], 512, ENGRAM_KV, qs[c].tt.uint32, 4 * ENGRAM_KV, 0) for c in CARDS]
        planes = [View(p.arena[c].buffers[0], ENGRAM_KV // 2, 512, qs[c].tt.uint32, 2048, 50 << 20) for c in CARDS]
        X = [View(p.arena[c].buffers[0], NGRAM // 2, 1024, qs[c].tt.bfloat16, 2048, 75 << 20) for c in CARDS]

        for sub in range(2):
            for grp in range(LAYOUT.ranks):
                if p.owner:
                    for j in CARDS:
                        idx = 2 * LAYOUT.shard(grp, j) + half
                        _tilize_256(p.table, g, 2 * idx + sub, Panel(X[HUB], j, LAYOUT.cards))
                p.edges.fan(g, b, LAYOUT.ngram_rank, X[HUB], X[LEAF])
                for c, (q, x) in enumerate(zip(qs, X, strict=True)):
                    dst = Panel(planes[c], grp, LAYOUT.ranks)
                    chunk_matrix.dense(q, dims, [Panel(x, j, 16) for j in range(16)],
                                    [Panel(dst, j, 16) for j in range(16)], ptrs[c])
            p.edges.scatter_duplex(qs, planes, [Panel(merged[c], sub, 2) for c in CARDS],
                                   scratch=[p.arena[c].buffers[1] for c in CARDS])

        for c in CARDS:
            q = p.make(c, 512, p.arena)
            q.weights = p.ep[c].weights
            engram_gates.engram(q, Panel(p.t[c].h, half, 2), merged[c])


def _engram_leaves(p, key):
    """The projection on the two leaves, half of its columns each. The leaves swap halves over the direct link between
    them, then the leaf passes on the rows of its hub, and both add their rows."""
    dims = (ENGRAM_KV // LAYOUT.ranks, NGRAM, 1, weight_stream.LINEAR)
    ptr = p.ep[LEAF].dev.pinned[key + parallel.SUFFIX * LEAF][-1]
    for half in range(2):
        for a in p.arena:
            a.rewind()
        qs = g, b = [p.make(i, 512, p.arena) for i in CARDS]
        rank = g.rank
        # Non-overlapping Views in zpf.y / zpf.mid:
        #   c0: zpf.y[0..6]=X0; zpf.mid[0..25]=rx_a0, [25..50]=rx_b0
        #   c1: zpf.y[0..24]=X1[0..3], [24..49]=remote1; zpf.mid[0..25]=part_lo, [25..50]=part_hi
        _claim(p, (56, 99), (50, 50))
        half_pages = ENGRAM_KV // 2     # half of the columns of 512 FP32 rows
        X0 = View(p.arena[0].buffers[0], NGRAM // 2, 1024, g.tt.bfloat16, 2048, 0)
        rx_a0 = View(p.arena[0].buffers[1], half_pages, 512, g.tt.uint32, 2048, 0)
        rx_b0 = View(p.arena[0].buffers[1], half_pages, 512, g.tt.uint32, 2048, 25 << 20)

        X1 = [View(p.arena[1].buffers[0], NGRAM // 2, 1024, b.tt.bfloat16, 2048, (6 * m) << 20) for m in range(LAYOUT.shards)]
        remote1 = View(p.arena[1].buffers[0], half_pages, 512, b.tt.uint32, 2048, 24 << 20)
        part_lo = View(p.arena[1].buffers[1], half_pages, 512, b.tt.uint32, 2048, 0)
        part_hi = View(p.arena[1].buffers[1], half_pages, 512, b.tt.uint32, 2048, 25 << 20)

        # Step 1: Tilize and fan all 4 blocks for this half upfront:
        #   m=0: idx=0+half (r0c0), m=1: idx=4+half (r1c0), m=2: idx=2+half (r0c1), m=3: idx=6+half (r1c1).
        for m, shard in enumerate(LAYOUT.shard(r, c) for c in CARDS for r in range(LAYOUT.ranks)):
            idx = 2 * shard + half
            if p.owner:
                _tilize_256(p.table, g, 2 * idx, Panel(X0, 0, 2))
                _tilize_256(p.table, g, 2 * idx + 1, Panel(X0, 1, 2))
            p.edges.fan(g, b, LAYOUT.ngram_rank, X0, X1[m])

        # Step 2 (Pair 1: r0c0 & r1c0 blocks): c1 dense -> c1<->c1 WIDE[0] duplex -> c1->c0 local -> c0 engram_gates.
        for x_in, dst in ((X1[0], part_lo), (X1[1], part_hi)):
            chunk_matrix.dense(b, dims, [Panel(x_in, j, 16) for j in range(16)],
                            [Panel(dst, j, 16) for j in range(16)], ptr)
        p.edges.duplex(b, part_hi if rank == 0 else part_lo, remote1)
        col0_src = part_lo if rank == 0 else remote1
        col1_src = remote1 if rank == 0 else part_hi
        p.edges.between(b, g, col0_src, rx_a0, 'engram.kv.0')
        p.edges.between(b, g, col1_src, rx_b0, 'engram.kv.1')

        # c0 immediately adds both halves from where they are.
        q0 = p.make(0, 512, p.arena); q0.weights = p.ep[0].weights
        engram_gates.engram(q0, Panel(p.t[0].h, half, 2), rx_a0, kv_b=rx_b0)

        # Step 3 (Pair 2: r0c1 & r1c1 blocks): c1 dense -> c1<->c1 WIDE[0] duplex -> c1 engram_gates (0 local hops!).
        for x_in, dst in ((X1[2], part_lo), (X1[3], part_hi)):
            chunk_matrix.dense(b, dims, [Panel(x_in, j, 16) for j in range(16)],
                            [Panel(dst, j, 16) for j in range(16)], ptr)
        p.edges.duplex(b, part_hi if rank == 0 else part_lo, remote1)
        q1 = p.make(1, 512, p.arena); q1.weights = p.ep[1].weights
        engram_gates.engram(q1, Panel(p.t[1].h, half, 2), col0_src, kv_b=col1_src)


def _engram_short(p, key, stripes):
    """The projection of a short chunk, 512 rows at a time. Every card that holds columns of it sends them to the first card,
    which adds the rows."""
    first = p.mine[HUB] > 0
    cols = 32*max(stripes)
    pages, mib = 512*4*cols//2048, -(-512*4*cols >> 20)         # of the part of a card
    for block in range(p.rows//512):
        for a in p.arena:
            a.rewind()
        qs = g, b = [p.make(i, 512, p.arena) for i in CARDS]
        # zpf.y: X, the card's part of the result, and all parts side by side. zpf.mid: the packets of the others.
        _claim(p, (7+mib+(51 if stripes[0] else 0), 7+mib), ((3 if stripes[0] else 2)*mib, mib))
        X, part = [], []
        for a, q in zip(p.arena, qs, strict=True):
            X.append(View(a.buffers[0], NGRAM//2, 1024, q.tt.bfloat16, 2048, 0))
            part.append(View(a.buffers[0], pages, 512, q.tt.uint32, 2048, 7 << 20) if stripes[card(q)] else None)
        if p.owner:
            for i in CARDS:
                _tilize_256(p.table[block], g, i, Panel(X[HUB], i, 2))
        p.edges.fan(g, b, LAYOUT.ngram_rank, *X)
        for q, x, y in zip(qs, X, part, strict=True):
            if y is not None:
                chunk_matrix.dense(q, (cols, NGRAM, 1, weight_stream.LINEAR), [Panel(x, j, 16) for j in range(16)],
                                [Panel(y, j, 16) for j in range(16)], p.ep[q.card].dev.pinned[key+parallel.SUFFIX*q.card][-1])
        middle = [a.buffers[1] for a in p.arena]
        q = p.make(HUB, 512, p.arena)
        q.weights = p.ep[HUB].weights
        rows = Panel(p.t[HUB].h, block, 2)
        if part[HUB] is None:           # the leaves have a half each, and engram_gates takes the halves from where they are
            halves = p.edges.bring(qs, part, pages, middle)
            if first:
                engram_gates.engram(q, rows, halves[0], kv_b=halves[2])
            continue
        merged = View(p.arena[HUB].buffers[0], 512, ENGRAM_KV, g.tt.uint32, 4*ENGRAM_KV, (7+mib) << 20)
        p.edges.collect(qs, part, merged, middle)
        if first:
            engram_gates.engram(q, rows, merged)


def engram(p):
    """The n-gram rows of the chunk, projected and added to the streams of the cards that own them."""
    key=f'blk.{p.layer}.engram_kv.weight'
    if p.owner:p.table=p.chunk.short_tables[:p.rows//512] if p.short else p.chunk.table
    stripes=parallel.partition(key);part=ENGRAM_KV//32//LAYOUT.shards
    if stripes not in ((part,)*LAYOUT.shards,(0,LAYOUT.cards*part)*LAYOUT.ranks):
        raise ValueError(('no transport for this split of the n-gram projection',stripes))
    if p.short:_engram_short(p,key,stripes)
    elif stripes[0]:_engram_all(p,key)
    else:_engram_leaves(p,key)


def tap(p,e):
    # W2's four-stream BF16 mean is independent of the later projection;
    # move only that mean, not the four 32-bit residuals.
    l=p.layer;qs=p.ep;draft=qs[0].rank==LAYOUT.draft_rank;dst=LAYOUT.shard(LAYOUT.draft_rank,HUB)
    if draft and l not in p.chunk.draft_means:p.chunk.draft_means[l]=qs[HUB].bf16(N,MODEL.hidden)
    n=p.rows if p.short else M          # rows of a card, on so many cards
    size=n*2*MODEL.hidden;bufs=[]
    for q,t in zip(qs,p.t,strict=True):
        dest=q.locals['scratch.y'];bufs.append([View(dest,size//2048,512,q.tt.uint32,2048,i*size) for i in (0,1)])
        if not p.mine[q.card]:continue
        a=p.make(q.card,n)
        draft_fold.fold(a,'Mean',[t.h,t.act])
        q.copy(Panel(t.act,0,M//n),bufs[-1][0])
    for i in range(p.rows//n):
        b=[x[int(card(q)!=i)] for q,x in zip(qs,bufs,strict=True)]
        move(p,qs,i,dst,b)
        if draft:qs[HUB].copy(b[HUB],Panel(p.chunk.draft_means[l],i,N//n))
    if draft and l==MODEL.draft.taps[-1]:seeds(p,e)


def seeds(p,e):
    """The windows of the draft model, from the means of all taps. p.seed_cmds: the programs of each block of 256 rows. They are
    no part of the front: a chunk sends those of seed_blocks()."""
    order,p.order,p.seed_cmds=p.order,[],[]
    for b in range(p.rows//256):
        p.arena[0].rewind();groups=[]
        for i in range(8):
            g=p.make(0,32,p.arena);g.ctrl=Panel(p.chunk.ctrl[0],b*8+i,128)
            f=e.draft.bind(g);f.tt=Device(f.tt);f.panel_views=True;f.panel_shared={};p.arena[0].bind(f);p.queues.append(f)
            for k,x in p.chunk.draft_means.items():f.locals[draft_features.mean_key(k)]=Panel(x,b*8+i,128)
            groups.append(NS(g=g,features=f))
        for k in MODEL.draft.taps:chunk_draft_seed.project(groups,k)
        chunk_draft_seed.finish(groups)
        check_programs(p.order)
        p.seed_cmds.append(Commands(p.ep,p.order[:]))
        p.order.clear()         # the graphs have this list, and it would keep them
    p.order=order


# The ring of the draft model holds absolute positions % 160 and is committed
# chronologically, so only the last 160 real rows of a chunk survive it.
def seed_blocks(fill):
    end=fill or N
    return range(max(0,end-160)//256,(end-1)//256+1)
