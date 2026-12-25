"""4096-token causal TP, 1024-row residual owners, one whole-expert admission.

Frozen Ob owns disjoint *columns*, not split-K partials. The scatter is a
permutation. No cross-rank FP operation is allowed until the EP tail folds.
"""
from types import SimpleNamespace as NS
import numpy as np
from . import (chunk_weight_feed, executor, chunk_attention, chunk_expert_jobs, chunk_matrix, chunk_send_sparse, chunk_index_products, chunk_router,
               chunk_streams, weight_stream, parallel, chunk_hyper_gates)
from .chunk_views import Panel, View, Device, Scratch, check_programs
from .chunk_matrix_shapes import OB_SLICE, QKV_ROW, RAW_ROW
from .chunk_edges import Edges
from .step_commands import Commands
from .chunk_hyper_streams import collapse
from .chunk_index_keys import QUERY
from .index import program
from .kv_plan import plan
from ..spec import HUB, LAYOUT, LEAF, MODEL

N=4096
M=1024
SHORTS=(512,1024) if LAYOUT.shards==4 else ()       # rows of the chunks that have plans of their own (Rows). chunk_layer_few.py needs none
FEW=dict(zip(SHORTS,(40,64)))       # experts of host RAM that come ahead for a layer of theirs, .155 ms each: chunk_expert_fetch.py
DEPTH=MODEL.depth;LAST=DEPTH-1
# Layers whose tail re-reads their own attn_norm (chunk_streams._rows): the next layer first adds n-gram rows.
# Another owner of the next layer (LAYOUT.ends_run) is no reason here: the rows of a chunk stay on their cards.
TAIL_NORM=tuple(l for l in range(LAST) if MODEL.layers[l+1].ngram)
SELECT_PANELS=16//LAYOUT.shards  # panels of a block that one card projects, scores and ranks (chunk_index_four)
CARDS=range(LAYOUT.cards)  # of this rank
OB_BYTES=4*OB_SLICE[0]  # one card's columns of an FP32 row
QUERY_PAGES=QUERY[0]*QUERY[1]//1024  # packed FP32 Indexer q_b


def card(q):return LAYOUT.shard(q.rank,q.card)


def gather(edges,qs,planes,*,shared=False):
    """All cards get the quarters of `planes`, in two rounds. shared: the next program of the shared expert (run_shared)
    rides along with each."""
    co=[{q.card:q.wf_shared.pop(0) for q in qs} for _ in range(2)] if shared else None
    edges.allgather_duplex(qs,planes,co=co)


def register(q,images,bind):
    # Each host authenticates its own files. Replicate only this layer's
    # prefill inputs; leave the decoder pointer maps and fixed keys intact.
    # Preserve cache metadata between admissions, including the mutable cold slot table.
    key=('supply.stats',q.layer)
    if key not in q.weights:q.weights[key]=q.const(np.zeros((1,16),'I'))
    if not q.card and q.dev.panel_cache and q.dev.panel_slots.get(q.layer):
        from .expert_jobs import _panel_cache
        _panel_cache(q,q.dev.panel_slots[q.layer])
    q.weights=dict(q.weights)
    for key,image in images.items():
        if key not in q.weights:bind(q,key,image)


def shared_image(images):
    """The three matrices of the shared expert as one interleaved upload in pages of 2 KiB. Page j of a matrix (4,608 B) goes to
    bank j%8, as in the matrices of the steps. Gate and Up have 21 pages for each stripe, an odd number.
    """
    keys=['layer.gate','layer.up','layer.down'];blob=np.zeros((10048,512),'I')
    view=blob.reshape(-1,8,512);offset=0;layout={}
    for k in keys:
        image=images[k]
        layout[k]=(image.shape[0],offset)
        # Each bank advances independently. Adjacent images may abut in
        # the middle of a 2 KiB wire page, but all starts are 64-B aligned.
        words=image.nbytes//32
        for i in range(8):
            # view[:,i] isn't contiguous; stage per bank below.
            start=offset//32;end=start+words;lo=start//512;hi=(end+511)//512
            a=view[lo:hi,i].copy();a.ravel()[start-512*lo:end-512*lo]=image[i::8].view('I').ravel()
            view[lo:hi,i]=a
        offset+=image.nbytes
    if offset>blob.nbytes:raise MemoryError('shared staging overflow')
    return blob,layout


def bind_shared(q,images,bind):
    """The image of the shared expert, and in it the three matrices."""
    blob,layout=images['layer.shared'];bind(q,'layer.shared',blob)
    for k,(n,offset) in layout.items():q.weights[k]=View(q.weights['layer.shared'],n,1152,q.tt.uint32,4608,offset)


def run_shared(q,t,halves=2):
    ptr=[q.weights[k].buffer_address() for k in ('layer.gate','layer.up','layer.down')]
    mid=View(q.locals['scratch.mid'],MODEL.moe.shared_inner//32*16,1024,q.tt.bfloat16,2048,0)
    def panels(x,j):return [Panel(x,i+16*j,32) for i in range(16)]
    # gather() launches them in this order (GU0, Down0, GU1, Down1): GU1 overwrites the middle that Down0 reads.
    q.wf_shared=[]
    for j in range(halves):
        y=[Panel(mid,i,16) for i in range(16)]
        q.wf_shared+=[chunk_matrix.dense(q,weight_stream.EXPERT[0],panels(t.req,j),y,ptr[0],up=ptr[1],bits=4,defer=True),
                      chunk_matrix.dense(q,weight_stream.EXPERT[1],y,panels(t.common,j),ptr[2],bits=4,defer=True)]


def _partial_beside(q, ts, rank, owner):
    """Build deferred 100-core (x=0..9, y=0..9) v41_chunk_expert_partial descriptor for co-issue inside _retire_duplex."""
    from .graph import KERNELS, _source, _backing
    tt = q.tt
    f = tt.float32
    work = 256 * 10
    gx, gy = 10, 10
    workers = gx * gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
    params = [t.buffer_address() for t in ts] + [rank]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(workers):
        data[i % gx][i // gx] = [i, workers, work, *params]
        math[i % gx][i // gx] = [(work + workers - 1 - i) // workers]
    defs = [
        ('RAPIDTT_COMBINE_OWNER', str(int(owner))),
        ('RAPIDTT_COMBINE_LANES', '512'),
        ('RAPIDTT_COMBINE_TILES', '4'),
    ]
    def kernel(suffix, cfg, rt, static, side=0):
        path, rev = _source('v41_chunk_expert_partial' + suffix)
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, compile_time_args=static, runtime_args=rt,
            config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)), *defs],
        )
    access = tt.TensorAccessorArgs(_backing(ts[0])).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i == 0 else mode.Default for i in range(64)]
    ks = [kernel('_io', tt.ReaderConfigDescriptor(), data, access, 0),
          kernel('_io', tt.WriterConfigDescriptor(), data, access, 1),
          kernel('_compute', cfg, math, [])]
    cbs = [tt.CBDescriptor(4096 * 8, cores, [tt.CBFormatDescriptor(0, f, 4096)]),
           tt.CBDescriptor(4096 * 2, cores, [tt.CBFormatDescriptor(16, f, 4096)])]
    return list(ts), tt.ProgramDescriptor(kernels=ks, cbs=cbs)


def _retire_duplex(p, xs):
    """The expert results of a whole chunk over the links of both kinds in both directions.

    The whole chunk takes 10 steps and no additional DRAM, and a short one 4 or 6. Each reduction (v41_chunk_expert_partial on 100 cores, x <= 9)
    shares the launch of a wire step. The buffers are planes that the experts have finished with:
      - packets: x.mid[0..1] and x.rotated[0..30 MiB]; the owner's send one step later, so three slots suffice.
      - replies: x.rotated[30..35 MiB] and x.mid behind the packets.
      - sinks (owner, dead after t=7): Panel(t.reply, 2..3, 4), which own_comb(6..7) writes first at t=9..10.
    """
    qs = [x.q for x in xs]; rank = qs[0].rank; owner = p.owner; edges = p.edges
    home = LAYOUT.layer_rank(p.layer)
    pkt_pages = 8 * (1 + 320 * 6)  # 15,368 pages (31,473,664 B; multiple of 8 pages & 512 B)
    pairs = []
    for s0 in range(0, LAYOUT.shards, LAYOUT.cards):
        s1 = s0 + 1
        for c in range(4):
            f0 = NS(i=4 * s0 + c, shard=s0, dst=0, local=Panel(p.t[0].reply, c, 4))
            f1 = NS(i=4 * s1 + c, shard=s1, dst=1, local=Panel(p.t[1].reply, c, 4))
            if 256 * f0.i < p.rows:             # of a short chunk only the first rows of the first card
                pairs.append((f0, f1))
    # Other host's pairs first so remote pairs sit at 0..3 and home pairs at 4..7.
    pairs.sort(key=lambda pr: pr[0].shard // LAYOUT.cards == home)
    k_pairs = len(pairs)

    # The owner's local sparse sends start one step later.
    # Its remote fold still arrives at t=k+2 and is consumed at k+3.
    # Thus k+3 may reuse the local slot at k+4. Three slots suffice.
    # No request input is clobbered on speculative admission failure.
    n_pslots = 3 if owner else 4
    delay = int(owner)
    if owner:
        def slot(c,t,pages,offset):
            return View(t,pages,512,qs[c].tt.uint32,2048,offset*2048)
        pkt=[[slot(c,x.mid,pkt_pages,0),slot(c,x.mid,pkt_pages,pkt_pages),
              slot(c,x.rotated,pkt_pages,0)] for c,x in enumerate(xs)]
        reply=[[slot(c,x.rotated,2560,pkt_pages),slot(c,x.mid,2560,2*pkt_pages)]
               for c,x in enumerate(xs)]
        sink=[[Panel(t.reply,j,4) for j in (2,3)] for t in p.t]
    else:
        # Peer combine k runs one step after send k: two packet slots and two reply slots.
        pkt = [[
            View(xs[c].mid, pkt_pages, 512, qs[c].tt.uint32, 2048, (slot % 2) * pkt_pages * 2048)
            for slot in range(n_pslots)
        ] for c in CARDS]
        reply = [[
            View(xs[c].rotated, 2560, 512, qs[c].tt.uint32, 2048, slot * 2560 * 2048)
            for slot in range(2)
        ] for c in CARDS]
        sink = [[None, None] for _ in CARDS]

    # k_pairs + 2 steps, or until the last frame of the other host's rows is back.
    far = sum(f0.shard // LAYOUT.cards != home for f0, _ in pairs)
    steps = max(k_pairs + 2, far + 4)
    sp_map = {t+delay: t for t in range(k_pairs)}
    fold_map = {t: t - 2 for t in range(2, k_pairs + 2)}
    final_map = {t: t - 4 for t in range(4, far + 4)}
    peer_map = {t: t - 1 for t in range(1, k_pairs + 1)}
    own_map = {t: t - 3 for t in range(3, min(steps, k_pairs + 3))}

    def combine_ts(c, frame, pslot, rslot, sslot):
        x = xs[c]
        out = (frame.local if frame.shard // LAYOUT.cards == rank else sink[c][sslot]) if owner else reply[c][rslot]
        return [Panel(x.route, frame.i, N // 256), Panel(x.index, frame.i, N // 256),
                pkt[c][pslot], x.y] + ([reply[c][rslot]] if owner else []) + [out]

    for t in range(delay,steps):
        sp_k = sp_map.get(t)
        fold_k = fold_map.get(t)
        final_k = final_map.get(t)
        comb_k = own_map.get(t) if owner else peer_map.get(t)
        has_sp = sp_k is not None
        has_fold = fold_k is not None
        has_final = final_k is not None
        has_cross = has_fold or has_final
        has_co_comb = comb_k is not None
        for c in CARDS:
            q, x = qs[c], xs[c]
            co_prog = None
            if has_co_comb:
                ts_c = combine_ts(c, pairs[comb_k][c], comb_k % n_pslots, comb_k % 2, comb_k % 2)
                co_prog = _partial_beside(q, ts_c, rank, owner)
            if has_cross:
                if owner:
                    out_buf = sink[c][final_k % 2] if has_final else reply[c][0]
                    n_out = 2560 if has_final else 0
                    in_buf = reply[c][fold_k % 2] if has_fold else reply[c][0]
                    n_in = 2560 if has_fold else 0
                else:
                    out_buf = reply[c][fold_k % 2] if has_fold else reply[c][0]
                    n_out = 2560 if has_fold else 0
                    in_buf = pairs[final_k][c].local if has_final else reply[c][0]
                    n_in = 2560 if has_final else 0
            if has_sp:
                inv = Panel(x.index, pairs[sp_k][1 - c].i, N // 256)
                if has_cross:
                    sparse = edges.duplex_sparse(q, x.y, inv, pkt[c][sp_k % n_pslots], defer=True)
                    edges.duplex(q, out_buf, in_buf, pages=(n_out, n_in), pipe=sparse, co=co_prog)
                else:
                    edges.duplex_sparse(q, x.y, inv, pkt[c][sp_k % n_pslots], co=co_prog)
            elif has_cross:
                edges.duplex(q, out_buf, in_buf, pages=(n_out, n_in), co=co_prog)
    k = k_pairs - 1
    if owner and k not in own_map.values():
        # The last pair, of the owner's own rows, runs on all 110 cores after its fold has landed.
        for c in CARDS:
            q = qs[c]
            ts_f = combine_ts(c, pairs[k][c], k % n_pslots, k % 2, k % 2)
            f = q.tt.float32
            program(q, 'v41_chunk_expert_partial', ts_f, work=256 * 10, args=(rank,), unpack=(0,),
                    config=dict(RAPIDTT_COMBINE_OWNER=1, RAPIDTT_COMBINE_LANES=512, RAPIDTT_COMBINE_TILES=4),
                    buffers={0: (f, 4096, 8), 16: (f, 4096, 2)})


def retire(p,xs,first,n):
    """One 256-row sparse frame to its column reducer on *each* host.
    The other host sends the sum of its experts, and the owner adds that last.
    The entire FFN result crosses back only for the remote row owners.
    """
    if n==N:
        _retire_duplex(p,xs)
        return
    # A quarter of a chunk: all four frames share one destination column.
    # Sparse[i] and remote FFN[i-2] run on disjoint links; the source column for sparse[i]
    # handles the fold for i-1. A received packet is consumed before its column is
    # overwritten and no edge carries two directions in the same program.
    qs=[x.q for x in xs];rank=qs[0].rank;owner=p.owner;edges=p.edges
    frames=[]
    for b in range(n//1024):
        shard=first//1024+b
        for c in range(4):
            dst=shard%LAYOUT.cards;q=qs[dst];x=xs[dst]
            frames.append(NS(i=4*b+c,shard=shard,dst=dst,q=q,x=x,
                packet=View(x.mid,8*(1+320*6),512,q.tt.uint32,2048,0),
                reply=View(x.rotated,2560,512,q.tt.uint32,2048,0),
                sink=View(x.rotated,2560,512,q.tt.uint32,2048,256*20480),
                local=Panel(p.t[dst].reply,c,4)))
    def combine(a):
        i,q,x=a.i,a.q,a.x
        out=(a.local if a.shard//LAYOUT.cards==rank else a.sink) if owner else a.reply
        ts=[Panel(x.route,i,n//256),Panel(x.index,i,n//256),a.packet,x.y]+([a.reply] if owner else [])+[out]
        f=q.tt.float32
        program(q,'v41_chunk_expert_partial',ts,work=256*10,args=(rank,),unpack=(0,),
                config=dict(RAPIDTT_COMBINE_OWNER=int(owner),RAPIDTT_COMBINE_LANES=512,RAPIDTT_COMBINE_TILES=4),
                buffers={0:(f,4096,8),16:(f,4096,2)})
    # A bubble between sparse publishes lets the fold drain.
    frames=[v for a in frames for v in (a,None)]
    home=LAYOUT.layer_rank(p.layer)
    for a,b,c in zip([*frames,None,None],[None,*frames,None],[None,None,*frames],strict=True):
        legs={}
        if b:legs[b.dst]=(1-home,b.reply)
        if c and c.shard//LAYOUT.cards!=home:
            assert c.dst not in legs
            legs[c.dst]=(home,c.sink if owner else c.local)
        def emit(q,desc,io):
            leg=legs.pop(q.card,None)
            if leg:edges.edge(q,*leg,pipe=(io,desc))
            else:q.append(q.tt.generic_op,io,desc)
        if a:
            src=1-a.dst;peer,q=qs[src],qs[a.dst];xp=xs[src]
            inv=Panel(xp.index,a.i,n//256);tx,rx=edges.local[src,2048]
            for v in qs:v.expert_frame=256
            desc=chunk_send_sparse.program(peer,tx,xp.y,sources=(inv,None),sender_card=src)
            emit(peer,desc,[xp.y,inv,peer.chunk_sparse])
            desc=chunk_send_sparse.program(q,rx,a.packet,sender_card=src)
            emit(q,desc,[a.packet,q.chunk_sparse])
        for dst,leg in legs.items():edges.edge(qs[dst],*leg)
        if not owner and a:combine(a)
        if owner and b:combine(b)


def admission(p,first,n):
    """The experts of all rows of a chunk (0, N), or of a quarter of them. A card always has room for the results of a quarter. Of a whole
    chunk it may have more experts than fit: those have a second pass, whose results go behind the others in Y (chunk_expert_jobs.dispatch).

    Experts of host RAM have come to homes on the hub meanwhile (chunk_expert_fetch.py). Behind the last program that reads them, one asks for those of the
    next layer (`ask`, a part of the way back). A quarter is what is left if there was no room: it reads from host RAM itself."""
    key=first,n
    if key in p.ep_cmd:return p.ep_cmd[key]
    from copy import copy
    from .chunk_expert_products import caps
    whole=n==N;qs=[];xs=[];second=[]
    lots=p.chunk.lots.of_rows(p.rows) if whole and p.chunk.lots else None
    def cut(b):return Panel(b,first//n,N//n)
    for parent,t in zip(p.ep,p.t,strict=True):
        q=copy(parent);q.ops=[];q.batch=n;q.panel_shared={}
        q.experts_later=whole  # EP worker: rowmap written by chunk_experts.fuse_rowmap
        held={k:v for k,v in parent.locals.items() if k in ('scratch.packet','scratch.mid','scratch.y')}
        held['scratch.rotated']=View(parent.locals['scratch.rotated'],n,MODEL.hidden,q.tt.bfloat16,2*MODEL.hidden,0)
        q.ep_buf=p.chunk.ep_buf[q.card].setdefault(n,{})
        q.locals={**held,**q.ep_buf}
        qs.append(q);xs.append(chunk_expert_jobs.Expert(q,cut(t.packet),cut(t.route)))
        if whole and not p.short:
            r=copy(q);r.ops=[];r.order=[];r.experts_later=False
            r.ep_buf=p.chunk.ep_buf[q.card].setdefault('second',{})
            rows,pitch=caps(n)[1],4*MODEL.hidden
            r.locals={**held,**r.ep_buf,'scratch.index':xs[-1].index,
                      'scratch.y':View(held['scratch.y'],rows,MODEL.hidden,q.tt.uint32,pitch,rows*pitch)}
            second.append(chunk_expert_jobs.Expert(r,cut(t.packet),cut(t.route)))
    k=len(p.order);xs[0].assign(False,*(second[:1] or [None]),lots)
    if p.layer in getattr(qs[0].dev,'mirror_layers',()):
        # Send the authoritative c0 mirror bits in row zero to c1.
        src,dst=[Panel(t.route,first//16,N//16) for t in p.t]
        p.edges.between(*qs,src,dst,'route.mirror')
    xs[1].assign(False,*second[1:])
    for x in xs:x.stream()
    for x in second:x.stream(rotate=False)
    back=len(p.order);ask=[]
    if lots and p.layer+1<LAST:
        lots.post(qs[HUB],p.layer+1,0);ask=p.order[back:]
    retire(p,xs,first,n)
    section=p.order[k:];del p.order[k:]
    if {q.card for q,_ in section}!={*CARDS}:raise ValueError(('the experts of a layer without programs',p.layer,first,n))
    later=[(x.q,x.q.order) for x in second]
    for order in section,*(order for _,order in later):check_programs(order)
    # Commands keep the order; graph nodes need only the kernel list after
    # building. Break Graph -> section -> Graph cycles before submission.
    for q in (*qs,*(q for q,_ in later)):
        q.order=[]
        for key2 in ('scratch.index','scratch.jobs','jobs.work','jobs.slots','jobs.addr'):
            if key2 in q.locals:q.ep_buf[key2]=q.locals[key2]
    from .chunk_experts import Split
    cmd=Split(qs,section[:back-k],section[back-k:],later) if whole else Commands(qs,section)
    a=p.ep_cmd[key]=NS(ep=qs,second=[q for q,_ in later],commands=cmd,left=[0]*len(qs),ask=Commands(qs[:1],ask))
    return a


def row_graph(ctrl):
    """The class of the graphs of a chunk. ctrl: its controls on each card."""
    class RowGraph(executor.Graph):
        # Graph would allocate another private ctrl per 32-token panel. Views
        # are already installed by the layer binder before any consumer runs.
        def __init__(g,storage,card,batch,order):
            g.ctrl_view=ctrl[card]
            super().__init__(storage,card,batch,order)
        def empty(g,rows,words):
            if not hasattr(g,'ctrl') and words==256 and rows==g.batch:
                return Panel(g.ctrl_view,0,N//rows)
            return super().empty(rows,words)
    return RowGraph


class Chunk:
    # Initial estimate only. A regular 512-row block with shared IO
    # arguments is about 192 KiB. The planner updates it after each capture.
    BLOCK_BYTES = 224 << 10
    # Persistent across all 40 layers: each owner keeps its own H and gates,
    # and precisely the ordered selector IDs for the current lookup group.
    def __init__(self,e):
        self._e=e
        self._shared_traces=[{},{}]
        self._blk_bytes=[self.BLOCK_BYTES]*2
        self._ep_tail_bytes=[int(0.18*(1<<20))]*2
        self._heavy_scale=[1.0,1.0]
        self.embedding_ahead=self.next_input=None
        self.base=qs=[executor.Graph(e.storage,i,N,[]) for i in CARDS]
        self.ctrl=[q.ctrl if not q.card else q.empty(N,256) for q in qs]
        self.record_meta=[q.empty(64,16) for q in qs]
        self.record_inverse=[q.empty(512,1024) for q in qs]
        self.record_pages=[q.const(np.tile(np.arange(256,dtype='I'),(8,1))) for q in qs]
        self.chunk_leaf_weights=qs[LEAF].empty(N,MODEL.index.heads)
        for q in qs:q.temp('ranking.w.all',N*MODEL.index.heads//512,512)
        # banks: the images of a layer go to that of its parity, on every card. So
        # those of layer l+1 come while layer l still runs (chunk_weight_feed.py).
        self.ep_buf=[{},{}];self.banks=[[{},{}],[{},{}]];self.table=None
        # The Indexer head weights of all 4,096 rows on the hub; chunk_leaf_weights on the leaf.
        self.chunk_head_weights=qs[HUB].empty(N,MODEL.index.heads)
        self.cache={};self.short={n:{} for n in SHORTS}     # plans of the layers, for N rows and for fewer
        self.rx=tuple(e.storage.fixed[0]['links.rx'])
        self.graph=row_graph(self.ctrl)
        from .chunk_expert_fetch import Lots
        self.lots=Lots.of(qs[HUB],SHORTS[-1]+1,FEW)     # None: the programs read what is in host RAM themselves
        self.arena=[Scratch(q,passes=2) for q in qs]
        # The leaf's copy of a lookup layer's packed FP32 q_b (21 MB) lives
        # in the last 20 MiB of the c1 EP Y plane: EP writes Y only after
        # the front, and the front's arena on c1 is capped below it.
        ar=self.arena[LEAF];y=ar.buffers[0];total=y.shape[0]*y.buffer_page_size()
        row=4*MODEL.hidden;keep=total-QUERY_PAGES*4096
        if keep%row or keep<(64<<20):raise MemoryError('EP Y plane too small for the q_b copy')
        ar.buffers[0]=View(y,keep//row,MODEL.hidden,y.dtype,row,0)
        self.leaf_weights=View(y,QUERY_PAGES,1024,y.dtype,4096,keep)
        self.t=[];self.draft_means={}
        # The other host's copy of an owner's packed Indexer q_b lives in a
        # plane that is idle while the owner's lookup layers run: rank 1
        # reuses the L37 DSpark mean plane (written at L37, read at L39;
        # rank 0 owns L2/8/14), rank 0 the Engram table (uploaded for L1
        # and L14; rank 1 owns L20-36). No additional DRAM.
        hub=qs[HUB];tap=MODEL.draft.taps[0]
        if hub.rank==LAYOUT.draft_rank:
            self.draft_means[tap]=hub.bf16(N,MODEL.hidden)
            self.hub_weights=View(self.draft_means[tap],QUERY_PAGES,1024,hub.tt.uint32,4096,0)
        else:
            self.table=hub.empty(N,MODEL.ngram.width//2)
            self.short_tables=[hub.empty(512,MODEL.ngram.width//2) for _ in range(SHORTS[-1]//512)]
            self.hub_weights=View(self.table,QUERY_PAGES,1024,hub.tt.uint32,4096,0)
        # r0's Engram table is dead after L14. During L20..36 the
        # preceding 20 MiB still hold the remote Q projection weight.
        blocks=MODEL.candidates.blocks
        self.record_blocks=[View(self.table,M,blocks,hub.tt.uint32,4*blocks,QUERY_PAGES*4096)
                         if hub.rank==LAYOUT.ngram_rank else hub.empty(M,blocks),qs[LEAF].empty(M,blocks)]
        for q in qs:
            q.temp('route.meta',N//16,512)
            packet=q.bf16(N*MODEL.hidden//1024,1024);middle=q.locals['scratch.mid'];ob=q.empty(N*OB_SLICE[0]//512,512)
            # X contains embedding -> normalized attention input -> normalized
            # FFN input -> Shared output. Normalization never writes back
            # until the same worker has consumed the entire Shared row.
            x=q.empty(M,MODEL.hidden)
            q.chunk_r=q.empty(M,MODEL.index.heads);q.chunk_relay=q.empty(M,MODEL.index.heads)
            t=NS(h=q.empty(M,MODEL.streams_dim),gates_in=q.empty(M,32),gates_out=q.empty(M,32),
                 x=x,sumsq=q.empty(M,64),logits=q.empty(M,32),
                 partials=View(middle,16*chunk_streams.SPLITS,1024,q.tt.uint32,4096,0),common=x,
                 route=q.empty(N,32),packet=packet,req=Panel(packet,card(q),LAYOUT.shards),
                 reply=ob,ob=ob,selection=q.empty(N,MODEL.index.keep),
                 y=View(q.locals['scratch.y'],M,MODEL.hidden,q.tt.uint32,4*MODEL.hidden,2*M*OB_BYTES),
                 act=View(middle,M,MODEL.hidden,q.tt.bfloat16,2*MODEL.hidden,0),
                 emb=x)
            t.chunk_r,t.chunk_relay=q.chunk_r,q.chunk_relay
            self.t.append(t)
        # The plans of short chunks use the same buffers. Only the routes have one for each size: word 13 marks a row that does not exist
        # (v41_expert_router_io.cpp), a plan writes no other rows than its own, and the experts read all.
        nobody=np.zeros((N,32),'I');nobody[:,2*MODEL.moe.top_k+1]=1
        self.short_t={n:[NS(**{**vars(t),'route':q.const(nobody)}) for q,t in zip(qs,self.t,strict=True)] for n in SHORTS}

    def close(self):
        self._e=None
        for plans in (self.cache,*self.short.values()):
            for p in plans.values():p.close()
            plans.clear()
        for c,pool in enumerate(self._shared_traces):
            q=self.base[c]
            for tid in pool.values():
                q.tt.release_trace(q.device,tid)
            pool.clear()
        for q in self.base:q.close()
        self.graph=None


def keep(a,rows,width,dtype,pitch=None):
    """A View in the largest free plane of scratch `a` that survives the per-block rewind."""
    pitch=width*4 if pitch is None else pitch
    size=((rows+7)//8)*8*pitch
    i=max(range(len(a.buffers)),key=lambda j:a.buffers[j].shape[0]*a.buffers[j].buffer_page_size()-a.used[j])
    buf=a.buffers[i]
    if a.used[i]+size>buf.shape[0]*buf.buffer_page_size():raise MemoryError(('double-buffered parity scratch',size,a.used))
    v=View(buf,rows,width,dtype,pitch,a.used[i]);a.used[i]+=size;a.peak=max(a.peak,sum(a.used))
    return v


class Rows:
    """The programs of a layer for a chunk of up to `rows` rows: all of them, or one of SHORTS.

    The rows of a short chunk are the first ones of the first card. Every card does its part of the projections, of attention
    and of the experts, but only the first one has something to do between them. Nobody else gets the weights for that, and
    only rows that exist cross the links.

    The last layer leaves its windows and the seed of the draft (chunk_extras.tap), and that is all that anybody reads of it: the
    logits are those of a step behind the chunk. So it has no attention and no experts, not even when the plans are primed."""
    experts=None        # chunk_experts_few.Experts, on one host
    def __init__(self,e,images,layer,chunk,rows=N):
        self.chunk=chunk
        self.rows,self.short=rows,rows<N
        self.mine=[max(0,min(M,rows-M*LAYOUT.shard(e.storage.rank,c))) for c in CARDS]     # rows of the chunk on each card
        self.order=[];self.hold=[];self.queues=[];self.groups=[];self.layer=layer
        self.seed_cmds=self.front_traces=None
        # attends: (block, the first program of chunk_records.attend, its others, those of chunk_heads_pool.direct, v41_chunk_rope_32 for all but the first), of both cards
        self.attends=[];self.ob_tail={}
        # The owner also starts the FP32 sum of the expert results: its own experts, the other rank's sum, the shared expert.
        rank=e.storage.rank;self.owner=owner=rank==LAYOUT.layer_rank(layer)
        self.edges=edges=Edges(e);prefix=f'blk.{layer}.'
        def make(card,b,arena=None):
            q=self.chunk.graph(e.storage,card,b,self.order);q.layer=layer
            q.chunk_paged=True
            q.tt=Device(q.tt);q.panel_views=True;q.panel_shared={}
            if arena:arena[card].bind(q)
            self.queues.append(q);return q
        self.ep=qs=[make(c,N) for c in CARDS]
        self.arena=arena=chunk.arena
        self.t=chunk.short_t[rows] if self.short else chunk.t
        self.upload=[[] for _ in CARDS];self.ep_cmd={}    # upload: (image, tensor) for each card
        # late: it is one of the next layer's, for what the tail does last.
        def bind(q,key,image,late=False):
            slot=(late,'ranking.proj' if isinstance(key,tuple) and key[0]=='ranking.proj' else str(key).replace(f'blk.{layer+late}.','blk.'))
            bank=self.chunk.banks[layer%2][q.card]
            if slot not in bank:bank[slot]=q.empty(*image.shape)
            q.weights[key]=bank[slot]
            self.upload[q.card].append((image,bank[slot]))
        from . import chunk_extras, chunk_front
        # Rows with which a card goes on behind the projections. Who has some gets the weights for that.
        own=self.mine if layer<LAST else [0]*LAYOUT.cards
        for q,parent in zip(qs,chunk.base,strict=True):
            q.locals.update(parent.locals)
            register(q,{k:v for k,v in images.items() if k!='layer.shared' and (own[q.card] or k==chunk_front.gamma_image(layer))},bind)
            if own[q.card]:bind_shared(q,images,bind)
        self.make=make
        if MODEL.layers[layer].ngram:chunk_extras.engram(self)
        if layer in MODEL.draft.taps:chunk_extras.tap(self,e)
        for q,t,n in zip(qs,self.t,self.mine,strict=True):
            if not n:continue
            if not layer:q.op('v41_hyper_begin',[t.emb,t.h,t.gates_in],work=n*MODEL.streams_dim//256,scratch=256)
            if layer and layer-1 not in TAIL_NORM:continue  # the tail before made this layer's input
            for j in range(n//256):
                a=make(q.card,256);a.weights=q.weights
                c=NS(g=a,h=Panel(t.h,j,4),gates=Panel(t.gates_in,j,4),x=Panel(t.x,j,4),activation=Panel(t.act,j,4))
                collapse(c,prefix+'attn_norm.weight')
                chunk_hyper_gates.mixes(a,c.h,prefix+'hc_attn_',c.gates)
            parallel.copy(q,t.act,t.req,width=2*MODEL.hidden,count=n*2*MODEL.hidden)
        spec=plan(layer,32);look=MODEL.layers[layer].mixer.lookup
        if spec.lookup:chunk_index_products.weights(self,spec)
        # wire: follower layers project Q_a+KV and publish deltas row-locally.
        self.wf=chunk_front.start(self,spec,prefix)
        blocks=[]  # [start, end) of each 512-row block's front programs in self.order
        if layer==LAST:
            for block in range(rows//512):
                b0=len(self.order)
                for a in arena:a.rewind()
                for c,delta in zip(CARDS,self.wf.delta(block),strict=True):
                    chunk_attention.commit(make(c,512,arena),spec,Panel(chunk.ctrl[c],block,8),delta,16)
                blocks.append((b0,len(self.order)))
            self.boundary=len(self.order)
            self.seal(blocks)
            return
        if not self.wf:self.to_owner()
        ob=[q.dev.pinned[parallel.entry(prefix+'attn_output_b.weight',q.card)][-1] for q in qs]
        # Q_b's per-block output (chunk_raw; chunk_merged on c0) is double-buffered by block
        # parity below the per-block scratch, so block b+1's Q_b can be written while
        # block b's O_a and O_b buffers are still live. So is O_a of the four cards:
        # block b's O_b rides with the exchange of O_a(b+1).
        if spec.lookup:
            from copy import copy
            # Only the owning hub needs ag.attention after the gather.
            # Bind a layer-local allocator to the remote cards so the
            # request packet is returned before FFN routing on every path.
            self.arena=arena=[copy(a) for a in arena]
            keys=[None,None]
            for c,a in enumerate(arena):
                a.buffers=list(a.buffers)
                if c or not owner:
                    a.rewind()
                    keys[c]=keep(a,spec.capacity*136//2048,512,qs[c].tt.uint32)
                else:a.rewind()
            slab=[keep(arena[c],65536,512,qs[c].tt.bfloat16,pitch=1024) for c in CARDS]
        else:
            for a in arena:a.rewind()
        if spec.capacity:
            # Q_b(b+1) is first issued at the exchange of O_a, after the final rotate of
            # block b. Its previous parity buffer is dead throughout attention.
            qb=[[keep(arena[c],512,RAW_ROW if c or self.wf or not owner else QKV_ROW,qs[c].tt.uint32)]*2 for c in CARDS]
            if not spec.lookup:slab=[keep(arena[c],65536,512,qs[c].tt.bfloat16,pitch=1024) for c in CARDS]
        else:
            qb=[[keep(arena[c],512,RAW_ROW if c else QKV_ROW,qs[c].tt.uint32) for _ in range(2)] for c in CARDS]
        oa=[[keep(arena[c],LAYOUT.shards*512*weight_stream.OA_SLICE[0]//1024,1024,qs[c].tt.bfloat16,pitch=2048) for _ in range(2)]
            for c in CARDS]
        if spec.lookup:
            for c,a in enumerate(arena):
                if c or not owner:
                    a.buffers.append(self.t[c].packet)
                    a.used.append(40<<20)
        base=[list(a.used) for a in arena]
        ob_state=NS(pending=None,cross=None)
        for block in range(rows//512):
            b0=len(self.order);last=block==rows//512-1
            for a,bs in zip(arena,base):a.used=list(bs)
            g,p=[make(c,512,arena) for c in CARDS]
            chunk=NS(g=g,peer=p,edges=edges,owner=owner,ob=ob,block=block,last=last,chunk_qb=[qb[c][block%2] for c in CARDS],
                     chunk_qb_next=None if last else [qb[c][(block+1)%2] for c in CARDS],
                     chunk_oa=[oa[c][block%2] for c in CARDS],
                     ob_state=ob_state,ob_tail=self.ob_tail,attends=self.attends,
                     control=[Panel(x,block,8) for x in self.chunk.ctrl],wf=self.wf,
                     ob_out=[Panel(t.ob,block,8) for t in self.t])  # wire: O_b writes its block of t.ob directly
            if spec.lookup:
                for c,q in enumerate((g,p)):
                    if c or not owner:
                        q.locals['attn.scores']=View(self.t[c].packet,4096,2048,q.tt.uint32,8192,0)
            if spec.capacity:
                chunk.block_records=[(slab[c],Panel(self.chunk.record_meta[c],block,8),Panel(self.chunk.record_inverse[c],block,8),
                            Panel(self.t[c].selection,block,8)) for c in CARDS]
            if spec.lookup:
                chunk.make=lambda c,b,arena=arena:make(c,b,arena)
                chunk.chunk_head_weights=self.chunk.chunk_head_weights;chunk.chunk_leaf_weights=self.chunk.chunk_leaf_weights
                if owner:
                    chunk.chunk_ranking=NS(panels=SELECT_PANELS,rotated=g.buffer('ranking.rot.block',512*look.heads,look.dim,g.tt.uint32),
                                       weights=self.chunk.chunk_head_weights,selection=self.t[HUB].selection,ctrl=self.chunk.ctrl[HUB])
                chunk.chunk_shares=tp2=NS(w=self.chunk.leaf_weights,w0=self.chunk.hub_weights)
                chunk.chunk_ctrl=self.chunk.ctrl;chunk.chunk_selected=[t.selection for t in self.t]
                chunk.record_keys=keys
                chunk.record_pages=self.chunk.record_pages
                chunk.record_blocks=self.chunk.record_blocks
                chunk.record_arena=arena
                if owner:
                    tp2.qr=g.buffer('ranking.qr.block',512,QUERY[1],g.tt.uint32)
                    tp2.query=g.buffer('ranking.q.block',512,QUERY[0],g.tt.uint32)
                if not block:
                    # Its hub has the packed matrix of the queries (20 MiB). Pages of 2 KB, as the links take them, are the same places of the GDDR.
                    w=chunk_index_products.packed(g,prefix+'indexer.attn_q_b.weight') if owner else tp2.w0
                    edges.fan(g,p,LAYOUT.layer_rank(layer),*(View(t,2*QUERY_PAGES,512,t.dtype,2048,0) for t in (w,tp2.w)))
            panels=[]
            if owner and not self.wf:
                chunk.activation=g.buffer('bf',512,MODEL.hidden,g.tt.bfloat16)
                parallel.copy(g,Panel(self.t[HUB].packet,block,8),chunk.activation,width=2*MODEL.hidden)
            for j in range(16):
                u,v=[make(c,32,arena) for c in CARDS]
                u.ctrl,v.ctrl=[Panel(x,16*block+j,128) for x in self.chunk.ctrl]
                if spec.lookup and owner:
                    u.locals['attn.qr']=Panel(tp2.qr,j,16)
                    u.locals['attn.query']=Panel(tp2.query,j,16)
                    u.locals['attn.weights']=Panel(self.chunk.chunk_head_weights,16*block+j,128)
                    u.locals['dsa.rotated']=Panel(chunk.chunk_ranking.rotated,j,16)
                for t,large in zip((u,v),(g,p),strict=True):
                    t.in_panels=True;t.panel_shared=large.locals
                    if spec.capacity:
                        t.locals['attn.selected']=Panel(self.t[t.card].selection,block*16+j,128)
                a=NS(g=u,peer=v,edges=edges,owner=owner,chunk_panel_number=j,chunk_qr=None,
                     activation=Panel(chunk.activation,j,16) if owner and not self.wf else None)
                if owner and spec.lookup and j<SELECT_PANELS and (layer in MODEL.nominators or look.candidates):
                    a.l20_blocks=Panel(self.chunk.record_blocks[HUB],block*SELECT_PANELS+j,M//32)
                panels.append(a)
            self.groups.extend(panels)
            chunk_attention.layer(panels,chunk,prefix)
            blocks.append((b0,len(self.order)))
            if spec.lookup:
                for a,original in zip(arena,self.chunk.arena):
                    original.peak=max(a.peak,original.peak)
        # Front-only eager startup fences. Store offsets into the actual
        # order so co-issued and standalone programs are both covered.
        cuts = [len(self.order)]
        if self.short:edges.collect(qs,[Panel(t.ob,0,N//rows) for t in self.t],Panel(self.t[HUB].y,0,M//rows))
        else:edges.scatter_duplex(qs,[t.ob for t in self.t],[t.y for t in self.t])
        met=[q.locals['route.meta'] for q in qs]
        for q,t,n,metadata in zip(qs,self.t,self.mine,met,strict=True):
            if not n:continue
            for j in range(n//512):chunk_streams.postattn(q,t,j*512,prefix,t.h)
            mid=q.locals['scratch.mid'];local=Panel(t.route,card(q),LAYOUT.shards)
            chunk_router.route(q,t.x,local,View(mid,M,MODEL.moe.experts,q.tt.uint32,4*MODEL.moe.experts,8<<20),
                            t.req)
            q.copy(local,Panel(metadata,card(q),LAYOUT.shards))
            run_shared(q,t,n//512)
        cuts.append(len(self.order))
        if self.short:
            co=[*(qs[HUB].wf_shared if self.mine[HUB] else ()),None,None,None][:4]
            edges.fan(*qs,0,*(Panel(t.packet,0,N//rows) for t in self.t),co=co[:2])
            cuts.append(len(self.order))
            edges.fan(*qs,0,*(Panel(x,0,N//rows) for x in met),co=co[2:])
        else:
            gather(edges,qs,[t.packet for t in self.t],shared=True)
            cuts.append(len(self.order))
            gather(edges,qs,met,shared=True)
        for q,t,buf in zip(qs,self.t,met,strict=True):
            if not self.short:q.copy(buf,t.route)
            elif not self.mine[q.card]:q.copy(Panel(buf,0,N//rows),Panel(t.route,0,N//rows))
        self.boundary=len(self.order)
        for q,t,n in zip(qs,self.t,self.mine,strict=True):
            if not n:continue
            t.gates_in,t.gates_out=t.gates_out,t.gates_in
            ep=dict(y=t.common,reply=t.reply)
            if layer in TAIL_NORM:
                # Engram consumes H+gates before next attention.
                for j in range(n//512):
                    chunk_streams._rows(q,t,j*512,q.input(prefix+'attn_norm.weight'),ep=ep)
            else:
                # Collapse, normalize and generate next gates directly from
                # the current update. Write BF16 into our live gather slot:
                # HC partials subsequently reuse the old act scratch.
                nxt=f'blk.{layer+1}.';images=e.device.chunk_images[layer+1]
                for key in (nxt+'attn_norm.weight',nxt+'hc_attn_scale.weight',nxt+'hc_attn_base.weight',
                            ('vec_mfpu',nxt+'hc_attn_fn.weight')):
                    if key not in q.weights:bind(q,key,images[key],True)
                nt=NS(**vars(t));nt.act=t.req
                for j in range(n//512):chunk_streams.postffn(q,nt,ep,j*512,nxt)
                t.gates_in,t.gates_out=t.gates_out,t.gates_in
        self.seal(blocks,cuts)

    def seal(self,blocks,cuts=()):
        """All programs are there. cuts: before which of them the cards wait for each other the first time (chunk_prime._prime_front)."""
        qs=self.ep
        check_programs(self.order)
        for tail in self.ob_tail.values():check_programs(tail)
        self.prime_cuts = tuple(cuts)
        if len(blocks)!=self.rows//512 or any(a[1]!=b[0] for a,b in zip(blocks,blocks[1:])) or blocks[-1][1]>self.boundary:
            raise ValueError(('front blocks are not contiguous',blocks,self.boundary))
        self.blocks=blocks;self.masked_cmds={};self.all=self.posts=None
        self.commands=Commands(qs,self.order[:self.boundary]);self.tail=Commands(qs,self.order[self.boundary:])
        self.lots=[chunk_weight_feed.lot(some) for some in self.upload]

    def to_owner(self):
        """The normalized rows of the chunk to the hub that projects them. All cards get those of a whole chunk."""
        if not self.short:gather(self.edges,self.ep,[t.packet for t in self.t])
        elif LAYOUT.layer_rank(self.layer):self.edges.edge(self.ep[HUB],0,Panel(self.t[HUB].packet,0,N//self.rows))

    def usual(self):
        """TT-NN has all programs of the layer now. From here on a front has only the slab's way to the records (chunk_records.ways), but in the chunks
        that need another one: those of the first rows of a text, and of rows behind very many. self.order stays the list that the graphs
        append to (admission)."""
        self.all=list(self.order),self.blocks,self.boundary
        idle={(id(g),i) for _,_,*others in self.attends for some in others for g,i in some}
        at=[0]                                  # of every program of the front, and of its end
        for g,i in self.order:at.append(at[-1]+((id(g),i) not in idle))
        self.order[:]=[(g,i) for g,i in self.order if (id(g),i) not in idle]
        self.blocks=[(at[a],at[b]) for a,b in self.blocks];self.boundary=at[self.boundary]
        self.commands=Commands(self.ep,self.order[:self.boundary])

    def front(self,rows,ctrl):
        """What a chunk of so many rows runs of this layer before the experts, without the trailing 512-row blocks that
        hold none of them. Every card skips the same blocks, so every skipped send loses its receive too (rows gate).
        ctrl: the controls of the chunk (chunk_run.controls)."""
        live=-(-rows//512)
        if not 1<=live<=len(self.blocks):raise ValueError('the front of no row, or of more than the plan has')
        ways=()
        if self.attends:
            from .chunk_records import ways as of
            ways=of(ctrl[:512*live],MODEL.layers[self.layer].mixer.lookup.ratio) if self.all else ((True,)*3,)*live
            ways=tuple((*way,any(way[1:])) for way in ways)
            if self.all and all(way==(True,False,False,False) for way in ways):ways=()
        if live==len(self.blocks) and (not ways or not self.all):return self.commands
        cmd=self.masked_cmds.get((live,ways))
        if cmd is None:
            order,blocks,boundary=self.all if ways and self.all else (self.order,self.blocks,self.boundary)
            a,b=blocks[live-1][1],blocks[-1][1]
            idle={(id(g),i) for block,*each in self.attends if ways and block<live
                  for some,need in zip(each,ways[block]) if not need for g,i in some}
            begin=[(g,i) for g,i in order[:a] if (id(g),i) not in idle]+self.ob_tail.get(live-1,[])
            cmd=self.masked_cmds[live,ways]=Commands(self.ep,begin+order[b:boundary])
            if self.front_traces and not ways:
                from .chunk_prime import masked_prefix
                masked_prefix(self, cmd, a)
            elif self.posts:                    # the end of the front is as in a whole chunk
                from .chunk_prime import _submit_ops
                cmd.segments=[(self.ep[0],None,(_submit_ops,([g.ops[i] for g,i in begin],))),*self.posts]
        return cmd

    def close(self):
        for c in (*self.masked_cmds.values(),*(self.seed_cmds or ())):c.close()
        for a in self.ep_cmd.values():
            a.commands.close();a.ask.close()
            for g in (*a.ep,*a.second):g.close()
        self.ep_cmd.clear()
        self.commands.close();self.tail.close()
        self.make=None
        for q in self.queues:
            q.close();vars(q).pop("buffer",None)
        self.hold.clear();self.order.clear();self.attends.clear()
        self.all=self.posts=None
