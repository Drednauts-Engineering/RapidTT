"""Attention of a 512-row block on all four cards: projections around the causal panels of 32 rows."""
from functools import partial

from . import (compressor, attention_inputs, parallel, weight_stream, chunk_matrix, chunk_heads_pool, chunk_index_keys, chunk_heads_window, chunk_index_four,
               chunk_index_products, chunk_index, chunk_records)
from .index import program
from .compressor_inputs import _pointer
from .graph import _backing
from .chunk_matrix_shapes import HEADS, OB_SLICE, QB_SLICE, tiled
from .chunk_views import Panel, View
from .kv_plan import plan, plane_rows
from ..spec import HUB, LAYOUT, MODEL

CARDS=range(LAYOUT.cards)  # of this rank


def _contiguous(ts):
    """If views ts[0..k-1] are bank-aligned contiguous slices of one DRAM backing, return ONE merged View; else None."""
    if not ts:
        return None
    if len(ts) == 1:
        return ts[0]
    t0 = ts[0]
    b0 = _backing(t0)
    page = t0.buffer_page_size()
    r0, w0 = t0.shape
    if r0 % 8 != 0:
        return None
    step = (r0 // 8) * page
    addr0 = t0.buffer_address()
    for i in range(1, len(ts)):
        ti = ts[i]
        if (_backing(ti) is not b0 or ti.buffer_page_size() != page or
                ti.shape != (r0, w0) or ti.buffer_address() != addr0 + i * step):
            return None
    off = (addr0 - b0.buffer_address()) * 8
    return View(b0, r0 * len(ts), w0, t0.dtype, page, off)


def _emit_cross(edges,cards,pairs,co=None):
    """A cross-host exchange of O_a's output on both cards: (out, into) of each, with the program that shares its launch."""
    for q,(out,into) in zip(cards,pairs,strict=True):edges.duplex(q,out,into,co=co[q.card] if co else None)


def prefix(groups,chunk,spec,inputs):
    """Project once, then commit in order. Never write a future window row.

    Q_a preparation emits a private fanout packet for each panel. Its owner
    commits the packet back through the ordinary RX in causal() just in time.
    Compressor input is immutable; save all 17 carry rows before the next panel
    can overwrite them. Key *projection* moves, publication and ranking do not.
    """
    g=chunk.g
    kind,pages=parallel.delta_layout(spec)
    panel_pages=(pages+7)//8*8
    # Immutable 512-row delta. Never post one tiny socket per panel.
    # chunk_front: every card already holds every panel's delta.
    wf=chunk.wf
    delta=wf.delta(chunk.block) if wf else [q.temp('layer.delta',16*panel_pages,512) for q in (g,chunk.peer)]
    for i,a in enumerate(groups):a.packet=[Panel(t,i,16) for t in delta]
    ctrl=_contiguous([a.g.ctrl for a in groups])
    if len(groups)!=16 or ctrl is None:raise ValueError('expected the 16 contiguous panels of a block')
    if chunk.owner and not wf:
        # The owner of a window-only or a lookup layer prepares all panels in one launch.
        merged=_contiguous([a.chunk_merged for a in groups])
        qr=_contiguous([a.chunk_qr for a in groups]) if spec.lookup else None
        if merged is None or spec.lookup and qr is None:raise ValueError('a block needs contiguous panels')
        old_ctrl,g.ctrl=g.ctrl,ctrl
        coeffs=attention_inputs.prepare_batch(g,merged,qr,g.temp('panels.unpublished',160,512),spec.config,
                                         fan=delta[0],panel_pages=panel_pages)
        g.ctrl=old_ctrl
        for i,a in enumerate(groups):a.g.locals['dsa.q_coeffs']=Panel(coeffs,i,16)
    rank_scratch=chunk.record_arena if spec.lookup else ()
    frontier=[tuple(a.used) for a in rank_scratch]
    if spec.lookup:
        build_prefix(groups,chunk,spec,inputs)
        if chunk.owner:
            batch=chunk.chunk_ranking
            chunk_index.prefix_block(groups,chunk,spec)
            if batch.panels*LAYOUT.shards!=len(groups):raise ValueError('every card ranks one batch of panels')
            chunk_index_four.owner_block(chunk,spec,lambda:chunk_index.rank(groups[:batch.panels],chunk,spec,batch))
            # The selected records of all panels in one launch.
            selected=_contiguous([a.chunk_hist[1] for a in groups])
            values=groups[0].chunk_hist[0]
            carry,stride=None,24
            if kind==3:
                carries=[a.g.locals['panels.carry'] for a in groups]
                carry,stride=_contiguous(carries),carries[0].shape[0]
            if (kind not in (1,2,3) or selected is None or any(a.chunk_hist[0] is not values for a in groups) or
                    kind==3 and carry is None):
                raise ValueError('a block needs contiguous panels to send')
            parallel.delta_tx_batch(g,ctrl,delta[0],g.cache(f'attn.window.{g.layer}',g.slots*160,512),
                              groups[0].g.locals['dsa.q_coeffs'],selected,values,carry,
                              kind=kind,panel_pages=panel_pages,carry_stride=stride)
        else:chunk_index_four.other_block(chunk,spec)
    if not wf:chunk.edges.fan(g,chunk.peer,LAYOUT.layer_rank(g.layer),*delta)
    # Rank scratch (including the 32 MiB score slab) is dead after TX.
    for a,high in zip(rank_scratch,frontier):
        a.used=list(high)
        if len(high)==4:a.used[3]=0


def build_prefix(groups,chunk,spec,inputs):
    """The queries of a lookup block, and on the owner of the KV plane its values and keys."""
    chunk_index_products.queries(groups,chunk,spec)
    if chunk.owner:records(groups,chunk,spec,inputs)


def records(groups,chunk,spec,inputs):
    """The values and keys of a block, if this layer writes the KV plane that it reads."""
    g=chunk.g
    if g.layer!=spec.source: return
    name=f'blk.{g.layer}.attn_compressor_'
    def ptr(which):
        key=name+which+'.weight'
        return _pointer(g,key,g.dev.store.tensors[key])
    n=MODEL.attention.kv_dim*(2 if spec.paired else 1)  # with the gate of a pair
    raw=[a.g.temp('attn.rawgate' if spec.paired else 'attn.latent',n//16,512) for a in groups]
    chunk_matrix.dense(g,(n,MODEL.hidden,1,weight_stream.LINEAR),inputs,raw,ptr('kv'),bits=16,
                   second=ptr('gate') if spec.paired else 0)
    chunk_index_keys.project(g,f'blk.{g.layer}.indexer.attn_k.weight',compressor.compress_block(groups,chunk,spec,raw),
                     [a.g.temp('attn.key',32,chunk_index_keys.KEY[0]) for a in groups])


def commit(c, spec, ctrl, packet, panels, *, kind=0, **planes):
    """One v41_kv_delta puts the deltas of so many panels into the window ring of a card, and those of `kind` into its KV plane.
    It saves the window of every panel but the last before the next one overwrites it: those `holds` are one compact ring.
    Returns (the ring, holds, the phases of the queries)."""
    window = c.cache(f'attn.window.{c.layer}', c.slots * 160, 512)
    holds = c.temp(('windows.hold.blk', panels), (panels - 1) * 160, 512)
    coeffs = c.temp(('dsa.q_coeffs.blk', panels), panels * 32, 128)
    parallel.delta_hold_batch(c, ctrl, packet, window, holds, coeffs, kind=kind, panels=panels,
                        panel_pages=(parallel.delta_layout(spec)[1] + 7) // 8 * 8, **planes)
    return window, holds, coeffs


def _rotate(c, spec, coeffs, raw, step):
    """One program turns the queries of so many panels. Returns where they are, for each panel."""
    queries, fp = c.temp(('windows.q.blk', step), step * 32 * HEADS, MODEL.attention.head_dim), c.tt.float32
    program(c, 'v41_chunk_rope_32' if spec.capacity else 'v41_chunk_rope_128', [coeffs, raw, queries],
            work=step * 32 * (4 if spec.capacity else 2), unpack=(0,), config={**spec.config, 'CHUNK_RAW_COLS': raw.shape[1]},
            buffers={0: (fp, 4096, 6), 16: (fp, 4096, 6), 17: (fp, 4096, 4 if spec.capacity else 8)})
    return [Panel(queries, k, step) for k in range(step)]


def _causal_heads(groups, chunk, spec):
    """What the attention of 4 or 16 panels reads on both cards: a.flash.

    The last panel reads the persistent ring of all slots, addressed by the controls, the others what commit() has saved
    for them. In a layer that only has its window the queries are turned. Those of the others are not: chunk.turn has the
    functions that do it, for each card, if a program needs it (chunk_records.attend).
    """
    step = len(groups)
    g = chunk.g
    kind, _ = parallel.delta_layout(spec)
    chunk.turn = []
    for a in groups: a.flash = []
    for i, c in enumerate((g, chunk.peer)):
        cards = [(a.g, a.peer)[i] for a in groups]
        ctrl = _contiguous([q.ctrl for q in cards])
        packet = _contiguous([a.packet[i] for a in groups])
        raw = _contiguous([a.chunk_raw[i] for a in groups])
        rx = 0 if i == HUB and chunk.owner else kind      # what still has to be written on this card
        selected = [q.temp('attn.selected', q.batch, MODEL.index.keep) for q in cards] if spec.capacity else None
        picked = _contiguous(selected) if rx else None
        if ctrl is None or packet is None or raw is None or rx and picked is None:
            raise ValueError('a block needs contiguous panels to receive')
        values = c.cache(f'attn.global.{spec.source}', plane_rows(spec.capacity), spec.value_words) if spec.capacity else None
        rest = c.cache(f'attn.partial.{g.layer}', c.slots * 17, 1024) if rx == 3 else None
        window, holds, coeffs = commit(c, spec, ctrl, packet, step, kind=rx, selected=picked, values=values, partial=rest)
        turn = partial(_rotate, c, spec, coeffs, raw, step)
        chunk.turn.append(turn)
        queries = [a.chunk_raw[i] for a in groups] if spec.capacity else turn()
        for k, (a, q) in enumerate(zip(groups, cards, strict=True)):
            a.flash.append((q, queries[k], Panel(holds, k, step - 1) if k < step - 1 else window, values,
                            selected[k] if selected else None, Panel(coeffs, k, step)))


def layer(groups,chunk,base):
    """One 512-row block. Dense programs leave column 10 free, so they share launches with the wire programs of a
    neighbouring step; which one depends on the layer (below)."""
    g,p=chunk.g,chunk.peer
    owner=LAYOUT.layer_rank(g.layer)
    spec=plan(g.layer,32)
    cards=[g,p]
    n=len(groups)
    def panels(t):return [Panel(t,i,n) for i in range(n)]
    wf=chunk.wf  # chunk_front: qa of every row is already on every card
    qa=wf.qa(chunk.block) if wf else [c.buffer('panels.qa',MODEL.attention.q_rank//32*n,1024,c.tt.bfloat16) for c in cards]
    qb,oa,state=chunk.chunk_qb,chunk.chunk_oa,chunk.ob_state
    for j,a in enumerate(groups):
        q,r=a.g,a.peer
        a.chunk_raw=[Panel(qb[c.card],j,n) for c in (q,r)]
        a.chunk_merged=a.chunk_raw[0]
        a.chunk_heads=[c.buffer('panels.heads',QB_SLICE[0]//32,1024,c.tt.bfloat16) for c in (q,r)]
        a.chunk_qr=q.temp('attn.qr',32,MODEL.attention.q_rank) if a.owner and spec.lookup else None
    x=None
    if chunk.owner and not wf:
        x=tiled(g,[a.activation for a in groups],'attn',MODEL.hidden)
        chunk_matrix.dense(g,weight_stream.QKV[0],x,panels(qa[0]),g.dev.pinned[base+'attn_q_a.weight'][-1],
                       joined=[a.chunk_merged for a in groups])
    if not wf:chunk.edges.fan(g,p,owner,*qa)
    def query_b(inputs,outputs,defer):
        """Q_b on both cards: launched, or returned per card for the launch of a wire program."""
        return {q.card:chunk_matrix.dense(q,QB_SLICE,panels(inputs[i]),outputs[i],
                                      q.dev.pinned[base+'attn_q_b.weight'+parallel.SUFFIX*i][-1],defer=defer) for i,q in enumerate(cards)}
    raw=[[a.chunk_raw[i] for a in groups] for i in CARDS]
    # Q_b of this block already ran in the previous join, or on a window-only layer it shares its launch with the previous
    # block's exchange of O_a.
    if wf is None or wf.qb_done!=chunk.block:
        if state.cross:
            pairs,state.cross=state.cross,None
            _emit_cross(chunk.edges,cards,pairs,query_b(qa,raw,True))
        else:query_b(qa,raw,False)
    prefix(groups,chunk,spec,x)
    # A layer with a KV plane attends for all 512 queries at once, one that only has its window for 128.
    step=16 if spec.capacity else 4
    for j in range(0,n,step):
        some=groups[j:j+step]
        _causal_heads(some,chunk,spec)
        for i in CARDS:
            if spec.capacity:
                terms=[(*a.flash[i],a.chunk_heads[i]) for a in some]
                slab,meta,inverse,sel=chunk.block_records[i]
                chunk_records.prepare(cards[i],spec,chunk.control[i],sel,terms[0][3],slab,meta,inverse,chunk.block,spec.lookup)
                turned=[];at=len(g.order)
                chunk_records.attend([terms],slab,meta,lambda _:turned.extend(chunk.turn[i]()) or turned)
                pool=len(g.order)
                if chunk.block<MODEL.layers[g.layer].mixer.lookup.ratio:        # it may be one of the first of a text (chunk_records.ways)
                    first=[(c,q,*rest) for (c,_,*rest),q in zip(terms,turned)]
                    for k in range(0,n,4):chunk_heads_pool.direct(first[k:k+4])
                chunk.attends.append((chunk.block,g.order[at:at+1],g.order[at+2:pool],g.order[pool:],g.order[at+1:at+2]))
            else:chunk_heads_window.append([(c,q,w,coeff,a.chunk_heads[i]) for a in some for c,q,w,_,_,coeff in [a.flash[i]]])
    if state.cross:raise RuntimeError('an exchange of O_a is left after attention')
    r=g.rank
    for i,q in enumerate(cards):
        ptr=q.dev.pinned[base+'attn_output_a.weight'+parallel.SUFFIX*i][-1]
        chunk_matrix.dense(q,weight_stream.OA_SLICE,[a.chunk_heads[i] for a in groups],
                       panels(Panel(oa[i],LAYOUT.shard(r,i),LAYOUT.shards)),ptr)
    co=None
    if wf is not None and chunk.chunk_qb_next:
        # Q_b(b+1) reads qa(b+1), complete since chunk_front, and writes the other parity buffer.
        co=query_b(wf.qa(chunk.block+1),[panels(t) for t in chunk.chunk_qb_next],True)
        wf.qb_done=chunk.block+1
    co2,state.pending=state.pending,None
    if not spec.capacity:
        # Both cards of a host, then both hosts, in both directions at once. The local exchange hides behind O_b(b-1), the
        # one between the hosts, of the parts of both cards of a host, behind Q_b(b+1).
        for c,q in enumerate(cards):
            mine,other=[Panel(oa[c],LAYOUT.shard(r,x),LAYOUT.shards) for x in (c,1-c)]
            chunk.edges.duplex_local(q,mine,other,co=co2[c] if co2 else None)
        cross=[[Panel(v,k,LAYOUT.ranks) for k in (r,1-r)] for v in oa]
    else:
        # Q_b(b+1) and O_b(b-1) hide the two rounds. Where only one of them is there, it hides the longer round.
        chunk.edges.allgather_duplex(cards,oa,[*filter(None,(co,co2)),{},{}][:2])
    # The FP32 sums of O_b run along this list: ascending shards, on every card.
    full=[panels(v) for v in oa]
    last=chunk.last
    tail=[]     # what a front that ends with this block runs by itself (Rows.masked)
    if not spec.capacity:
        n0=len(g.order)
        _emit_cross(chunk.edges,cards,cross)
        if not last:
            tail.extend(g.order[n0:]);del g.order[n0:]
            state.cross=cross
    riding={}
    for i,q in enumerate(cards):
        out=panels(chunk.ob_out[i])
        if last:chunk_matrix.dense(q,OB_SLICE,full[i],out,chunk.ob[i],bits=4)
        else:
            riding[q.card]=chunk_matrix.dense(q,OB_SLICE,full[i],out,chunk.ob[i],bits=4,defer=True)
            q.append(q.tt.generic_op,*riding[q.card])
            tail.append(q.order.pop())
    if not last:
        state.pending=riding
        chunk.ob_tail[chunk.block]=tail
