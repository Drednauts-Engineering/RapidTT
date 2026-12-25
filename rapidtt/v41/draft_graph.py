"""The graph of the draft model (DSpark) on the cards of its rank.

build() proposes five tokens for one sequence: it has programs of its own that do several steps in one launch and use the
links between the cards beside them (draft_fused, draft_wire). build_multi() proposes for several sequences at once, with
two to eight rows, and uses more general programs. Both use the same weights and windows.

Every output keeps its full K, so the split over the cards changes no bit: half of the heads, of the output groups and of
the output columns on each card, the shared expert on the leaf, and the routed experts divided (draft_experts.owned).
If the rank has one card, alone() has the layers for one sequence and for several: the halves one after the other, and all
experts.
"""
from types import SimpleNamespace

import numpy as np

from . import draft_attention, draft_experts, draft_head, draft_fused, draft_wire as wire, hyper_streams, expert_products, parallel, fpu_products, sfpu_products
from .draft_fold import fold
from .direct_wire import Place
from .draft_formats import FORMATS
from .attention_inputs import prepare
from .hyper_gates import mixes
from .expert_router import select
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .weight_stream import DRAFT_PARTS, EXPERT, GATE, GROUPED, QKV, SECOND, allocate_expert_mailbox, descriptor, midtile_shape, table
from .expert_store import h_tile

# In the tail of the first row of the controls, which reads only its first words: the token, and which rows of the
# window have changed since the leaf got its copy.
TOKEN_AT, COPY_AT = 832, 896
ROWS, LAYERS, HIDDEN = MODEL.draft.block, len(MODEL.draft.layers), MODEL.hidden
ATTN, MOE = MODEL.draft.layers[0].mixer, MODEL.draft.layers[0].ffn
SLOTS = ROWS*MOE.top_k                                          # routed experts of a block
MERGED = ATTN.heads*ATTN.head_dim + ATTN.q_rank + ATTN.kv_dim   # words of a row: queries, Q_a, KV
# One half of the heads, of the output groups and of the output columns, and the card of each.
HALVES = [half*LAYOUT.cards//DRAFT_PARTS for half in range(DRAFT_PARTS)]
QB = (ATTN.heads*ATTN.head_dim//2, ATTN.q_rank, 1, SECOND)
OA = (ATTN.out_groups*ATTN.out_rank//2, ATTN.heads//ATTN.out_groups*ATTN.head_dim, ATTN.out_groups//2, GROUPED)
OB = (HIDDEN//2, ATTN.out_groups*ATTN.out_rank, 1, SECOND)
# Tiled middles (M = 8) in 2 KiB pages.
QA_MID, OA_MID, SHARED_MID = (midtile_shape(dims, 8, 2048) for dims in (QKV[0], OA, EXPERT[0]))
QA_TAIL = ROWS + (ROWS+3)//4    # pages behind Q_a: the fresh KV rows, then the phase coefficients of 4 rows each


def reservation(rank=None):
    """Bytes of each card of the draft's rank that stay free when the experts of the target are placed. Set by hand:
    tests/test_v41_draft_reserve.py counts what is pinned. An expert more in each layer of the leaf moves 32 MiB there."""
    units = 144 + 2*(draft_experts.LEAF_EXPERTS-56)
    room = (329 << 24,) if LAYOUT.cards == 1 else ((335-units) << 24, units << 24)
    if rank is None or LAYOUT.ranks == 1:
        return room
    if rank == LAYOUT.draft_rank:
        if LAYOUT.cards > 1:
            # main_proj on the leaf too: three BFP8 matrices (160 stripes of 21 pages) and the FP32 norm.
            room = room[HUB], room[LEAF] + (84 << 20)
        return tuple(a-b for a, b in zip(room, draft_head.moved(), strict=True))
    # BF16 embedding and the buffers of all the proposal shapes (64 rows of logits at most, plus inputs and tables).
    return tuple(n + 2*MODEL.vocab*MODEL.draft.markov_rank + (24 << 20) for n in draft_head.moved())


def reserve_l1(owner):
    """Run before Link.connect/HELLO: even a one-page HELLO creates a TRACE."""
    owner.draft_l1=[]
    for card,mid in zip(owner.cards,owner.expert_set.mid):
        box=allocate_expert_mailbox(owner.tt,card)
        owner.weights.append(box)
        owner.draft_l1.append((box.buffer_address(),mid))


def _once(dev, key, make):
    """What both graphs use is made once: addresses of weights, and tables of them."""
    if key not in dev.shared:
        dev.shared[key] = make()
    return dev.shared[key]


def halves(dev, name, dims):
    """The pages of a matrix in two halves of its output columns."""
    def pin():
        n, k = dims[:2]
        pages = dev.stored(name)
        if pages.shape != (n//16*(k//256 | 1), 1152):
            raise ValueError(f'invalid A22D projection: {name}')
        return [dev.pin(card, parallel.slice_pages(pages, 2*n, k, half*n//32, n//32)) for half, card in enumerate(HALVES)]
    return _once(dev, name, pin)


def shared_expert(dev, layer):
    """Gate, Up and Down, all on one card."""
    def pin():
        n, k = EXPERT[1][:2]
        pages = [dev.stored(f'mtp.{layer}.ffn.shared_experts.{part}.weight') for part in ('w1', 'w3', 'w2')]
        if pages[2].shape != (n//32*(k//256 | 1), 1152):
            raise ValueError(f'invalid A22D projection: shared expert of layer {layer}')
        return [dev.pin(LAYOUT.shared_card, w) for w in pages]
    return _once(dev, ('shared', layer), pin)


def bank(q):
    """The table of this layer's routed experts on the card."""
    return q.const(_once(q.dev, ('bank', q.layer, q.card), lambda: q.dev.bank(q.layer, q.card).reshape(1, -1)))


def project(q, dims, src, dst, jobs, *, other=None, tail=0, on_wire=False):
    d = descriptor(q.tt, q.device, dims, src, dst, jobs, 1, dst if other is None else other, 8,
                   bits=FORMATS['shared' if dims in EXPERT else 'attention'], midtile=True, mid_page=2048,
                   mailbox=q.draft_box, tp_tail=tail, tp_dense=True,
                   tp_pair=dims==OB, tp_wire=on_wire, for_draft=True)
    q.append(q.tt.generic_op, [src, *([] if isinstance(jobs, np.ndarray) else [jobs]), dst, *([] if other is None else [other])], d)


def shared_jobs(p, pages, x, mid, y):
    """The one job of the shared expert, for all rows."""
    rows = p.batch
    job, _ = table([(pages, np.arange(rows), np.ones(rows, np.float32))], rows)
    job[0, 74:77] = [t.buffer_address() for t in (x, mid, y)]
    return p.const(job)


def routed(q, dims, x, y, jobs, slots, receiving=False):
    """Gate or Down of the routed experts of a card, one right behind the other."""
    gate = dims[3] == GATE
    return [x, jobs, y], expert_products.descriptor(
        q.tt, q.device, dims, x, y, jobs, 8, slots=slots, hadamard=h_tile(q).buffer_address() if gate else 0,
        mailbox=q.draft_box if gate else 0, xcast=gate, swizzled=False, middle=q.draft_mid, draft=True, receiving=receiving, there=not gate)


def beside(g, h, prefix, gates, launch):
    """The gates of the residual streams, in a launch with something else: launch gets the program, (tensors, descriptor), which leaves the first 18 cores free."""
    g.vector_wire = launch
    mixes(g, h, prefix, gates)


def exchange(g, p, edges, x, y, key):
    """The hub's x goes to the leaf's y while the leaf's comes to the hub's, in one launch on each card. x, y: for both."""
    there, here = (edges.direct.beside(a, b, x[a.card], y[b.card], key) for a, b in ((g, p), (p, g)))
    edges.direct.send(g, there, coming=[here])
    edges.direct.send(p, here, coming=[there])


def attention(g, p, edges, act, y, h, gates):
    """The gates of the residual streams share their launch with the changed rows of the window."""
    layer, cards = g.layer, (g, p)
    key = f'mtp.{layer}.attn.'
    qa = g.dev.ptr(key+'wq_a.weight')
    qb, oa, ob = [halves(g.dev, key+name+'.weight', dims) for name, dims in (('wq_b', QB), ('wo_a', OA), ('wo_b', OB))]
    a = [q.buffer('drafting.qa', QA_MID[0]+QA_TAIL, QA_MID[1], q.tt.bfloat16) for q in cards]
    merged = [q.temp('drafting.merged', ROWS, MERGED) for q in cards]
    jobs = [parallel._jobs(q, (qa if q.card == HUB else 0, qb[q.card], 0)) for q in cards]
    windows = [draft_attention.window(q, layer) for q in cards]
    beside(g, h, f'mtp.{layer}.hc_attn_', gates,
           lambda op: wire.append(g, edges, wire.RING, windows[HUB], op=op, ring_sync=g.ctrl, ring_ctrl_off=COPY_AT))
    wire.append(p, edges, wire.RING, windows[LEAF], ring_sync=p.ctrl, ring_ctrl_off=COPY_AT)
    project(g, QKV[0], act, a[HUB], jobs[HUB], other=merged[HUB], tail=QA_TAIL)
    fresh = g.temp('draft.attn.proposal', ROWS, ATTN.kv_dim)
    coeffs = draft_fused.prepare(g, edges, merged[HUB], key+'kv_norm.weight', fresh, a[HUB],
                            draft_attention.settings(g, ROWS, ahead=ROWS), QA_MID[0])
    wire.append(p, edges, wire.QA, a[LEAF])
    middle = []
    for q in cards:
        i = q.card
        project(q, QB, a[i], merged[i], jobs[i], tail=QA_TAIL)
        o = q.buffer('drafting.heads', ROWS*OA[2], OA[1], q.tt.bfloat16)
        # The leaf finds the phases and the fresh rows behind Q_a.
        draft_attention.heads(q, layer, i, a[i] if i else coeffs, merged[i], a[i] if i else fresh, o)
        jobs[i] = parallel._jobs(q, (oa[i],ob[i],0))
        middle.append(q.buffer('drafting.oa', *OA_MID, q.tt.bfloat16))
        project(q, OA, o, middle[i], jobs[i])
    remote = [q.buffer('drafting.other', *OA_MID, q.tt.bfloat16) for q in cards]
    exchange(g, p, edges, middle, remote, 'drafting.oa')
    leaf = p.temp('drafting.ob',parallel.wire_pages(ROWS, OB[0]*4),512)
    project(p, OB, remote[LEAF],leaf,jobs[LEAF],other=middle[LEAF],on_wire=True)
    project(g, OB, middle[HUB],y,jobs[HUB],other=remote[HUB])
    wire.append(p,edges,wire.OUT,leaf)
    wire.append(g,edges,wire.OUT,y)


def ffn(g,p,edges,x,act,y,h,gates):
    """The hub starts its experts at once and never waits for the leaf, which first computes the shared expert."""
    prefix, cards = f'mtp.{g.layer}.ffn.', (g, p)
    routes = [q.temp('draft.moe.routes',ROWS,32) for q in cards]
    x1 = p.buffer('draft.moe.x',ROWS,HIDDEN,p.tt.bfloat16)
    draft_fused.router(g, edges, x, prefix+'gate.weight', g.input(prefix+'gate.bias'), routes[HUB])
    wire.append(p,edges,wire.X,x1)
    beside(g, h, f'mtp.{g.layer}.hc_ffn_', gates, lambda op: g.append(g.tt.generic_op, *op))
    shares = len(g.ops)-1
    pages = shared_expert(p.dev, p.layer)
    mid1 = p.buffer('drafting.shared.mid', *SHARED_MID, p.tt.bfloat16)
    common = [g.temp('draft.moe.shared', ROWS, HIDDEN), p.temp('drafting.shared.down', ROWS, HIDDEN)]
    shared = shared_jobs(p, pages, x1, mid1, common[LEAF])

    def queue(q, x):
        """The experts of a card: their table and the buffers of its jobs."""
        experts, jobs, rowmap = bank(q), q.temp('draft.moe.jobs', SLOTS, 80), q.temp('draft.moe.map', ROWS, 16)
        return (experts, x, q.buffer('draft.moe.mid', SLOTS, MOE.inner, q.tt.bfloat16), q.temp('draft.moe.routed', SLOTS, HIDDEN),
                jobs, rowmap)

    # The programs that make the jobs run on one core, beside the gates on the hub and beside Down on the leaf.
    hub = queue(g, act)
    draft_fused.ride(g, shares, draft_experts.jobs(g, routes[HUB], *hub))
    project(p, EXPERT[0], x1, mid1, shared)
    # Five rows of 128 bytes fit into the FIFO: the hub does not wait for the leaf.
    edges.table(g, p, routes[HUB], routes[LEAF])
    leaf = queue(p, x1)
    passenger = draft_experts.jobs(p, routes[LEAF], *leaf, core=(0, 8))
    project(p, EXPERT[1], mid1, common[LEAF], shared)
    draft_fused.ride(p, len(p.ops)-1, passenger)

    remote = g.temp('draft.moe.peer', parallel.wire_pages(SLOTS, HIDDEN*4), 512)
    # Both Downs leave the two cores of the links free: the shared expert's rows go to the hub there, and those of the
    # leaf's experts follow.
    _, _, mid, out, jobs, rowmap = leaf
    p.append(p.tt.generic_op, *routed(p, EXPERT[0], x1, mid, jobs, SLOTS))
    wire.append(p, edges, wire.COMMON, common[LEAF], op=routed(p, EXPERT[1], mid, out, jobs, SLOTS, receiving=True))
    wire.append(p, edges, wire.REPLY, out, rowmap=rowmap)
    _, _, mid, out, jobs, rowmap = hub
    g.append(g.tt.generic_op, *routed(g, EXPERT[0], act, mid, jobs, SLOTS))
    wire.append(g, edges, wire.REPLY, remote, op=routed(g, EXPERT[1], mid, out, jobs, SLOTS, receiving=True), rowmap=rowmap,
                common=common[HUB])
    draft_fused.experts_fold(g, rowmap, out, common[HUB], y, remote)


def cut(*graphs):
    """The programs behind the first layer get a record of their own. A launch ahead (draft.py) is only the first one: what the hosts tell each other then goes through the queue of the hub
    behind it, 400 us later, and not behind all layers."""
    for q in graphs if LAYOUT.ranks > 1 else ():
        q.cut = len(q.ops)


def layers(g, p, edges, h, gates):
    """All layers of build() on two cards. Returns the input of the head on each."""
    x,y,act = g.empty(ROWS,HIDDEN),g.empty(ROWS,HIDDEN),g.bf16(ROWS,HIDDEN)
    g.layer = p.layer = 0
    hyper_streams.collapse(g,h,gates,'mtp.0.attn_norm.weight',x,activation=act)
    for i in range(LAYERS):
        attention(g,p,edges,act,y,h,gates)
        g.emit_request = True
        hyper_streams.residual_collapse(g,h,gates,y,f'mtp.{i}.ffn_norm.weight',x,act)
        g.emit_request = False
        ffn(g,p,edges,x,act,y,h,gates)
        if i == 0:
            cut(g,p)
        if i < LAYERS-1:
            g.layer = p.layer = i+1
            hyper_streams.residual_collapse(g,h,gates,y,f'mtp.{i+1}.attn_norm.weight',x,act)
    # The input of the head leaves for the other card without a copy.
    g.emit_request = True
    hyper_streams.residual_head(g,h,gates,y,f'mtp.{LAYERS-1}.norm.weight',x,act)
    g.emit_request = False
    x1 = p.bf16(ROWS, HIDDEN)
    wire.append(g, edges, wire.X, g.micro_request)
    wire.append(p, edges, wire.X, x1)
    return act, x1


def job_slots(rows):
    """Room for the jobs of the routed experts. Only this is padded: the maps and the sum of the experts have exactly three
    slots for each row, even if their number is odd."""
    return (rows*MOE.top_k + 5) // 6 * 6


def layers_multi(g, p, edges, h, gates, k):
    """All layers of build_multi() on two cards. Returns the input of the head on each."""
    cards, rows, direct = (g, p), g.batch, edges.direct
    slots, draft_d = rows*MOE.top_k, rows//k
    x, y, act = g.empty(rows, HIDDEN), g.empty(rows, HIDDEN), g.bf16(rows, HIDDEN)
    g.layer = p.layer = 0
    hyper_streams.collapse(g, h, gates, 'mtp.0.attn_norm.weight', x, activation=act)
    for i in range(LAYERS):
        key = f'mtp.{i}.attn.'
        qa = g.dev.ptr(key + 'wq_a.weight')
        qb, oa, ob = [halves(g.dev, key + name + '.weight', dims) for name, dims in
                      (('wq_b', QB), ('wo_a', OA), ('wo_b', OB))]
        windows = [draft_attention.window(q, i) for q in cards]
        for row in range(0, rows, draft_d):
            for q, window in zip(cards, windows, strict=True):
                wire.append(q, edges, wire.RING, window, ring_sync=q.ctrl, ring_ctrl_off=COPY_AT, ring_ctrl_row=row)
        a = [q.buffer('md.qa', QA_MID[0]+QA_TAIL, QA_MID[1], q.tt.bfloat16) for q in cards]
        merged = [q.temp('md.merged', rows, MERGED) for q in cards]
        jobs = [parallel._jobs(q, (qa if q.card == HUB else 0, qb[q.card], 0)) for q in cards]
        project(g, QKV[0], act, a[HUB], jobs[HUB], other=merged[HUB], tail=QA_TAIL)
        fresh = [q.temp('md.fresh', rows, ATTN.kv_dim) for q in cards]
        # Pass a valid fan buffer so attention_inputs does NOT enter RAPIDTT_DSA_SEED=1 (which skips coeffs0 & reads col 0).
        fan0 = g.temp('md.fan', rows + (rows + 3) // 4, 512)
        coeffs0 = prepare(g, merged[HUB], None, None, fresh[HUB], draft_attention.settings(g, draft_d, ahead=draft_d),
                          kv_norm=key + 'kv_norm.weight', fan=fan0, offset=0)
        coeffs1 = p.temp('md.coeffs', rows, 128)
        packet = [direct.beside(g, p, x0, x1, what) for x0, x1, what in ((a[HUB], a[LEAF], 'md.qa'), (fresh[HUB], fresh[LEAF], 'md.fresh'),
                                                                         (coeffs0, coeffs1, 'md.coeffs'))]
        beside(g, h, f'mtp.{i}.hc_attn_', gates, lambda op, packet=packet: direct.send(g, *packet, op=op))
        direct.wait(p, *packet)
        middle = []
        for q, coeffs_q, fresh_q in ((g, coeffs0, fresh[HUB]), (p, coeffs1, fresh[LEAF])):
            ci = q.card
            project(q, QB, a[ci], merged[ci], jobs[ci], tail=QA_TAIL)
            o = q.buffer('md.heads', rows * OA[2], OA[1], q.tt.bfloat16)
            draft_attention.blocks(q, i, ci, coeffs_q, merged[ci], fresh_q, o, draft_d)
            jobs[ci] = parallel._jobs(q, (oa[ci], ob[ci], 0))
            middle.append(q.buffer('md.oa', *OA_MID, q.tt.bfloat16))
            project(q, OA, o, middle[ci], jobs[ci])
        remote = [q.buffer('md.other', *OA_MID, q.tt.bfloat16) for q in cards]
        exchange(g, p, edges, middle, remote, 'md.oa')
        # The hub computes the first half of the columns of y. The leaf's come right into the other one.
        leaf, half = p.temp('md.ob', rows, OB[0]), OB[0]*4
        project(p, OB, remote[LEAF], leaf, jobs[LEAF], other=middle[LEAF])
        columns = direct.beside(p, g, leaf, Place.of(y, half, half), 'md.ob')
        direct.send(p, columns)
        project(g, OB, middle[HUB], y, jobs[HUB], other=remote[HUB])
        direct.wait(g, columns)
        hyper_streams.residual_collapse(g, h, gates, y, f'mtp.{i}.ffn_norm.weight', x, act)
        fp = f'mtp.{i}.ffn.'
        # The leaf computes the shared expert while the hub has the router at work.
        x1 = p.buffer('md.moe.x', rows, HIDDEN, p.tt.bfloat16)
        leaves = direct.beside(g, p, act, x1, 'md.moe.x')
        beside(g, h, f'mtp.{i}.hc_ffn_', gates, lambda op, leaves=leaves: direct.send(g, leaves, op=op))
        direct.wait(p, leaves)
        logits_r = g.temp('md.moe.logits', rows, MOE.experts)
        routes = [q.temp('md.moe.routes', rows, 32) for q in cards]
        sfpu_products.vector(g, x, fp + 'gate.weight', logits_r, MOE.experts, HIDDEN)
        select(g, logits_r, g.input(fp + 'gate.bias'), routes[HUB], draft=True)
        mid1 = p.buffer('md.shared.mid', *SHARED_MID, p.tt.bfloat16)
        common0 = g.temp('md.shared', rows, HIDDEN)
        common1 = p.temp('md.shared.down', rows, HIDDEN)
        shared = shared_jobs(p, shared_expert(p.dev, i), x1, mid1, common1)
        project(p, EXPERT[0], x1, mid1, shared)
        project(p, EXPERT[1], mid1, common1, shared)
        back = [direct.beside(p, g, common1, common0, 'md.common')]
        direct.send(p, *back)
        edges.between(g, p, routes[HUB], routes[LEAF], 'md.moe.routes')
        results = []
        for q, activation in ((p, x1), (g, act)):
            table_q = bank(q)
            jb = q.temp('md.moe.jobs', job_slots(rows), 80)
            rm = q.temp('md.moe.map', rows, 16)
            md = q.buffer('md.moe.mid', slots, MOE.inner, q.tt.bfloat16)
            rt = q.temp('md.moe.routed', slots, HIDDEN)
            q.append(*draft_experts.jobs(q, routes[q.card], table_q, activation, md, rt, jb, rm))
            for dims, src, dst in zip(EXPERT, (activation, md), (md, rt), strict=True):
                q.append(q.tt.generic_op, *routed(q, dims, src, dst, jb, job_slots(rows)))
            results.append((rm, rt))
        # The hub waits for the leaf only when its own experts are done.
        remote_ep = g.temp('md.moe.peer', parallel.wire_pages(slots, HIDDEN*4), 512)
        back.append(direct.beside(p, g, results[0][1], remote_ep, 'md.moe.peer'))
        direct.send(p, back[1])
        direct.wait(g, *back)
        fold(g, 'Experts', [*results[1], common0, y, remote_ep])
        if i == 0:
            cut(g, p)
        if i < LAYERS-1:
            g.layer = p.layer = i + 1
            hyper_streams.residual_collapse(g, h, gates, y, f'mtp.{i+1}.attn_norm.weight', x, act)
        else:
            hyper_streams.residual_head(g, h, gates, y, f'mtp.{i}.norm.weight', x, act)
    x1 = p.bf16(rows, HIDDEN)
    edges.between(g, p, act, x1, 'md.head.x')
    return act, x1


def attention_alone(g, act, y, depth):
    """Attention on the only card, for sequences of depth rows."""
    rows, layer, bf16, key = g.batch, g.layer, g.tt.bfloat16, f'mtp.{g.layer}.attn.'
    qb, oa, ob = [halves(g.dev, key+name+'.weight', dims) for name, dims in (('wq_b', QB), ('wo_a', OA), ('wo_b', OB))]
    a, merged, fresh = g.buffer('drafting.qa', *QA_MID, bf16), g.temp('drafting.merged', rows, MERGED), g.temp('drafting.fresh', rows, ATTN.kv_dim)
    heads, middle = g.buffer('drafting.heads', rows*OA[2], OA[1], bf16), [g.buffer(f'drafting.oa.{half}', *OA_MID, bf16) for half in range(2)]
    first = parallel._jobs(g, (g.dev.ptr(key+'wq_a.weight'), qb[0], 0))
    project(g, QKV[0], act, a, first, other=merged)
    coeffs = prepare(g, merged, None, None, fresh, draft_attention.settings(g, depth, ahead=depth), kv_norm=key+'kv_norm.weight')
    jobs = [parallel._jobs(g, (oa[half], ob[half], 0)) for half in range(2)]
    for half in range(2):
        project(g, QB, a, merged, parallel._jobs(g, (0, qb[half], 0)) if half else first)
        draft_attention.blocks(g, layer, half, coeffs, merged, fresh, heads, depth)
        project(g, OA, heads, middle[half], jobs[half])
    right = g.temp('drafting.ob', rows, OB[0])
    for half, dst in enumerate((y, right)):
        project(g, OB, middle[0], dst, jobs[half], other=middle[1])
    parallel.copy(g, right, y, src_rows=0, dst_rows=OB[0]*4, width=OB[0]*4)


def ffn_alone(g, x, act, y):
    """The router, the shared expert and the routed ones on the only card."""
    rows, slots, bf16, prefix = g.batch, g.batch*MOE.top_k, g.tt.bfloat16, f'mtp.{g.layer}.ffn.'
    logits, routes = g.temp('drafting.moe.logits', rows, MOE.experts), g.temp('drafting.moe.routes', rows, 32)
    sfpu_products.vector(g, x, prefix+'gate.weight', logits, MOE.experts, HIDDEN)
    select(g, logits, g.input(prefix+'gate.bias'), routes, draft=True)
    mid, common = g.buffer('drafting.shared.mid', *SHARED_MID, bf16), g.temp('drafting.shared', rows, HIDDEN)
    shared = shared_jobs(g, shared_expert(g.dev, g.layer), act, mid, common)
    project(g, EXPERT[0], act, mid, shared)
    project(g, EXPERT[1], mid, common, shared)
    jobs, rowmap = g.temp('drafting.moe.jobs', job_slots(rows), 80), g.temp('drafting.moe.map', rows, 16)
    mid, out = g.buffer('drafting.moe.mid', slots, MOE.inner, bf16), g.temp('drafting.moe.routed', slots, HIDDEN)
    g.append(*draft_experts.jobs(g, routes, bank(g), act, mid, out, jobs, rowmap))
    for dims, src, dst in zip(EXPERT, (act, mid), (mid, out), strict=True):
        g.append(g.tt.generic_op, *routed(g, dims, src, dst, jobs, job_slots(rows)))
    fold(g, 'Experts', [rowmap, out, common, y, out])       # the last one would be the rows of another card


def alone(g, h, gates, k):
    """All layers on the only card of the rank, for k sequences. Returns the input of the head."""
    rows = g.batch
    x, y, act = g.empty(rows, HIDDEN), g.empty(rows, HIDDEN), g.bf16(rows, HIDDEN)
    hyper_streams.collapse(g, h, gates, 'mtp.0.attn_norm.weight', x, activation=act)
    for i in range(LAYERS):
        g.layer = i
        mixes(g, h, f'mtp.{i}.hc_attn_', gates)
        attention_alone(g, act, y, rows//k)
        hyper_streams.residual_collapse(g, h, gates, y, f'mtp.{i}.ffn_norm.weight', x, act)
        mixes(g, h, f'mtp.{i}.hc_ffn_', gates)
        ffn_alone(g, x, act, y)
        if i == 0:
            cut(g)
        if i < LAYERS-1:
            hyper_streams.residual_collapse(g, h, gates, y, f'mtp.{i+1}.attn_norm.weight', x, act)
        else:
            hyper_streams.residual_head(g, h, gates, y, f'mtp.{i}.norm.weight', x, act)
    return act


def build(d, table):
    """Five proposals for one sequence. Returns the page with the IDs, the runners-up and their scores."""
    if [FORMATS[part] for part in ('attention', 'shared', 'head')] != [4]*3 or FORMATS['experts'] not in (2, 4):
        raise ValueError(f'the programs of the draft have BFP4 matrices, and BFP2 or BFP4 experts, not {FORMATS}')
    g, d.transfers = d.graphs[HUB], d.edges.begin()
    for q in d.graphs:
        q.draft_box, q.draft_mid = q.dev.owner.draft_l1[q.card]
    # For build_multi(), which runs when there are traces: the L1 has to be allocated before.
    sfpu_products._mailbox(g, g.device.compute_with_storage_grid_size())
    fpu_products._scratch(g)
    for p in d.graphs[1:]:
        p.ctrl = p.empty(ROWS, 256)
        g.micro_request = g.temp('drafting.request', parallel.wire_pages(ROWS, HIDDEN*2), 512)
    h, gates = g.empty(ROWS, MODEL.streams_dim), g.empty(ROWS, 32)
    fold(g, 'Embed', [d.token, table, h, gates])
    inputs = [alone(g, h, gates, 1)] if LAYOUT.cards == 1 else layers(*d.graphs, d.edges, h, gates)
    if d.words:
        return d.words.build(1, ROWS, inputs, [q.ctrl for q in d.graphs])
    return draft_head.chain(d.graphs, d.edges, d.split, draft_head.logits(d.graphs, d.split, inputs), TOKEN_AT)


def build_multi(d, k, draft_d):
    """draft_d proposals for each of k sequences, together two to eight rows. The host writes the FP32 embeddings [rows,
    hidden], on every card the last tokens [k, 16] and the controls. There the first row of every sequence says what the
    leaf copies of its windows, as for one sequence. output is [k, 16]."""
    rows = k*draft_d
    if k < 2 or draft_d < 1 or rows > 8:
        raise ValueError(f'unsupported multi-slot DSpark shape ({k}, {draft_d})')
    order, transfers = [], d.edges.begin()
    graphs = [type(d.graphs[HUB])(d.storage, card, rows, order) for card in range(LAYOUT.cards)]
    for q in graphs:
        q.draft_box, q.draft_mid = q.dev.owner.draft_l1[q.card]
    for p in graphs[1:]:
        p.ctrl = p.empty(rows, 256)
    g = graphs[HUB]
    embed = g.empty(rows, HIDDEN)
    tokens = [q.empty(k, 16) for q in graphs]
    h, gates = g.empty(rows, MODEL.streams_dim), g.empty(rows, 32)
    g.op('v41_hyper_begin', [embed, h, gates], work=rows*80, scratch=256)
    inputs = [alone(g, h, gates, k)] if LAYOUT.cards == 1 else layers_multi(*graphs, d.edges, h, gates, k)
    if d.words:
        ids = d.words.build(k, draft_d, inputs, tokens)
    else:
        ids = draft_head.chains(graphs, d.edges, d.split, draft_head.logits(graphs, d.split, inputs), tokens, k, draft_d)
    return SimpleNamespace(graphs=graphs, order=order, transfers=transfers, embed=embed, tokens=tokens, output=ids)
