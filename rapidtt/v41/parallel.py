"""The attention of a layer on all cards, and the other matrices that they share. Stage ownership never changes.

Every target projection computes entire K-order stripes. Only compact middles, append deltas and output columns travel: whoever has them writes them
into the memory of every card that needs them (direct_wire.py), and only _collect() brings columns by way of the hubs. A card holds only its own
stripes of a matrix, so no step of any width runs on one card of several.

Q_b, the heads and O_a are divided into parts (spec/layout.py), one or several of which are on a card. It computes Q_b and O_a for all of them at
once, and so the heads if it can: their queries, keys and results are in L1 (_slab). O_b needs what all heads have given: every card computes its
columns at once.
"""
from copy import copy as shallow_copy
from functools import partial
from types import SimpleNamespace

import numpy as np

from .direct_wire import Place
from . import weight_prefetch
from .attention_heads import positions
from .graph import expert_mailbox
from ..spec import HUB, LAYOUT, LEAF, MODEL
from ..spec.kernels import choose
from .weight_stream import (LINEAR, LOW, OA_CARD, OA_SLICE, OB_CARD, OUTPUT, PARTS, QB_CARD, QB_SLICE, QKV, SECOND, WORDS, descriptor, midtile_shape, spread,
                            tile_m)

SUFFIX = '#tp1'
PITCH = 2048                 # of the buffers of a transfer: a piece of direct_wire.py
LINEAR_SIDE = 0xffffffff     # v41_slice_copy: this side is addressed as linear wire pages
MAX_BATCH = 16               # B9..16 keep full-width edges around M8 panels
SLAB = {1: 48, 2: 50, 4: 54}                 # pages of 4 KiB on every core for so many parts (kernels/v41_attention_slab.hpp)
SLAB_PAGES = SLAB[PARTS]
ATT = MODEL.attention


def even_split(columns, cards=range(LAYOUT.cards)):
    """Stripes (32 columns) of every shard when these cards of each rank take equal parts of a matrix."""
    part, rest = divmod(columns, 32*LAYOUT.ranks*len(cards))
    if rest:
        raise ValueError(f'{columns} columns do not divide into equal parts')
    split = [0]*LAYOUT.shards
    for rank in range(LAYOUT.ranks):
        for card in cards:
            split[LAYOUT.shard(rank, card)] = part
    return tuple(split)


QB_STRIPES = even_split(ATT.heads*ATT.head_dim)
OA_STRIPES = even_split(ATT.out_groups*ATT.out_rank)
OB_STRIPES = even_split(MODEL.hidden)
ENGRAM_COLUMNS = (MODEL.hc.streams+1)*MODEL.hidden          # a key for every residual stream and one value
ENGRAM_STRIPES = even_split(ENGRAM_COLUMNS)
LEAF_ENGRAM = f'blk.{MODEL.ngram_layers[1]}.engram_kv.weight'   # computed by the leaves, if any, during the layers before it
LEAF_STRIPES = even_split(ENGRAM_COLUMNS, [LEAF]) if LAYOUT.cards > 1 else ENGRAM_STRIPES
# The vocabulary, for so many hosts and cards of each. All cards should end together: before this product those of the first host wait longest, and bring up to a third of their weights into
# L1 meanwhile (weight_prefetch.whole). The hub of the second host is where the last layer ends, and its leaf also multiplies for the draft.
VOCAB_SPLITS = {(2,2): (1128,1112,944,856), (2,1): (2096,1944), (1,2): (1944,2096), (1,1): (4040,)}
VOCAB_STRIPES = VOCAB_SPLITS[LAYOUT.ranks,LAYOUT.cards]
# The draft's own head and Markov head on the cards of its rank. Measured on
# a pair: DRAM-bound per stripe, so card 1 gets fewer of them to cover its
# receive, repack and send.
HEAD_STRIPES = (2040, 2000) if LAYOUT.cards > 1 else (4040,)
for _split, _cards in ((VOCAB_STRIPES, LAYOUT.shards), (HEAD_STRIPES, LAYOUT.cards)):
    if len(_split) != _cards or sum(_split)*32 != MODEL.vocab:
        raise ValueError(f'{_split} does not divide {MODEL.vocab} columns over {_cards} cards')


def partition(name):
    """Stripes of every shard, None for a matrix that one card holds."""
    if name == 'output.weight':
        return VOCAB_STRIPES
    if name == LEAF_ENGRAM:
        return LEAF_STRIPES
    if name.startswith('blk.'):
        return {'attn_q_b.weight': QB_STRIPES, 'attn_output_a.weight': OA_STRIPES, 'attn_output_b.weight': OB_STRIPES,
                'engram_kv.weight': ENGRAM_STRIPES}.get(name.split('.', 2)[2])


def of_rank(split, rank):
    """The entries of a split for the cards of one rank."""
    first = LAYOUT.shard(rank, HUB)
    return split[first:first+LAYOUT.cards]


def pieces(name, stripes):
    """The stripes of a card, as the programs of the prefill take them: a part of Q_b and O_a at a time, any other matrix at once."""
    part = {'attn_q_b.weight': QB_SLICE, 'attn_output_a.weight': OA_SLICE}.get(name.split('.', 2)[-1])
    return [part[0]//32]*(stripes//(part[0]//32)) if part else [stripes]


def entry(name, card, piece=0):
    """The name of such a piece in Resident.pinned."""
    return name+SUFFIX*card+(f'.{piece}' if piece else '')


def cards(group):
    """The graphs of this rank's cards."""
    return (group.g,) if group.peer is None else (group.g, group.peer)


def slice_pages(buf, n, k, first, count):
    """Rows of a packed stream weight for stripes [first, first+count)."""
    per = k//256 | 1
    if buf.shape[0] != (n//32)*per:
        raise ValueError('unexpected packed projection page count')
    return np.ascontiguousarray(buf[first*per:(first+count)*per])


def check(group, name):
    """All cards of the rank must hold their parts of a matrix: nothing can compute it as a whole."""
    g, own = group.g, cards(group)
    split = of_rank(partition(name), g.rank)
    if not (1 <= g.batch <= MAX_BATCH and [c.card for c in own] == list(range(LAYOUT.cards))
            and all((c.rank, c.batch) == (g.rank, g.batch) for c in own)
            and all(entry(name, card, i) in g.dev.pinned for card, n in enumerate(split) if n for i in range(len(pieces(name, n))))):
        raise ValueError(f'{name} is not divided over the cards of this group')


def _jobs(graph, pointers):
    """The only job of a matrix, as in the tables of Graph.project: descriptor() makes it an argument of the program. To read it from the GDDR takes 1 us, and the input would come behind it."""
    b = graph.batch
    if 37 + b > WORDS:
        raise ValueError("TP job exceeds row table")
    words = np.zeros(37+b, np.uint32)
    words[:3], words[4] = pointers, b
    words[37:] = np.arange(b)
    return words


def wire_pages(batch, width):
    """2 KiB socket pages for [batch, width bytes] rows; the tail page is padding."""
    return (batch*width + PITCH - 1)//PITCH


def _dual_op(g, name, tensors, args=(), *, work, scratch, defines=None):
    """Dual-NoC pure data-movement op activating both NCRISC (NoC0) and BRISC (NoC1)
    even for small work (work <= 110), halving core count and doubling NoC bandwidth."""
    from .graph import _backing, _source
    from ..kernel_files import KERNELS
    tt = g.tt
    if not 0 < work <= 0x7fffffff or not 0 < scratch <= 350*1024 or len(tensors) < 2:
        raise ValueError(f'invalid geometry for {name}')
    grid = g.device.compute_with_storage_grid_size()
    workers = 2 if work >= 2 else 1
    n_cores = min((work + workers - 1) // workers, grid.x * grid.y)
    gx = min(n_cores, grid.x)
    gy = min((n_cores + gx - 1) // gx, grid.y)
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
    base = [t.buffer_address() for t in tensors] + [int(v) for v in args]
    path, version = _source(name)
    params = [('GRAPH_REV', version)] + [(str(k), str(v)) for k, v in (defines or {}).items()]
    kernels, cbs = [], []
    for side in range(workers):
        rt = tt.RuntimeArgs()
        for i in range(gx * gy):
            rt[i % gx][i // gx] = [i + side * gx * gy, workers * gx * gy, work] + base
        cfg = tt.WriterConfigDescriptor() if side else tt.ReaderConfigDescriptor()
        kernels.append(tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores,
            compile_time_args=tt.TensorAccessorArgs(_backing(tensors[0])).get_compile_time_args(),
            runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=params + [('GRAPH_SIDE', str(side))]))
        cbs.append(tt.CBDescriptor((scratch + 63) // 64 * 64, cores,
                   [tt.CBFormatDescriptor(side, tt.uint32, 64)]))
    g.append(tt.generic_op, list(tensors), tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def copy(graph, src, dst, *, src_rows=None, dst_rows=None, width, count=None):
    """Move bytes between FP32 row buffers and linear 2 KiB wire pages.

    src_rows/dst_rows = (row bytes offset) selects row addressing for that side:
    logical byte i of a row of `width` bytes lives at page (i // width), byte
    (offset + i % width). The other side is addressed linearly.
    """
    total = count if count is not None else width*graph.batch
    block = 2048
    while width % block or total % block or src.buffer_page_size() % block or dst.buffer_page_size() % block:
        block //= 2
    if block < 64:
        raise ValueError('unaligned tensor-parallel copy')
    graph.op('v41_slice_copy', [src, dst],
             [src.buffer_page_size(), dst.buffer_page_size(), width, block,
              LINEAR_SIDE if src_rows is None else src_rows, LINEAR_SIDE if dst_rows is None else dst_rows],
             work=total//block, scratch=block)


def _project(g,dims,x,jobs,out,ptr,box,page,joined=None,*,wire=False,tail=0,l1=0,quarter=False,rect=None,qa=0,among=None,alone=True):
    """A program with one of the matrices of an attention, or with rect, or not alone, what append() takes, for a launch with another one."""
    m = tile_m(g.batch)
    brought = None if rect and rect != LOW else getattr(g,'stash',{}).pop(dims,None)       # what an earlier program has brought into L1 of its weights
    if brought and brought.matrix != ptr:
        raise ValueError('the weights in L1 are those of another matrix')
    desc = descriptor(g.tt, g.device, dims, x, out, jobs, 1, out if joined is None else joined, m, bits=g.weight_width(ptr),
                      midtile=m>1 and dims[3]!=LINEAR,mid_page=page,mailbox=box,
                      tp_tail=tail,tp_wire=wire,tp_l1=l1,tp_dense=True,
                      quarter=quarter,qb_rect=rect,qa_l1=qa,among=among,stash=brought)
    if rect or not alone:
        return [x, out], desc
    beside, g.beside = g.beside, None
    if beside:
        from .l1_slab import combine
        return combine(g, ([x, out], desc), beside)
    g.append(g.tt.generic_op, [x, out], desc)


def _controls(group):
    """One fixed-size control fanout per group, not per layer."""
    g, p = group.g, group.peer
    if p is None or p.ctrl is not None:
        return
    p.ctrl = p.empty(p.batch, 256)
    tx, rx = [c.temp('tp.ctrl', wire_pages(c.batch, 1024), PITCH//4) for c in (g, p)]
    copy(g, g.ctrl, tx, width=1024)
    group.edges.between(g, p, tx, rx, 'tp.ctrl')
    copy(p, rx, p.ctrl, width=1024)


def delta_layout(spec):
    """(packet type, pages): static even for mixed direct/ranked replays."""
    from .kv_plan import SLOTS
    b = spec.batch
    pages = b + (b+3)//4  # window [2048], phase and inverse RMS [512]
    if not spec.lookup:
        return 0, pages
    pages += b  # ordered 512 IDs, only consumed on ranked rows
    if spec.layer != spec.source:
        return 1, pages
    if not spec.paired:
        return 2, pages + (b+3)//4
    if SLOTS > 1:
        # Rows of different sequences: any two consecutive ones may both publish a record or a carry. So every row has
        # the place of a record and two pages for carries (kernels/v41_kv_delta.cpp per_row).
        return 3, pages + (b+3)//4 + 2*b
    return 3, pages + (b+7)//8 + 2*((b+1)//2)  # odd records, even carries


def _delta(g, packet, window, coeffs, prefix, kind, offset):
    rx = (g.rank, g.card) != (LAYOUT.layer_rank(g.layer), HUB)
    if not rx and not kind:
        return  # attention_inputs wrote every live byte on its own
    from .kv_plan import PAGED_KV, LONG_CONTEXT, RECORD_BYTES, page_table, plane_rows, slot_defines
    tensors = [g.ctrl, packet, window, coeffs]
    if kind:
        tensors.append(prefix[1])
    if kind >= 2:
        tensors.append(prefix[0])
    defines = slot_defines()
    if kind == 3:
        tensors.append(g.cache(f'attn.partial.{g.layer}', g.slots*17, 1024))
    if PAGED_KV and kind >= 2:
        capacity = LONG_CONTEXT // (2 if kind == 3 else 1)
        if tuple(prefix[0].shape) != (plane_rows(capacity), RECORD_BYTES // 4):
            raise ValueError('invalid TP paged record geometry')
        defines.update(RAPIDTT_PT_TENSOR_IDX=len(tensors), RAPIDTT_ATTN_CONTEXT=LONG_CONTEXT,
                       RAPIDTT_ATTN_PREFIX=capacity)
        tensors.append(page_table(g))
    elif PAGED_KV:
        del defines['RAPIDTT_PAGED_KV']
    lanes = (0, 1, 2, 4)[kind] + 2*rx
    g.op('v41_kv_delta', tensors, [offset, positions(g)], work=g.batch*lanes, scratch=PITCH,
         defines={'RAPIDTT_TP_DELTA': kind, 'RAPIDTT_TP_RX': int(rx), 'RAPIDTT_TP_CONTROLS': 1, **defines})


def _batch_delta_config(g, tensors, values, kind, mode):
    from .kv_plan import PAGED_KV, LONG_CONTEXT, RECORD_BYTES, page_table, plane_rows, slot_defines
    defs = dict(slot_defines(), RAPIDTT_TP_DELTA=kind, RAPIDTT_TP_RX=int(mode == 1), RAPIDTT_TP_BATCH=mode)
    if PAGED_KV and kind >= 2:
        capacity = LONG_CONTEXT // (2 if kind == 3 else 1)
        if tuple(values.shape) != (plane_rows(capacity), RECORD_BYTES // 4):
            raise ValueError('invalid TP paged record geometry')
        defs.update(RAPIDTT_PT_TENSOR_IDX=len(tensors), RAPIDTT_ATTN_CONTEXT=LONG_CONTEXT,
                    RAPIDTT_ATTN_PREFIX=capacity)
        tensors.append(page_table(g))
    return defs


def delta_hold_batch(g, ctrl, packet, window, holds, coeffs, *, selected=None, values=None,
                     partial=None, kind=0, panels, panel_pages):
    """The packets of a block of `panels` panels into the KV planes, and the windows of all but the last of them saved in
    `holds`, in one launch.

    Core (0,0) multicasts the controls to all cores, by the mailbox of chunk_matrix. Then 160 data movers write the windows,
    half of them on each NoC, and the other 60 the coefficients, IDs, records and carries.
    """
    from . import chunk_matrix
    if not 2 <= panels <= 8 and panels != 16:
        raise ValueError(('invalid delta_hold_batch geometry', panels))
    box = chunk_matrix.mailbox(g)
    tensors = [ctrl, packet, window, coeffs, holds, box]
    if kind >= 1:
        tensors.append(selected)
    if kind >= 2:
        tensors.append(values)
    if kind == 3:
        tensors.append(partial)
    # CB0 holds 2 KiB multicast ctrl table + max(16 KiB ctrl read tmp on core 0, (1+panels)*2 KiB window buffers).
    scratch = max(2048, panels * 256) + (panels + 1) * 2048
    config = _batch_delta_config(g, tensors, values, kind, 1)
    g.op('v41_kv_delta', tensors, [0, panel_pages, panels],
         work=max(220, 160 + panels * 32), scratch=scratch, dual=True,
         defines=config)


def delta_tx_batch(g, ctrl, packet, window, coeffs, selected, values, carry, *, kind, panel_pages, carry_stride):
    """The IDs, records and carries of a lookup block of 16 panels on their way to the other cards, in one launch. The
    windows and coefficients are in the packets already (attention_inputs.prepare_batch)."""
    if kind not in (1, 2, 3):
        raise ValueError(f'no lookup packet of type {kind}')
    tensors = [ctrl, packet, window, coeffs, selected]
    if kind >= 2:
        tensors.append(values)
    if kind == 3:
        tensors.append(carry)
    config = _batch_delta_config(g, tensors, values, kind, 2)
    g.op('v41_kv_delta', tensors, [0, panel_pages, carry_stride],
         work=16 * 32, scratch=8192, dual=True,
         defines=config)


def _fan(group, owner, wires, key, beside=None, along=None, later=()):
    """wires: the packet's buffer on each card of this rank. The owner's hub sends it to all other cards at once. beside, along, later: see Edges.move()."""
    edges, own = group.edges, cards(group)
    if LAYOUT.shards > 1:
        transfers = edges.direct.fan(own,(owner,HUB),wires[HUB],wires,key)
        if key.startswith('tp.qmid') and getattr(group, 'misses', None):
            from . import expert_guess
            expert_guess.across(group.g, owner, edges.direct, transfers)
        edges.move(own,transfers,beside=beside,along=along,later=later)


def _collect(group, owner, key, widths, pieces, dst, cross=None):
    """One leaf packet per host and one compact remote-host packet.

    Hubs interleave rows in one DMA op. Padding exists only at packet ends,
    including odd B and the asymmetric head; offsets are global column order.
    cross: what takes the packet to the other host, (graph, sender, packet), if it is not Edges.across.
    """
    g, p = group.g, group.peer
    b, rank = g.batch, g.rank
    n0, n1 = (*of_rank(widths,rank), 0)[:2]
    remote = sum(of_rank(widths,1-owner)) if LAYOUT.ranks > 1 else 0
    key = 'tp.collect.'+key
    wire = pieces[0]        # without a leaf nothing is read of it
    if p is not None:
        wire = g.temp((key,n1),wire_pages(b,n1),PITCH//4)
        group.edges.between(p,g,pieces[1],wire,key)
    args = [n0,n1,0,0]
    ts = [pieces[0],wire]
    if remote:
        pair = g.temp((key,'pair',remote), wire_pages(b,remote), PITCH//4)
        cross = cross or partial(group.edges.across,key=key)
        if rank == owner:
            cross(g,1-owner,pair)
            ts.append(pair)
            # The last word: do the columns of the other rank come first?
            args[2:] = remote,LAYOUT.shard(1-owner,HUB) < LAYOUT.shard(owner,HUB)
        else:
            dst = pair
    total = b*sum(args[:3])
    if total%1024 or any(width%1024 for width in widths):
        raise ValueError('unaligned TP4 column return')
    args.append(dst.buffer_page_size())
    if len(ts)==2:
        args.insert(0,0)  # graph_arg(3) is unused unless a remote pair arrives
    g.op('v41_columns_join',ts+[dst],args,work=total//1024,scratch=16384,dual=True)
    if rank != owner:
        cross(g,rank,pair)


def slices(batch, slot_group=0):
    """Balanced contiguous attention panels, never splitting a speculative slot."""
    unit = slot_group or 1
    if not 1 <= batch <= MAX_BATCH or not 1 <= unit <= 6 or batch % unit:
        raise ValueError('invalid TP panel geometry')
    left, cap = batch // unit, 8 // unit
    off = 0
    while left:
        count = (left + cap - 1) // cap
        take = min(cap, (left + count - 1) // count) if unit > 1 else min(cap, left)
        yield off, take * unit
        left -= take
        off += take * unit


def row_graph(c, rows):
    """A private scratch namespace on the parent's storage, op list and command queue."""
    q = shallow_copy(c)
    q.batch, q.locals, q.ctrl = rows, {}, None
    q._dsa_leaders = set()
    return q


def slice_copy(c, src, dst, *, start=0, dest=0, pages=None, controls=False):
    pitch = src.buffer_page_size()
    pages = c.batch if pages is None else pages
    if (pitch != dst.buffer_page_size() or start + pages > src.shape[0] or dest + pages > dst.shape[0]
            or pitch % 64 or (controls and pitch != 1024)):
        raise ValueError('invalid TP panel copy')
    block = PITCH
    while pitch % block:
        block //= 2
    c.op('v41_rows_slice', [src, dst], [pitch, block, start, dest], work=pages*pitch//block,
         scratch=block, defines={'RAPIDTT_SLICE_CTRL': 1} if controls else None, dual=True)


def precompute(group, layer, src=None):
    """The second n-gram projection on the leaves, during the layers before it needs the result. Without leaves, when it does."""
    from .l1_slab import precompute as band
    g, p = group.g, group.peer
    first, last = MODEL.ngram_layers
    owner = g.rank == LAYOUT.ngram_rank
    if p is None:
        if layer == first:
            group.ngram14 = src
        elif layer == last:
            dst = g.temp('engram.kv', g.batch, MODEL.ngram_kv_dim) if owner else None
            linear(group, LEAF_ENGRAM, group.ngram14, dst, LAYOUT.ngram_rank)
            del group.ngram14
            return dst
        return
    if g.batch <= 8:
        return band(group, layer, src)
    if layer == first:
        group.ngram14_panels = []
        for off, b in slices(g.batch):
            sub = SimpleNamespace(g=row_graph(g, b), peer=row_graph(p, b), edges=group.edges)
            x = None
            if owner:
                x = sub.g.bf16(b, MODEL.ngram.width)
                slice_copy(sub.g, src, x, start=off)
            band(sub, layer, x)
            group.ngram14_panels.append((off, sub))
    elif first < layer <= last:
        dst = g.temp('engram.kv', g.batch, MODEL.ngram_kv_dim) if layer == last and owner else None
        for off, sub in group.ngram14_panels:
            sub.g.layer = sub.peer.layer = layer
            out = band(sub, layer)
            if dst is not None:
                slice_copy(sub.g, out, dst, dest=off)
        if layer == last:
            del group.ngram14_panels
        return dst


def _whole_box(c):
    """The mailbox of the products on all cores, whose lines nothing else uses (weight_stream.descriptor)."""
    from . import l1_slab
    return l1_slab.slab(c,'ngram14.cast',512) if c.card else l1_slab.slab(c)+l1_slab.TREE


def _linear_part(c, src, key, k, n, ptr, into=None):
    """The product of a card. into: (rows, stripes ahead, stripes of a row) if its columns belong straight into rows of all of them."""
    b = c.batch
    wire = bool(c.card) and into is None
    shape = (wire_pages(b, n*4), PITCH//4) if wire else (b, n)
    y = into[0] if into else c.temp('tp.output.'+key, *shape)
    if b > 8:
        if into:
            raise ValueError('more rows than one product has')
        # Gather full quarters only once. Engram has 12.5 wire pages per
        # row. The first eight rows end on a page boundary even for odd B.
        for off, rows in slices(b):
            q = row_graph(c, rows)
            x = q.bf16(rows, k)
            slice_copy(q, src, x, start=off)
            part = _linear_part(q, x, key, k, n, ptr)
            dest = wire_pages(off, n*4) if wire else off
            slice_copy(q, part, y, dest=dest, pages=part.shape[0])
    else:
        pipeline = choose('projection.linear', rows=b) == 'pipeline'
        _project(c, (n,k,1,LINEAR), src, _jobs(c,(ptr,0,0)), y, ptr, _whole_box(c) if pipeline else 0, None, wire=wire, quarter=pipeline,
                 among=into and into[1:])
    return y


def linear_parts(group, name, x, owner, into=None):
    """The product of BF16 rows with every card's columns: rows on the hub, linear pages for the socket on the leaf. into: for each card of the rank what _linear_part() takes."""
    g, own = group.g, cards(group)
    stripes = partition(name)
    key = 'head' if name == 'output.weight' else 'engram'
    k = MODEL.hidden if key == 'head' else MODEL.ngram.width
    xs = [x if (c.rank,c.card) == (owner,HUB) else c.buffer('tp.input.'+key,g.batch,k,c.tt.bfloat16) for c in own]
    if LAYOUT.shards > 1:
        # The other cards have waited since their last experts.
        _fan(group,owner,xs,key,beside=lambda c,_: weight_prefetch.whole(c,name))
    return [_linear_part(c, src, key, k, stripes[LAYOUT.shard(c.rank,c.card)]*32, c.dev.pinned[entry(name,c.card)][-1], place)
            for c, src, place in zip(own, xs, into or [None]*len(own))]


def linear_rows(group, name, x, dst, owner, beside):
    """linear() for up to eight rows: every card writes its columns straight into the rows of the owner's hub. dst: these, None on the other host. beside: gives what the hub does while it
    waits, as for Edges.move()."""
    check(group, name)
    own, direct, split = cards(group), group.edges.direct, partition(name)
    first, b = np.cumsum((0,*split)).tolist(), group.g.batch
    ys = linear_parts(group, name, x, owner, [(dst, first[LAYOUT.shard(c.rank,c.card)], first[-1]) if (c.rank,c.card) == (owner,HUB) else
                                              (c.temp('tp.columns',b,split[LAYOUT.shard(c.rank,c.card)]*32), 0, split[LAYOUT.shard(c.rank,c.card)]) for c in own])
    back = []
    for shard, n in enumerate(split):
        if (card := divmod(shard,LAYOUT.cards)) != (owner,HUB):
            back.append(direct.one(own, card, (owner,HUB), ys[card[1]], Place.there(b, first[-1]*128, first[shard]*128, n*128, tensor=dst), 'tp.columns'))
    for c in own:
        if sends := [t for t in back if t and t.way.sender == (c.rank,c.card)]:
            direct.send(c, *sends)
    if group.g.rank == owner:
        op = beside(group.g, ())
        direct.wait(group.g, *back, op=op, tells=bool(op))


def linear(group, name, x, dst, owner, *, before_collect=None):
    """Exact Engram and vocab: BF16 input broadcast, full FP32 output gather.

    before_collect: appends work of the draft model to the owner's queue, behind its own quarter and before it waits for the
    other cards' (no socket and no buffer of the target)."""
    check(group, name)
    stripes = partition(name)
    if 0 in stripes:
        raise ValueError(f'{name} is not divided over all cards')
    key = 'head' if name == 'output.weight' else 'engram'
    ys = linear_parts(group, name, x, owner)
    if before_collect is not None:
        before_collect()
    if LAYOUT.shards > 1:
        _collect(group,owner,key,[s*128 for s in stripes],ys,dst)
    else:
        group.g.copy(ys[HUB],dst)


def with_compressor(layer, rows):
    """Does the owner compute Q_b in the launch of the compressor of a source layer, on the cores that this leaves free?"""
    return layer in MODEL.sources and rows >= 6


def query_order(c, layer):
    """What goes first in the attention of a layer: spec/kernels.py."""
    look = MODEL.layers[layer].mixer.lookup
    return choose('attention.query', rows=c.batch, lookup=look is not None and look.selector == layer, alone=LAYOUT.shards == 1, whole=c.shares)


def beside_send(c, layer):
    """Does the owner compute its Q_b in the launch that sends the result of Q_a? Then Q_b is on the eight rows of cores below those that send."""
    return LAYOUT.shards > 1 and tile_m(c.batch) == 8 and query_order(c,layer) == 'packet'


def _qkv(group,prefix,merged,packet,tail,prepare,order):
    """Q_a and the new keys and values on the owner, and Q_b on every card."""
    own = cards(group)
    g = own[HUB]
    owner = LAYOUT.layer_rank(g.layer)
    b, m, k = g.batch, tile_m(g.batch), ATT.q_rank
    a = g.dev.pinned[prefix+'attn_q_a.weight'][-1] if owner == g.rank else 0
    page = None if order == 'apart' else PITCH
    shape = midtile_shape(QKV[0], m, page) if m > 1 else (1, k)
    src = packet if order == 'packet' else [c.buffer('tp.qmid',*shape,c.tt.bfloat16) for c in own]
    ptrs = [g.dev.pinned[entry(prefix+'attn_q_b.weight',c.card)][-1] for c in own]
    jobs = [_jobs(c,(0 if c.card else a,ptrs[c.card],0)) for c in own]
    boxes = [expert_mailbox(c) for c in own]
    alone = LAYOUT.shards == 1          # nobody waits for a packet
    def project(c,box=None,**place):
        i = c.card
        return _project(c,QB_CARD,src[i],jobs[i],merged[i],ptrs[i],box or boxes[i],page,tail=tail,l1=c.tp_l1,**place)
    along, later = None, ()
    if g.rank == owner:
        _project(g,QKV[0],group.activation,jobs[0],src[0],a,boxes[0],page,merged[0],tail=tail,
                 qa=g.next_a)
        g.next_a,g.last_a=0,g.next_a
        if beside_send(g,g.layer):
            from . import l1_slab
            along = partial(project,g,box=l1_slab.slab(g)+l1_slab.LOW,rect=LOW)
    if page:
        # The Q_a producer already has all inputs for the owner-only prepare
        # and learned ranking. Append those records to this very same packet.
        wires = src
        if order == 'packet' and beside_send(g,g.layer):
            # But nobody needs them before he has computed Q_b. So they are made in the launch that sends the result of Q_a, on the cores above the owner's Q_b, and leave behind it.
            first, direct = src[HUB].shape[0]-tail, group.edges.direct
            wires, rest = [Place.of(x,rows=first) for x in src], [Place.of(x,row=first) for x in src]
            later = direct.fan(own,(owner,HUB),rest[HUB],rest,'tp.records',after=2*b)
            if g.rank == owner:
                from .l1_slab import both
                ways = {t.way.side: t.way for t in later}.values()
                busy = {core for way in ways for core in way.lanes}
                made = prepare(cells=[(x,y) for y in range(LOW[2]) for x in range(LOW[0]) if (x,y) not in busy],tells=[direct.maker(g,way) for way in ways])
                q_b, along = along, lambda: both(g,q_b(),made)
            else:
                prepare()
        elif order == 'packet':
            prepare()
        # The other cards have waited since their last experts, and still do until the owner has computed Q_a: time for the weights of their three products.
        if not alone:
            _fan(group,owner,wires,'tp.qmid.packet' if later else 'tp.qmid',beside=lambda c,_: weight_prefetch.beside(c),along=along,later=later)
    elif not alone:
        # B1/B2: 2560/5120 live bytes; never consume wire padding.
        size = m*k*2
        wire = [c.temp('tp.qwire', wire_pages(1,size), PITCH//4) for c in own]
        if g.rank == owner:
            copy(g, src[0], wire[0], width=size, count=size)
        _fan(group,owner,wire,'tp.qmid')
        for c in own:
            if c.card or g.rank != owner:
                copy(c,wire[c.card],src[c.card],width=size,count=size)
    if order == 'split':
        # Every card has its part of the queries of the index first (index_quarters.query_start). Then the others compute Q_b, and so does the owner until their parts are
        # there, or beside the compressor of a source layer.
        beside = g.rank == owner and with_compressor(g.layer,b)
        if beside:
            from . import l1_slab
            g.qb_compress = project(g,box=l1_slab.slab(g)+l1_slab.QB,rect=(7,10))
        prepare(lambda c: None if beside and c is g else project(c))
        _fan(group,owner,packet,'tp.delta')
    elif order in ('beside','before'):
        # Both leaves and the non-owner hub can start Q_b before the first
        # scan.delta receive. Also issue the owner stripe on a separate
        # rectangle inside a prefix command when possible.
        for c in own:
            if c.card or g.rank != owner:
                project(c)
        # A source's BF16 value/gate stream is a single 32/16-worker
        # projection; rerankers have an independent final SFPU key root.
        # Keep Q_b on its original full grid for every other case.
        source = g.layer in MODEL.sources
        spatial = g.rank==owner and order == 'beside'
        if spatial:
            from . import l1_slab
            op=project(g,box=l1_slab.slab(g)+(l1_slab.QB if source else l1_slab.TREE),rect=(7,10) if source else (11,8))
            if source:g.qb_compress=op
            else:g.qb_tree=op
        prepare()
        if spatial and (getattr(g,'qb_compress',None) or getattr(g,'qb_tree',None)):
            raise ValueError('missing Q_b partner')
        if not alone:
            _fan(group,owner,packet,'tp.delta')
        if g.rank == owner and not spatial:
            project(g)
    else:
        for c in own:
            coming = [t for t in later if t.way.receiver == (c.rank,c.card)]
            if coming and spread(QB_CARD,8,c.weight_width(ptrs[c.card]),cast=True,tp_l1=True):
                group.edges.direct.wait(c,*coming,op=project(c,alone=False))        # the core that waits has nothing to do in Q_b
            elif not (along and c is g):
                project(c)
                if coming:
                    group.edges.direct.wait(c,*coming)
        if not page:
            prepare()
            if not alone:
                _fan(group,owner,packet,'tp.delta')


def _merge(g, first, second, out):
    """Join two buffers in runs of 2 KiB."""
    pitch = first.buffer_page_size()
    _dual_op(g, 'v41_halves_join', [first,second,out], [pitch,out.buffer_page_size()],
             work=2*first.shape[0]*pitch//PITCH, scratch=PITCH)


def _grouped(group, heads, prefix):
    """O_a on every card for its heads, then O_b, on every card a part of its columns. That needs all columns of O_a: every card writes its own into the
    memory of all others, and the columns of O_b into the rows of the owner."""
    own, edges, direct = cards(group), group.edges, group.edges.direct
    g, owner = own[HUB], (LAYOUT.layer_rank(group.g.layer),HUB)
    b, m = g.batch, tile_m(g.batch)
    boxes = [expert_mailbox(c) for c in own]
    # All columns of O_a: one row, or tiles of m of them. What a card has of them is a stretch of the row, or of the pages.
    every, some, bf16 = OUTPUT[0][0]//32, OA_CARD[0]//32, g.tt.bfloat16
    full = [c.buffer('tp.full',*((1,every*32) if b == 1 else (wire_pages(m,every*64),PITCH//2)),bf16) for c in own]

    def part(x, shard):
        if b == 1:
            size = every*64//LAYOUT.shards
            return Place.of(x,shard*size,size)
        pages = x.shape[0]//LAYOUT.shards
        return Place.of(x,row=shard*pages,rows=pages)
    a, y = (prefix+f'attn_output_{role}.weight' for role in 'ab')
    jobs = []
    for c in own:
        ptr = c.dev.pinned[entry(a,c.card)][-1]
        jobs.append(_jobs(c,(ptr,c.dev.pinned[entry(y,c.card)][-1],0)))
        _project(c,OA_CARD,heads[c.card],jobs[-1],full[c.card],ptr,boxes[c.card],PITCH,l1=c.tp_l1,among=(LAYOUT.shard(c.rank,c.card)*some,every))
    if LAYOUT.shards > 1:
        # Meanwhile the GDDR brings the weights of O_b and of the router, if there was no time for them before.
        edges.gather(own,[[part(x,shard) for shard in range(LAYOUT.shards)] for x in full],'tp.full',beside=weight_prefetch.rest)
    # On the owner's hub the gates of the residual streams share the launch of O_b, if there are cores for both. They look at the streams, not at the attention.
    beside = g.rank == owner[0] and getattr(group,'hc_on_owner',False) and hasattr(group,'pending_hc') and OB_CARD[0] == 40*32
    first = np.cumsum((0,*OB_STRIPES)).tolist()
    parts = [group.y if (c.rank,c.card) == owner else c.temp('tp.out_b',b,OB_STRIPES[LAYOUT.shard(c.rank,c.card)]*32) for c in own]
    for c, x, job, out in zip(own,full,jobs,parts):
        shard = LAYOUT.shard(c.rank,c.card)
        op = _project(c,(OB_STRIPES[shard]*32,OUTPUT[1][1],1,SECOND),x,job,out,c.dev.pinned[entry(y,c.card)][-1],boxes[c.card],PITCH,
                      among=(first[shard],first[-1]) if out is group.y else None,alone=not (beside and c is g))
        if op:
            from .hyper_order import join
            from .l1_slab import combine
            g.vector_wire, g.vector_beside = partial(combine,g,op), True
            join(group)
            if hasattr(g,'vector_wire'):
                raise ValueError('missing HC join')
    back = [direct.one(own,card,owner,parts[card[1]],Place.of(group.y,first[shard]*128,OB_STRIPES[shard]*128),'tp.out_b')
            for shard in range(LAYOUT.shards) if (card := divmod(shard,LAYOUT.cards)) != owner]
    for c in own:
        if sends := [t for t in back if t and t.way.sender == (c.rank,c.card)]:
            direct.send(c,*sends)
    if not back or g.rank != owner[0]:
        return
    if getattr(group,'hc_on_owner',False) and not beside:
        # The launch that computes the gates ends when the columns are there, too.
        from .hyper_order import join
        g.vector_wire = lambda op: direct.wait(g,*back,op=op)
        join(group)
        if hasattr(g,'vector_wire'):
            raise ValueError('missing HC join')
    else:
        direct.wait(g,*back)


def _slab(c):
    """One real worker-L1 allocation per card, shared by all widths/traces.

    Commands run on that card's single CQ, so panels can live over the
    selector + all its followers. No worker polls another worker's CB.
    """
    from .weight_stream import host_u32
    tt = c.tt
    if 'tp4.l1' not in c.weights:
        grid = c.device.compute_with_storage_grid_size()
        if (grid.x, grid.y) != (11, 10):
            raise ValueError('TP4 attention requires an 11x10 worker grid')
        data = np.zeros((110*SLAB_PAGES, 1024), np.uint32)
        cfg = tt.create_sharded_memory_config(
            data.shape, tt.CoreGrid(y=10, x=11), tt.ShardStrategy.HEIGHT,
            orientation=tt.ShardOrientation.ROW_MAJOR)
        c.weights['tp4.l1'] = host_u32(tt, data).to(c.device, cfg)
    return c.weights['tp4.l1']


def _local_heads(c, spec, coeffs, window, history, reuse, out):
    """The heads of a card, from the results of Q_b in L1 to the input of O_a, in L1 too."""
    from .index import program
    from .record_values import decode
    from .attention_softmax import softmax
    from .attention_inputs import output
    from .attention_products import _PITCH, _product
    slab = _slab(c)
    recent = ATT.window//32     # KV panels without a selection
    chunks = _PITCH if history else recent
    config = {**spec.config, 'RAPIDTT_TP':'1', 'RAPIDTT_ATT_L1':str(tile_m(c.batch)),
              'RAPIDTT_TILED_PITCH':str(_PITCH), 'RAPIDTT_TILED_CHUNKS':str(chunks)}
    if PARTS > 1:
        config['RAPIDTT_PARTS'] = str(PARTS)
    if history and not reuse:
        decode(c, history[0], history[1], slab, config)
    # RoPE tasks span all heads/rows. A second independent task space
    # streams 32x128 windows and selected records through the tilizer.
    panels = recent if reuse else chunks
    sinks = c.input(f'blk.{c.layer}.attn_sinks.weight')
    # With 13 cores per row only one part fits. On two cards the ordinary layers can afford the shorter
    # attention; on a single card the experts need this time to arrive from host RAM.
    split = c.batch > 6 and PARTS == 2 and not spec.lookup
    if choose('attention.heads', rows=c.batch, parts=1 if split else PARTS) == 'crush':
        from .attention_heads import attention
        for piece in range(PARTS if c.batch > 6 else 1):
            attention(c,slab,sinks,config,coeffs,window,panels,piece)
        return
    width = 4
    header = c.tt.uint32, 64, 2
    fp = c.tt.float32
    for piece, part in enumerate(LAYOUT.parts_of(c.rank,c.card)):
        # Every part finds the keys and values that the first one puts into L1.
        groups, where = 0 if piece else panels, [piece] if PARTS > 1 else []
        program(c,'v41_rope_keys',[c.ctrl,coeffs,window,slab],
                work=c.batch*(16+groups*(16//width)), unpack=(0,), args=[*where, positions(c)],
                buffers={0:(fp,4096,2),1:(fp,4096,2*width),8:header,9:header,16:(fp,4096,2),17:(fp,4096,2*width)},
                config={**config,'RAPIDTT_DSA_INVERSE':0,'RAPIDTT_PANEL_GROUPS':groups,
                        'RAPIDTT_PANEL_TILES':width})
        _product(c, slab, None, None, config, qk=True)
        softmax(c, sinks, slab, config, part)
        _product(c, slab, None, None, config, qk=False)
        output(c, slab, out, config, where)


def qdsao(group, prefix):
    g = group.g
    if g.batch <= 8:
        return _qdsao(group, prefix)
    # The selector IDs, L20 blocks and compact rerank planes survive to
    # follower layers. Only the L1 slab is shared between these panels.
    if not hasattr(group, 'attn_panels'):
        _controls(group)
        group.attn_panels = []
        sg = int(getattr(g, 'slot_group', 0) or 0)
        for off, b in slices(g.batch, sg):
            subs = [row_graph(c, b) for c in cards(group)]
            solo = 2 <= sg <= 6 and b == sg
            for parent, sub in zip(cards(group), subs):
                sub.control_start = off
                sub.ctrl = sub.empty(b, 256)
                slice_copy(sub, parent.ctrl, sub.ctrl, start=off, controls=True)
                sub.slot_group, sub.solo_slot = sg, solo
            q, r = (*subs, None)[:2]
            panel = SimpleNamespace(g=q, peer=r, edges=group.edges, solo_slot=solo,
                                    small_index=getattr(group, 'small_index', False),
                                    scan4=getattr(group, 'scan4', False),
                                    activation=q.bf16(b, 5120), x=q.empty(b, 5120), y=q.empty(b, 5120))
            group.attn_panels.append((off, panel))
    g._dsa_leaders = set()
    for off, panel in group.attn_panels:
        q = panel.g
        for c in cards(panel):
            c.layer = g.layer
        q._dsa_leaders.clear()
        if g.rank == LAYOUT.layer_rank(g.layer):
            slice_copy(q, group.activation, panel.activation, start=off)
            slice_copy(q, group.x, panel.x, start=off)
        _qdsao(panel, prefix)
        q._dsa_leaders.clear()
        if g.rank == LAYOUT.layer_rank(g.layer):
            slice_copy(q, panel.y, group.y, dest=off)


def _qdsao(group, prefix):
    """Each card owns consecutive heads from Q_b through grouped O_a."""
    from .index import _prefix
    from .kv_plan import LONG_CONTEXT, SLOTS as slots, plan, plane_rows
    from .attention_inputs import prepare
    own = cards(group)
    g = own[HUB]
    b, owner, alone = g.batch, LAYOUT.layer_rank(g.layer), LAYOUT.shards == 1
    for role in ('attn_q_b','attn_output_a','attn_output_b'):
        check(group,prefix+role+'.weight')
    if any((c.context,c.slots,c.layer) != (LONG_CONTEXT,slots,g.layer) for c in own):
        raise ValueError('sharded DSA requires matching configured slots on official 1M graphs')
    if not hasattr(g,'_dsa_leaders'):       # lookups of this step whose selection and records are on the cards
        g._dsa_leaders = set()
    _controls(group)
    spec = plan(g.layer, b)
    # Keep the Q_a/KV tail ABI. Each Q_b writes just [0,8192).
    merged = [c.temp('attn.merged', b, 34560) for c in own]
    kind,pages = delta_layout(spec)
    short, far = (getattr(group,flag,False) for flag in ('small_index','scan4'))
    if short and far:
        raise ValueError('conflicting TP4 index geometry')
    solo_slot = bool(getattr(group, 'solo_slot', False) or getattr(g, 'solo_slot', False))
    for c in own:
        c.tp_l1 = _slab(c).buffer_address()
        c.solo_slot = solo_slot
    g.index_scan = choose('index.scan', short=short, far=far)
    order = query_order(g, g.layer)
    offset = tile_m(b)*ATT.q_rank*2//PITCH if order == 'packet' else 0
    # What the other cards need besides Q_a. Without them nothing travels: the owner has it all in its own buffers.
    packet = [None] if alone else [c.buffer(('tp.delta',kind),offset+pages,PITCH//2,c.tt.bfloat16) for c in own]
    windows = [c.cache(f'attn.window.{g.layer}',slots*160,512) for c in own]
    coeffs = [c.temp('dsa.q_coeffs',b,128) for c in own]
    history = [[] for c in own]
    for i,c in enumerate(own):
        if spec.source is not None:
            history[i] = [c.cache(f'attn.global.{spec.source}',plane_rows(spec.capacity),spec.value_words),
                          c.temp('attn.selected',b,MODEL.index.keep)]
    # All ranks build the same layer sequence, including standalone endpoint
    # fragments. A follower may reuse only a same-Group leader's live panels.
    reuse = not spec.lookup and spec.selector in g._dsa_leaders
    scan = g.index_scan == 'cards' and spec.layer == spec.source
    def publish(meanwhile=None, **beside):
        """beside: for the records of the queries, keys and values in a launch with something else (attention_inputs.prepare). Then this gives what append() takes."""
        nonlocal reuse
        qr = made = None
        if owner == g.rank:
            qr = g.temp('attn.qr',b,ATT.q_rank) if spec.lookup else None
            made = prepare(g,merged[0],None,qr,windows[0],spec.config,fan=packet[0],offset=offset,**beside)
        if order == 'split':
            from .index_quarters import query_start
            g.tp_index_finish = query_start(group,spec,qr,meanwhile)
        if owner == g.rank:
            history[0],reuse = _prefix(g,spec,group.x,qr,group.activation,group if scan else None)
            if not alone:
                _delta(g,packet[0],windows[0],coeffs[0],history[0],kind,offset)
        elif spec.lookup:
            if scan:
                from .index_quarters import full
                full(group,spec,None)
            g._dsa_leaders.add(spec.selector)
        return made
    _qkv(group,prefix,merged,packet,pages if offset else 0,publish,order)
    heads = []
    for i,c in enumerate(own):
        if i or owner != g.rank:
            _delta(c,packet[i],windows[i],coeffs[i],history[i],kind,offset)
        heads.append(c.buffer('attn.heads',b*OA_CARD[2],OA_CARD[1],c.tt.bfloat16))
        _local_heads(c,spec,coeffs[i],windows[i],history[i],reuse,heads[i])
    _grouped(group,heads,prefix)
