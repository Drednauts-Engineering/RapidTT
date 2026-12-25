"""The FP32 products of a lookup that four cards share: the queries of a block, a quarter on each card, and the head
weights of a chunk, by the card that owns the rows.
"""
import numpy as np
from . import parallel, chunk_index_keys, chunk_send
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .chunk_edges import sides
from .chunk_index_keys import HEAD_WEIGHTS, QUERY, RANKED_FROM
from .chunk_views import Panel
from .graph import KERNELS, _source


def packed(q, name):
    """The hub's resident FP32 projection of a lookup layer, packed for v41_chunk_index_products_io.cpp."""
    key = ('vector', name)
    if key not in q.weights:
        q.weights[key] = q.const(pack(q.dev.weight(name)))
    return q.weights[key]


def pack(w):
    """The packed FP32 layout of v41_chunk_index_products_io.cpp: rows = strips x K blocks of 1024 words."""
    n, k = w.shape
    raw = np.ascontiguousarray(w, np.float32).reshape(n//4, 4, k//256, 16, 2, 4, 2)
    return raw.transpose(0, 2, 1, 3, 6, 5, 4).reshape(-1, 1024).view(np.uint32)


def project(q, inputs, outputs, n, k, *, first, ctrl, weight, x_page2k=False):
    """y = x . W^T in the FP32 dot order of the decoder: the queries of 128 rows, or the head weights of all rows of a card.
    x_page2k: the rows come in one packet of 2 KiB pages, as they crossed the wire. Rows before `first` are dead."""
    b, tt = q.batch, q.tt
    grid = q.device.compute_with_storage_grid_size()
    xcast, wcast = (n, k) == QUERY and b == 128, (n, k) == HEAD_WEIGHTS and b >= 128
    if (not xcast and not wcast or x_page2k and not xcast or (grid.x, grid.y) != (11, 10) or b != 32*len(outputs) or
            any(tuple(y.shape) != (32, n) for y in outputs) or first not in RANKED_FROM or tuple(ctrl.shape) != (32, 256) or
            tuple(weight.shape) != (n//4*(k//256), 1024)):
        raise ValueError('invalid split Indexer shape')
    if x_page2k:
        if len(inputs) != 1 or tuple(inputs[0].shape) != (b*k//512, 512) or inputs[0].buffer_page_size() != 2048:
            raise ValueError('invalid split Indexer packet')
    elif len(inputs) != len(outputs) or any(tuple(x.shape) != (32, k) for x in inputs):
        raise ValueError('invalid split Indexer input')
    strips, blocks = n//4, k//256
    # Queries: all rows at once, X broadcast along the rows. Head weights: four rows per bank, the weight resident.
    rows = 128 if xcast else 4
    banks = b//rows
    gx, gy = grid.x, grid.y
    workers = gx*gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx-1, gy-1))])
    slab, sync = parallel._slab(q), chunk_index_keys._sync(q)
    args = [t.buffer_address() for t in (weight, sync, ctrl, *inputs, *outputs)]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for t in range(workers):
        data[t % gx][t//gx] = [t, 1, workers if xcast else 1, *args]
        math[t % gx][t//gx] = [t, 1, workers if xcast else 1]
    cb0_tiles = (1 if xcast else 3) * (rows//4*blocks)
    cb1_tiles = 8*blocks if xcast else strips*blocks
    defs = {'CHUNK_INDEX_K': blocks, 'CHUNK_INDEX_STRIPS': strips, 'CHUNK_INDEX_ROWS': rows,
            'CHUNK_INDEX_BANKS': banks, 'CHUNK_PANELS': b//32, 'CHUNK_X_TENSORS': len(inputs),
            'CHUNK_INDEX_X_PAGE2K': int(x_page2k),
            'RAPIDTT_INDEX_FIRST': first,
            'CHUNK_INDEX_XCAST': int(xcast), 'CHUNK_INDEX_WCAST': int(wcast),
            'CHUNK_INDEX_GX': gx, 'CHUNK_INDEX_GY': gy, 'CHUNK_INDEX_WORKERS': workers}
    access = tt.TensorAccessorArgs(weight).get_compile_time_args()
    def kernel(side, cfg):
        path, rev = _source('v41_chunk_index_products_compute' if side is None else 'v41_chunk_index_products_io')
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, config=cfg,
           compile_time_args=access if side is not None else [], runtime_args=data if side is not None else math,
           compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side or 0)),
                                                        *((a, str(v)) for a, v in defs.items())])
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                     dst_full_sync_en=True, math_approx_mode=False)
    u = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [u.UnpackToDestFp32]*2+[u.Default]*62
    kernels = [kernel(0, tt.ReaderConfigDescriptor()), kernel(1, tt.WriterConfigDescriptor()), kernel(None, cfg)]
    def cb(i, size, count, dtype):
        return tt.CBDescriptor(size*count, cores, [tt.CBFormatDescriptor(i, dtype, size)])
    cbs = [cb(i, 4096, count, tt.float32) for i, count in ((0, cb0_tiles), (1, cb1_tiles), (16, 16))]
    cbs.extend(cb(i, 64, 1, tt.uint32) for i in (8, 9))
    cbs.extend(cb(i, 64, 4, tt.uint32) for i in (10, 11))
    cbs.append(cb(12, 64, 2, tt.uint32))
    q.append(tt.generic_op, [weight, *inputs, *outputs, slab, ctrl, sync], tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def _repage_1k(g, src, dst, *, total_bytes):
    """Dual-RISC double-buffered pipelined repage (replaces 256 B stop-and-wait v41_copy)."""
    sp, dp, chunk = src.buffer_page_size(), dst.buffer_page_size(), 1024
    if sp % chunk or dp % chunk or total_bytes % chunk:
        raise ValueError(f'unaligned repage_1k: {sp} -> {dp}, total={total_bytes}')
    work = total_bytes // chunk
    g.op('v41_chunk_index_products_io', [src, dst], [sp, dp, chunk], work=work, scratch=16 * chunk,
         defines={'CHUNK_INDEX_REPAGE': 1}, dual=True)


def _repage_128_2k(g, src, dst, *, pages, unpack):
    """Dual-RISC double-buffered 16x128 B <-> 2048 B repage (replaces 128 B stop-and-wait v41_copy)."""
    sp, dp = src.buffer_page_size(), dst.buffer_page_size()
    exp = (2048, 128) if unpack else (128, 2048)
    if (sp, dp) != exp:
        raise ValueError(f'bad repage_128_2k pages: {sp} -> {dp}, unpack={unpack}')
    g.op('v41_chunk_index_products_io', [src, dst], [sp, dp, int(unpack)], work=pages, scratch=16 * 1024,
         defines={'CHUNK_INDEX_REPAGE': 2}, dual=not unpack)


def queries(groups, chunk, spec):
    """Each card projects the queries of its quarter of the block: chunk.chunk_qbuf, which chunk_index_four ranks where it is.
    The owner's hub, which has Q_a's output of all 16 panels, sends three packets of equal size over the 2x2 torus:
      Round 1: LOCAL[0] (Q3 -> owner leaf) piped with WIDE[owner] (Q2 -> other hub).
      Round 2: LOCAL[0] (Q1 -> owner leaf), piped on the owner's leaf with WIDE[owner] (Q3 -> other leaf)."""
    tp2 = chunk.chunk_shares
    g, p, E = chunk.g, chunk.peer, chunk.edges
    owner = LAYOUT.layer_rank(spec.layer)
    own, far = sides(owner)
    start = MODEL.layers[spec.layer].mixer.lookup.ranked_from
    n = len(groups); q4 = n//LAYOUT.shards
    if n != 16: raise ValueError('four-way Indexer needs 16 panels')
    pages = 32*q4*QUERY[1]//512
    hub, leaf = chunk.make(0, 32*q4), chunk.make(1, 32*q4)
    u32 = g.tt.uint32
    outl = leaf.buffer('ranking.q.leaf', 32*q4, QUERY[0], u32)
    qrl = leaf.buffer('ranking.qr.p2k', pages, 512, u32)
    if g.rank == owner:
        if any(a.chunk_qr.buffer_address() != Panel(tp2.qr, i, n).buffer_address() for i, a in enumerate(groups)):
            raise ValueError('split Indexer needs the contiguous block of qr panels')
        p123 = g.temp('ranking.qr.p123', 3*pages, 512)
        relay = leaf.temp('ranking.qr.tmp', pages, 512)
        _repage_1k(g, Panel(tp2.qr, 1, LAYOUT.shards), p123, total_bytes=3*pages * 2048)
        p1, p2, p3 = Panel(p123, 0, 3), Panel(p123, 1, 3), Panel(p123, 2, 3)
        tx, rx = E.local[0, 2048]
        r1 = chunk_send.program(g, tx, p3, own[HUB], own[LEAF], defer=True)
        chunk_send.program(g, E.host[HUB, owner], p2, own[HUB], far[HUB], pipe=r1)
        chunk_send.program(p, rx, relay, own[HUB], own[LEAF])
        chunk_send.program(g, tx, p1, own[HUB], own[LEAF])
        r2 = chunk_send.program(p, rx, qrl, own[HUB], own[LEAF], defer=True)
        chunk_send.program(p, E.host[LEAF, owner], relay, own[LEAF], far[LEAF], pipe=r2)
        project(leaf, [qrl], [Panel(outl, i, q4) for i in range(q4)], *QUERY,
                first=start, ctrl=groups[2*q4-1].peer.ctrl, weight=tp2.w, x_page2k=True)
        project(hub, [a.chunk_qr for a in groups[:q4]], [a.g.temp('attn.query', 32, QUERY[0]) for a in groups[:q4]],
                *QUERY, first=start, ctrl=groups[q4-1].g.ctrl, weight=packed(g, f'blk.{spec.layer}.indexer.attn_q_b.weight'))
        chunk.chunk_qbuf = {0: None, 1: outl}
    else:
        qrh = g.buffer('ranking.qr.p2k', pages, 512, u32)
        outh = g.buffer('ranking.q.r', 32*q4, QUERY[0], u32)
        chunk_send.program(g, E.host[HUB, owner], qrh, own[HUB], far[HUB])
        chunk_send.program(p, E.host[LEAF, owner], qrl, own[LEAF], far[LEAF])
        project(leaf, [qrl], [Panel(outl, i, q4) for i in range(q4)], *QUERY,
                first=start, ctrl=groups[n-1].peer.ctrl, weight=tp2.w, x_page2k=True)
        project(hub, [qrh], [Panel(outh, i, q4) for i in range(q4)],
                *QUERY, first=start, ctrl=groups[3*q4-1].g.ctrl, weight=tp2.w0, x_page2k=True)
        chunk.chunk_qbuf = {0: outh, 1: outl}


def weights(rows, spec):
    """Indexer head weights (x . proj, 5120 -> 32, ordered FP32 SFPU dot) by row owner, then on both cards of both hosts."""
    from .chunk_layer_four import card, M
    qs, edges, chunk = rows.ep, rows.edges, rows.chunk
    rank = qs[0].rank
    start = MODEL.layers[spec.layer].mixer.lookup.ranked_from
    pages = M*HEAD_WEIGHTS[0]//512  # 2 KiB pages of one card's rows
    both = chunk.chunk_head_weights, chunk.chunk_leaf_weights
    packets = [q.temp('ranking.w.all', LAYOUT.shards*pages, 512) for q in qs]
    for q, t, packet in zip(qs, rows.t, packets, strict=True):
        if not rows.mine[q.card]:
            continue
        g = rows.make(q.card, M)
        own = Panel(both[q.card], card(q), LAYOUT.shards)
        project(g, [Panel(t.x, i, 32) for i in range(32)], [Panel(own, i, 32) for i in range(32)], *HEAD_WEIGHTS,
                first=start, ctrl=Panel(chunk.ctrl[q.card], 32*card(q)+31, 128),
                weight=q.weights[('ranking.proj', rows.layer)])
        _repage_128_2k(q, own, Panel(packet, card(q), LAYOUT.shards), pages=pages, unpack=False)
    if rows.short:
        first = [Panel(x, 0, LAYOUT.shards) for x in packets]
        edges.fan(*qs, 0, *first)
        for q, x in zip(qs, first, strict=True):
            _repage_128_2k(q, x, Panel(both[q.card], 0, LAYOUT.shards), pages=pages, unpack=True)
        return
    for q, x in zip(qs, packets, strict=True):
        edges.duplex_local(q, Panel(x, card(q), LAYOUT.shards), Panel(x, LAYOUT.shard(rank, 1-q.card), LAYOUT.shards))
    for q, x in zip(qs, packets, strict=True):
        edges.duplex(q, Panel(x, rank, LAYOUT.ranks), Panel(x, 1 - rank, LAYOUT.ranks))
    for q, x in zip(qs, packets, strict=True):
        _repage_128_2k(q, x, both[q.card], pages=LAYOUT.shards*pages, unpack=True)
