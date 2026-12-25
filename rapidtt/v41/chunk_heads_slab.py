"""The attention of 512 queries over their selected KV records: eight rounds of 64 queries, two planes of 32 each.

Producers (two for each column of a plane, chunk_records_*) gather the records from the slab of v41_chunk_records_expand and lay them out as tiles.
Consumers (32 per plane, chunk_heads_*) pull the tiles from those of their column and run FlashMLA on 16-row tiles. They gather the
window of their panel among themselves, and keep half of it for the next round. Who has which query is in v41_chunk_heads_slab.hpp.

A card with several parts of 16 heads computes them all in one program, for they have the same windows and the same records.
It takes the queries as Q_b leaves them and turns them on their way. v41_chunk_rope_32 is only for the other programs (chunk_records.attend).
"""
from .chunk_heads import mailbox
from .graph import KERNELS, _backing, _panel_args, _source
from .chunk_buffers import guard
from .chunk_matrix_shapes import ATTN, HEADS
from ..spec import MODEL

PANELS = 16             # of 32 queries
CONSUMERS = 32          # per plane of 55 cores
RECORDS = 128           # 1 KiB slots of CB21, where a producer holds the last records that it has brought
ROOM = 6                # groups of 32 records that a producer has on their way at a time
EARLY = 2               # parts whose queries come while the round before them runs. There is no room in L1 for those of four


def _buffers(tt, n):
    """Circular buffers of all cores, of the producers and of the consumers: (id, format, page, pages, 16-row tiles). n: parts."""
    u, f, bf = tt.uint32, tt.float32, tt.bfloat16
    # CB11 is read across cores: window staging, results.
    shared = [(8, u, 64, 1, 0), (9, u, 64, 2, 0), (10, u, 64, 8, 0), (11, u, 4096, 24, 0)]
    # Tilized records (16 slots of 16 tiles), records on their way there, records that may come again.
    producer = [(16, bf, 2048, 256, 0), (7, bf, 2048, 16*ROOM, 0), (21, u, 1024, RECORDS, 0)]
    # Queries of Q_b (16 lines of 512 numbers for a part, in pages of 32), what turns them, and as tiles; window tiles, sinks, P, the states behind the two
    # sections of the scores, O, phases, KV tiles; then O for each data mover, and the rest of the window.
    consumer = [(6, f, 128, 256*min(n, EARLY), 0), (27, f, 2048, 1, 1), (2, f, 2048, 16*n, 1), (3, f, 4096, 64, 0), (4, f, 2048, n, 1), (24, f, 2048, 4*n, 1),
                (25, f, 2048, n, 1), (28, f, 2048, n, 1), (26, f, 2048, 16*n, 1), (5, f, 2048, 2, 1), (18, bf, 2048, 128, 0), (17, bf, 1024, 16, 1),
                (20, bf, 1024, 16, 1), (19, u, 1024, 70, 0)]
    return shared, producer, consumer


def append(parts, slab, meta):
    """parts: for each part that the card computes, (graph, queries, window, records, selected, coefficients, heads) of each panel. Only the queries, the heads
    and the number of the part (of the first graph) differ. The queries: a row for each, with its 16 heads in front."""
    terms, *others = parts
    g = terms[0][0]
    look = MODEL.layers[g.layer].mixer.lookup
    if any(len(t) != PANELS for t in parts) or not look or len(parts) not in (1, 2, 4):
        raise ValueError('chunk_heads_slab takes the 16 panels of a block of a layer with a KV plane')
    tt = g.tt
    columns = parts[0][0][1].shape[1]
    for c, q, window, records, selected, coeff, out in (x for t in parts for x in t):
        if (tuple(window.shape) not in ((160, 512), (g.slots*160, 512)) or
                tuple(q.shape) != (32, columns) or columns < HEADS*ATTN.head_dim or
                tuple(out.shape) != (HEADS*ATTN.head_dim//32, 1024) or tuple(coeff.shape) != (32, 128) or
                tuple(selected.shape) != (32, look.keep) or records.shape[1] != 96):
            raise ValueError('wrong Q64 geometry')
    if terms[0][2].shape[0] != 160 or terms[1][2].shape[0] != 160:
        raise ValueError('all windows but the last are saved copies')
    params = []; ts = []
    for plane in range(2):
        c, q, window, _, selected, coeff, out = terms[plane]
        args = [q, window, slab, selected, g.input(f'blk.{g.layer}.attn_sinks.weight'), out, mailbox(g), c.ctrl]
        words = [t.buffer_address() for t in args]+[look.ratio, g.part, 55*plane, coeff.buffer_address()]
        ts += [*args, coeff]
        for c, q, window, _, selected, coeff, out in terms[plane+2::2]:
            args = [q, window, slab, selected, out, c.ctrl, coeff]
            words += [t.buffer_address() for t in args]
            ts += args
        at_meta = len(words)
        words.append(meta.buffer_address())
        ts.append(meta)
        for other in others:
            words.append(other[0][0].part)
            for _, q, *_, out in other[plane::2]:
                words += [q.buffer_address(), out.buffer_address()]
                ts += [q, out]
        params.append(words)
    def rect(x, y, w, h):
        return tt.CoreRange(tt.CoreCoord(x, y), tt.CoreCoord(x+w-1, y+h-1))
    places = [[], []]
    for y in (0, 5):
        places[0].extend((rect(0, y, 11, 2), rect(0, y+2, 10, 1)))
        places[1].extend((rect(10, y+2, 1, 1), rect(0, y+3, 11, 2)))
    cores = tt.CoreRangeSet([rect(0, 0, 11, 10)])
    prod, cons = tt.CoreRangeSet(places[1]), tt.CoreRangeSet(places[0])
    # tt-metal places CBs per declared core range, in order: the shared ones first, then those of each role, both starting
    # where the shared ones end. Consumers declare a one-tile CB16 first, so that their get_read_ptr(16) is the producers'
    # CB16 base, the address they pull KV tiles from.
    shared, producer, consumer = _buffers(tt, len(parts))
    d16, s16 = producer[0][1:3]
    size = lambda cbs: sum(page*n for _, _, page, n, _ in cbs)
    guard(g.card, size(shared)+max(size(producer), s16+size(consumer)))
    def cb(where, i, dtype, page, n, half):
        tile = (tt.TileDescriptor(16, 32, False),) if half else ()
        return tt.CBDescriptor(page*n, where, [tt.CBFormatDescriptor(i, dtype, page, *tile)])
    cbs = ([cb(cores, *x) for x in shared]+[cb(prod, *x) for x in producer]+[cb(cons, 16, d16, s16, 1, 0)]
           + [cb(cons, *x) for x in consumer])
    kernels = []
    accessor = tt.TensorAccessorArgs(terms[-1][1])
    for dec, (offset, count) in enumerate(((0, CONSUMERS), (CONSUMERS, 55-CONSUMERS))):
        region = tt.CoreRangeSet(places[dec])
        math = tt.RuntimeArgs()
        for plane in range(2):
            for i in range(count):
                y, x = divmod(i+offset+55*plane, 11)
                math[x][y] = [1]
        def kernel(name, cfg, rt, static, side=0):
            path, rev = _source(name)
            extra, kw = [], {}
            if name.endswith('_io'):
                extra, kw = _panel_args(accessor, count, count, params[0]+params[1], RAPIDTT_CHUNK_PAIR=len(params[0]))
                extra += [('RECORDS_META', str(at_meta))]
            # HEADS_SLOTS: slots of CB16. HEADS_RAW: bytes of a row of queries.
            defs = dict(CHUNK_DECODER=dec, HEADS_ROUNDS=PANELS//2, HEADS_SLOTS=16)
            if g.slots > 1: defs['RAPIDTT_SLOTS'] = g.slots
            defs.update(dict(HEADS_ROOM=ROOM, HEADS_KEEP=RECORDS) if dec else dict(HEADS_PARTS=len(parts), HEADS_EARLY=min(len(parts), EARLY), HEADS_RAW=4*columns))
            return tt.KernelDescriptor(kernel_source=path, core_ranges=region, compile_time_args=static, runtime_args=rt, config=cfg,
                compiler_include_paths=[str(KERNELS)], **kw,
                defines=[*extra, ('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)), *((k, str(v)) for k, v in defs.items())])
        cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        u = tt.UnpackToDestMode
        cfg.unpack_to_dest_mode = [u.UnpackToDestFp32 if not dec and i in (4, 5, 6, 25, 26, 27, 28) else u.Default for i in range(64)]
        static = accessor.get_compile_time_args()
        io, compute = ('v41_chunk_heads_records_io', 'v41_chunk_heads_records_compute') if dec else ('v41_chunk_heads_slab_io', 'v41_chunk_heads_slab_compute')
        kernels += [kernel(io, tt.ReaderConfigDescriptor(), tt.RuntimeArgs(), static),
                    kernel(io, tt.WriterConfigDescriptor(), tt.RuntimeArgs(), static, 1), kernel(compute, cfg, math, [])]
    g.append(tt.generic_op, [_backing(t) for t in ts], tt.ProgramDescriptor(kernels=kernels, cbs=cbs))
