"""FP32 rows times a BF16 matrix on the FPU: the router (384 x 5120) and the gates of the hyper-connections (24 x 20480).

One rectangular program: activation packers -> split-K MFPU -> FP32 folds. With a tail, the cores that the rectangle leaves
free take the folded strips from L1 and go on: top-k for the router, the function of the gates for the others."""
import numpy as np

from ..kernel_files import KERNELS
from ..spec import MODEL
from .graph import _source
from .weight_stream import STASH_GAP, STASH_HEAD, host_u32

ROUTER = MODEL.moe.experts, MODEL.hidden
SHAPES = (MODEL.hc.gates, MODEL.streams_dim), ROUTER
# The router with its input in L1: {core: (stripe of the matrix, 1)} of those that multiply, and the pages of a stripe, one behind the other in the order of the sums. Their weights may be there, too
# (weight_prefetch.py).
ROUTER_CORES, ROUTER_PAGES, ROUTER_PAGE = {(i % 11, i//11): (i-20, 1) for i in range(20, 80)}, 8, 8192


def _pages(w):
    if not np.isfinite(w).all():
        raise ValueError('nonfinite vector weights')
    hc = len(w) == 24
    u = w.view(np.uint32)
    hi = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    # [stripe, K tile, four 16x16 faces]. HC omits the last eight
    # rows of each lower face in DRAM; the data mover restores the gaps.
    if hc:
        hi = np.pad(hi, ((0, 8), (0, 0)))
    a = hi.reshape(len(hi)//32, 2, 16, w.shape[1]//32, 2, 16)
    tiles = a.transpose(0, 3, 1, 4, 2, 5).copy().reshape(-1, 1024)
    if hc:
        tiles = np.concatenate([tiles[:, :640], tiles[:, 768:896]], axis=1)
    pages = tiles.view(np.uint32).reshape(-1, 384 if hc else 2048)
    if not hc:
        # Bank-rotate each product worker's 8 DRAM pages so streaming logical
        # pages 0..7 in exact K-order hits all 8 DRAM banks uniformly across workers.
        p = pages.reshape(-1, 8, pages.shape[1])
        idx = (np.arange(8)[None, :] - np.arange(len(p))[:, None]) % 8
        pages = np.ascontiguousarray(p[np.arange(len(p))[:, None], idx].reshape(-1, pages.shape[1]))
    return pages


def matrix(g, name):
    """The buffer with these pages."""
    key = 'vec_mfpu', name
    if key not in g.weights:
        g.weights[key] = g.const(_pages(g.dev.weight(name)))
    return g.weights[key]


def _scratch(g):
    # All remote reads and atomics address retained shards, never another
    # worker's CB. Separate ready/consumed lines for each fixed topology.
    # A draft takes that of its target, since their programs run one behind the other.
    lent = getattr(getattr(g.dev, 'owner', None), 'scratch', None)
    if lent is not None:
        return lent
    key = 'fpu.scratch'
    if key not in g.weights:
        tt = g.tt
        data = np.zeros((110, 2096), np.uint32)
        cfg = tt.create_sharded_memory_config(data.shape, tt.CoreGrid(y=10, x=11),
            tt.ShardStrategy.HEIGHT, orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[key] = host_u32(tt, data).to(g.device, cfg)
    return g.weights[key]


def beside(worker):
    """The core of a worker of the gates when they share their launch with O_b, which has the cores (3, 0) to (7, 7). Workers: 60 for the product and the squares, two that add up,
    two bands each (80, 81), and the tail (from 84 on): v41_fpu_products_io.cpp."""
    i = worker if worker < 60 else worker-20 if worker < 84 else worker-22
    return ((0, 1, 2, 8, 9, 10)[i % 6], i//6) if i < 48 else ((i-48) % 11, 8+(i-48)//11)


def project(g, src, name, dst, rows, cols, tail=()):
    """One to eight rows. tail: what the function behind the product needs besides its result."""
    if (rows, cols) not in SHAPES or not 1 <= g.batch <= 8:
        raise ValueError(f'no FPU program for {name}: {rows} x {cols} with {g.batch} rows')
    tt = g.tt
    hc = rows == 24
    sq_fwd = hc and bool(tail)      # The gates also need the sum of the squares of each row: the helpers form it.
    w, scratch = matrix(g, name), _scratch(g)
    # Leave tail cores free when fused so host/dispatch coordinates match the
    # standard 84-core HC / 104-core router layouts; under VEC_PUSH HC workers
    # 0..39 execute fused pack+product, 40..79 return immediately, 80..83 reduce.
    height = 8 if hc else 10
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(10, height-1))])
    count = 11*height
    if tail:
        count = 84 if hc else 104
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(10,count//11-1)),
                                 tt.CoreRange(tt.CoreCoord(0,count//11),tt.CoreCoord(count%11-1,count//11))])
    fused = getattr(g,'vector_wire',None)       # appends the program together with a transfer, on cores that it leaves free
    staged = not hc and g.next_router
    brought = getattr(g, 'stash', {}).pop(ROUTER, None) if staged else None        # what earlier programs have brought into L1 of its weights
    near = hc and bool(fused) and g.vector_beside       # O_b is in the same launch
    shift = 18 if hc and fused and not near else 0
    skip = 20 if staged else 0
    tails = 8 if staged and g.batch > 6 else 6          # (8, 0) and (9, 0) are free then
    if fused and (not tail or (not hc and not staged)):
        raise ValueError('invalid vector/wire spatial split')
    if staged or shift:
        # Leave the two links for each sender free on rows 0,1. The
        # vector worker IDs and K partition remain logical, not physical.
        start,stop=skip+shift,count+shift
        cores=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(start%11,start//11),tt.CoreCoord(10,start//11)),
                                tt.CoreRange(tt.CoreCoord(0,start//11+1),tt.CoreCoord(10,stop//11-1)),
                                tt.CoreRange(tt.CoreCoord(0,stop//11),tt.CoreCoord(stop%11-1,stop//11))])
    workers = range(skip,count)
    if near:
        if not sq_fwd:
            raise ValueError('only the gates with their squares fit beside O_b')
        workers = [*range(60),80,81]
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*a),tt.CoreCoord(*b)) for a,b in (((0,0),(2,7)),((8,0),(10,7)),((0,8),(10,8)),((0,9),(2,9)))])
    rt = tt.RuntimeArgs()
    for i in workers:
        x,y = beside(i) if near else ((i+shift)%11,(i+shift)//11)
        rt[x][y] = [i,w.buffer_address(),scratch.buffer_address(),staged or src.buffer_address(),dst.buffer_address(),g.batch]

    def kernel(source, cfg, static):
        path, rev = _source(source)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=static,
            runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), ('VEC_HC', str(int(hc)))]+([('MIRROR_VEC_TAIL','1')] if tail else [])
                    +([('VEC_PUSH','1')] if tail else [])+([('HC_SQ_FWD','1')] if sq_fwd else [])
                    +([('TURBO_HC','1')] if shift else [])+([('TURBO_ROUTE','1')] if staged else [])+([('HC_BESIDE','1')] if near else [])
                    +([('VEC_TAILS','8')] if tails == 8 else [])+([('VEC_STASH',str(STASH_HEAD))] if brought else []))

    access = list(tt.TensorAccessorArgs(w).get_compile_time_args())
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    mode = tt.UnpackToDestMode
    fp32_cbs = (5, 6, 7, 10) if sq_fwd else (5, 6, 7)
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i in fp32_cbs else mode.Default for i in range(64)]
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    kernels = [kernel('v41_fpu_products_io', c, [i]+access) for i,c in enumerate(movers)]
    kernels.append(kernel('v41_fpu_products_compute', cfg, []))
    m = tt.TileDescriptor(8, 32, False)
    tiles = 16 if hc else 32
    half = 2 if hc else 1
    if sq_fwd:
        cbs = [
            # Alias CB19 (32x32 BF16) onto CB0 (8x32 BF16) to eliminate 8 KB CB17->CB0 copy.
            tt.CBDescriptor(tiles*512, cores, [
                tt.CBFormatDescriptor(0, tt.bfloat16, 512, m),
                tt.CBFormatDescriptor(19, tt.bfloat16, 2048, None),
            ]),
            # Alias CB10 (8x4096 FP32) onto CB1/4 (16x2048 BF16) for 20-helper exact sum(H^2) (0 extra L1!).
            tt.CBDescriptor(tiles*2048, cores, [
                tt.CBFormatDescriptor(1, tt.bfloat16, 2048, None),
                tt.CBFormatDescriptor(4, tt.bfloat16, 2048, None),
                tt.CBFormatDescriptor(10, tt.float32, 4096, None),
            ]),
        ]
        cb_specs = [
            ((2,), 8, 64, tt.uint32, None),
            ((5,), half, 4096, tt.float32, None), ((6,), half, 4096, tt.float32, None),
            ((7,), 6 if near else 3, 4096, tt.float32, None),
            ((8,), half*64, 64, tt.uint32, None), ((9,), half*64, 64, tt.uint32, None),
            ((16,), 1, 1024, tt.float32, m), ((17,), 2, 2048, tt.bfloat16, None),
            ((18,), 1, 4096, tt.float32, None),
        ]
        cbs.extend(tt.CBDescriptor(n*size, cores, [tt.CBFormatDescriptor(i, dtype, size, tile) for i in ids])
                   for ids, n, size, dtype, tile in cb_specs)
    else:
        cb_specs = [
            ((0,), tiles if (hc or tail) else 2*tiles, 512, tt.bfloat16, m),
            ((1, 4), tiles, 2048, tt.bfloat16, None),  # dual mover W publication
            ((2,), 8, 64, tt.uint32, None),
            ((5,), half, 4096, tt.float32, None), ((6,), half, 4096, tt.float32, None),
            ((7,), 3 if hc else 1, 4096, tt.float32, None),
            ((8,), half*64, 64, tt.uint32, None), ((9,), half*64, 64, tt.uint32, None),
            ((16,), 1, 1024, tt.float32, m), ((17,), 6, 2048, tt.bfloat16, None),
            ((18,), 1, 4096, tt.float32, None),
        ]
        if not hc and tail:
            cb_specs.append(((3,), tiles, 512, tt.bfloat16, m))
        if brought:
            # The weights come last, behind a gap that puts them where they lie.
            if brought.matrix != w.buffer_address():
                raise ValueError('the weights in L1 are not those of this program')
            weights = cb_specs.pop(1)
            gap = brought.at-sum(n*size for _, n, size, _, _ in cb_specs)
            if gap <= 0:
                raise ValueError('the buffers of this program reach the weights in L1')
            cb_specs += [((STASH_GAP,), 1, gap, tt.uint32, None), ((STASH_HEAD,), 1, 64, tt.uint32, None), weights]
        cbs = [tt.CBDescriptor(n*size, cores, [tt.CBFormatDescriptor(i, dtype, size, tile) for i in ids])
               for ids, n, size, dtype, tile in cb_specs]
    if tail:
        _tail(g,hc,src,dst,scratch,tail,kernels,cbs,shift,near,tails)
    if staged:
        g.next_router = 0
    tensors=[src,w,scratch,*tail,dst]
    op = tensors,tt.ProgramDescriptor(kernels=kernels,cbs=cbs)
    if fused:
        fused(op)
        del g.vector_wire
        g.vector_beside = False
    else:
        g.append(tt.generic_op,*op)


def sliced(g, src, name, dst, rows, cols):
    """More than eight rows: a program for each slice of at most eight."""
    from . import parallel
    for off, b in parallel.slices(g.batch):
        q = parallel.row_graph(g, b)
        x = g.buffer(('vector.x', cols, b), b, cols, src.dtype)
        y = g.buffer(('vector.y', rows, b), b, dst.shape[1], dst.dtype)
        parallel.slice_copy(q, src, x, start=off)
        project(q, x, name, y, rows, cols)
        parallel.slice_copy(q, y, dst, dest=off)


def _tail(g, hc, src, dst, scratch, params, kernels, cbs, shift, near=False, tails=6):
    # Tail workers are disjoint from all MFPU, activation and reducer workers.
    # With six of them the router reuses workers 0,1 for rows 6,7. Separate L1 slots and counters.
    tt = g.tt
    places = range(84+shift,92+shift) if hc else [*range(104,110),8,9][:tails]
    stride = len(places)
    coords = [tt.CoreCoord(*(beside(i) if near else (i%11,i//11))) for i in places]
    cores = tt.CoreRangeSet([tt.CoreRange(c,c) for c in coords])
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    edges = [src,*params,dst] if hc else [src,params[0],dst]
    for i,c in enumerate(coords):
        data[c.x][c.y] = [i,stride,g.batch]+[t.buffer_address() for t in edges]+[scratch.buffer_address()]
        math[c.x][c.y] = [(g.batch+stride-1-i)//stride]
    defs = [('MIRROR_VEC_TAIL','1'),('VEC_PUSH','1')]+([('HC_SQ_FWD','1')] if hc else [])+([('VEC_TAILS','8')] if not hc and tails == 8 else [])
    def kernel(suffix,cfg,rt,static,side=0):
        path,rev = _source(('v41_hyper_gates' if hc else 'v41_expert_router')+suffix)
        return tt.KernelDescriptor(kernel_source=path,core_ranges=cores,compile_time_args=static,
            runtime_args=rt,config=cfg,compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side)),*defs])
    access = tt.TensorAccessorArgs(src).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,fp32_dest_acc_en=True,math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i <= int(hc) else mode.Default for i in range(64)]
    kernels.extend([kernel('_io',tt.ReaderConfigDescriptor(),data,access),
                    kernel('_io',tt.WriterConfigDescriptor(),data,access,1),kernel('_compute',cfg,math,[])])
    dtype = tt.float32 if hc else tt.uint32
    for i,n in [(0,1),(1,2),(16,1)] if hc else [(0,1),(16,1)]:
        cbs.append(tt.CBDescriptor(n*4096,cores,[tt.CBFormatDescriptor(i,dtype,4096)]))
