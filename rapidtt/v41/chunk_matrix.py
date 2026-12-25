"""TP4 prefill projections. Use the very same addresses, formats and K order."""
from functools import cache

from . import weight_stream
from .bfp import page_bytes
from .graph import _backing, KERNELS, _source


from .chunk_matrix_shapes import ATTN, COMPRESSOR, QB_SLICE
from .weight_stream import host_u32
import numpy as np
from ..spec import MODEL
from .chunk_buffers import guard, CB_LIMITS

ENGRAM_KV = (MODEL.hc.streams+1)*MODEL.hidden    # outputs of the n-gram projection: a key per residual stream, one value


# A second weight slot lets the column root fetch and multicast the next stripe pair while the cores compute this one:
# same stripes, same K order, same tiles; only CB depth and chunking change. Where two whole pairs do not fit, the pair
# streams in K chunks (MATRIX_KC tiles) with up to four chunk slots. All CBs stay under the largest footprint of a prefill
# program that has run on silicon.
APIPE = 32      # tiles that the root of the activations keeps in flight
CB_DOUBLE_LIMIT = 1_073_152
# The rectangle never leaves columns 0..9. Column 10 is for the wire programs, which can share a launch with this one.


def _use_lanes12(dims, bits):
    """12 lanes on 96 cores: x=0..9 of rows 0..7 and x=0..7 of rows 8 and 9. For the matrices that were faster this way,
    those with more weights than activations: the n-gram projection, the shared expert's GU and Down, and Q_b.
    The others leave rows 8 and 9 to a program that shares their launch."""
    n, k, groups, mode = dims
    if _use_ksplit(dims, bits):
        return False
    if mode == weight_stream.LINEAR:
        return _use_linear_dual(dims) and bits == 8 and (n // 64) > 10
    if mode in (weight_stream.GATE, weight_stream.DOWN):
        return groups == 1 and bits == 4
    return mode == weight_stream.SECOND and k == 1280 and bits == 4 and groups == 1


@cache
def _all_banks(width, pitch, stripes):
    """Whether the 32 rows of any two stripes go to all eight banks: rows of `width` bytes, in pages of `pitch`. Then the last packet to each bank is still in the
    CB when all are written, and can go there once more (v41_chunk_matrix_io.cpp)."""
    return all(len({(128*s+row*width)//pitch % 8 for row in range(32)}) == 8 for s in range(0, stripes, 2))


def cb_limit():
    """Largest CB stack a chunk_matrix program may use: always <= 1,007,616 B (128 KiB RX FIFO safe)."""
    from .chunk_fifos import SIZE
    return min(1_007_616, CB_DOUBLE_LIMIT - (SIZE - 65536))


def _use_ksplit(dims, bits):
    n, k, groups, mode = dims
    return bits == 4 and k == 8192 and groups == 1 and mode == weight_stream.SECOND and n % (32 * 10 * 2) == 0


def _use_linear_dual(dims):
    n, k, groups, mode = dims
    return mode == weight_stream.LINEAR and k <= 6144 and (k // 32) % 32 == 0


def slice_tiles(k, bits, mode):
    if k == 8192 and bits == 4 and mode == weight_stream.SECOND:
        return 64
    if k == 1280 and bits == 4 and mode == weight_stream.SECOND:
        return 40
    if k == 2304 and bits == 4 and mode == weight_stream.DOWN:
        return 72
    if k == 4096 and bits == 4 and mode == weight_stream.GROUPED:
        return 64
    if k == 5120 and bits == 4 and mode == weight_stream.GATE:
        return 80
    return next(n for n in (32,16,8) if not k%(32*n))


def weight_slots(k, bits, rt, bf, query, second, mode, nt, ksplit, raw_x):
    """(kc, depth): K tiles per weight chunk, and how many chunks CB 1 has room for."""
    xt = k//32; tile = page_bytes(bits)//8; kt = slice_tiles(k, bits, mode)
    if ksplit:
        return 64, 4
    if mode == weight_stream.LINEAR:
        if not (k <= 6144 and xt % 32 == 0):
            return xt, 1
    elif second:
        return xt, 1
    gate = mode == weight_stream.GATE
    wn = nt * (1 + gate)
    out_sz = 2048 if bf else 4096
    # Reserve headroom for odepth=12..16 (MATRIX_LAG2) on UNTILIZE ops and odepth=16 on dual_bfwr ops.
    if mode in (weight_stream.SECOND, weight_stream.DOWN, weight_stream.LINEAR):
        odepth_est = 12 if (mode == weight_stream.LINEAR) else 16
    elif bf:
        odepth_est = 16
    else:
        odepth_est = 8 if query else 4
    base = 2048*rt*xt + out_sz*odepth_est + 2048*4*query + 2048*32*raw_x
    limit = cb_limit()
    xstream_mode = mode in (weight_stream.QUERY, weight_stream.GATE, weight_stream.GROUPED, weight_stream.LINEAR)
    cap_kc = kt if (xstream_mode and kt >= 16 and xt >= 2 * kt and (wn == 2 or (kt // 8) % 2 == 0)) else xt
    def fit(depth):
        for kc in sorted((c for c in range(8, min(xt, cap_kc)+1, 8) if not xt % c and not c % kt), reverse=True):
            if wn == 1 and (kc // 8) % 2 != 0:
                continue
            if base + depth*wn*kc*tile <= limit:
                return kc
    two = fit(2)
    if two is None:
        return xt, 1
    # Maximize W ring depth on BFP4/LINEAR/QUERY ops without shrinking kc below `two`.
    if mode == weight_stream.QUERY and bits == 8:
        max_d = 3
    elif mode in (weight_stream.SECOND, weight_stream.DOWN, weight_stream.GROUPED, weight_stream.GATE, weight_stream.LINEAR) and bits != 16:
        max_d = 4
    else:
        max_d = 2
    for d in range(max_d, 2, -1):
        kd = fit(d)
        if kd == two:
            return kd, d
    return two, 2


def mailbox(q):
    # Private of decode and Flash; persistent across all replays. Must be bound
    # before capture and not borrowed as pad or output scratch.
    # NoC 0: 80..399 X for gx=7..10, 400 W, 480 X of a split group. NoC 1: 560..879 X for gx=7..10, 880 X of a
    # split group, 960 W. 1040 and 1120 belong to the nep_* kernels, 1200..1263 to v41_kv_delta and attention_inputs.
    key='links.cast'
    if key not in q.weights:
        tt=q.tt;v=np.zeros((110,320),'I')
        cfg=tt.create_sharded_memory_config(v.shape,tt.CoreGrid(y=10,x=11),tt.ShardStrategy.HEIGHT,
                                            orientation=tt.ShardOrientation.ROW_MAJOR)
        q.weights[key]=host_u32(tt,v).to(q.device,cfg)
    return q.weights[key]


def geometry(dims,bits):
    n,k,groups,mode=dims
    ksplit = _use_ksplit(dims, bits)
    lin_dual = _use_linear_dual(dims)
    rt = 2 if (ksplit or lin_dual) else (1 if k>=6144 or bits==16 else 2)
    nt = 1 if mode==weight_stream.GATE else 2
    if dims == weight_stream.OA_SLICE and bits == 4:
        return dict(MATRIX_X=10, MATRIX_Y=8, MATRIX_R=rt, MATRIX_N=1, MATRIX_KT=slice_tiles(k, bits, mode))
    if _use_lanes12(dims, bits):
        return dict(MATRIX_X=10, MATRIX_Y=10, MATRIX_R=rt, MATRIX_N=nt, MATRIX_KT=slice_tiles(k, bits, mode))
    cols=next(x for x in (10,9,8,7) if not n%(32*groups*x*nt))
    if mode in (weight_stream.QUERY,weight_stream.SECOND,weight_stream.GATE):
        pairs=n//(32*groups*nt)
        cands=(10,9,8,7)
        if mode in (weight_stream.QUERY, weight_stream.GATE):
            cols=min(cands,key=lambda x:(-(-pairs//x),-x))
        else:
            cols=min(cands,key=lambda x:(-(-pairs//x),x!=cols,-x))
    return dict(MATRIX_X=cols,MATRIX_Y=8,MATRIX_R=rt,MATRIX_N=nt,MATRIX_KT=slice_tiles(k,bits,mode))


def dense(q, dims, inputs, outputs, ptr, *, up=0, joined=(), bits=None, second=0, defer=False, raw_x=False):
    """One matrix for the 512 rows of a block. defer: return the program, for a launch that it shares with a wire program.
    raw_x (Q_a): one row-major input, whose 2 KiB pages both NoCs cast into CB 5 and 6; the cores tilize them."""
    tt, (n,k,groups,mode) = q.tt, dims
    panels = len(outputs)
    if bits is None:
        bits = q.weight_width(ptr)
    if second and (dims != COMPRESSOR or bits != 16):
        raise ValueError('unexpected joined compressor')
    gate, query = mode == weight_stream.GATE, mode == weight_stream.QUERY
    if raw_x:
        if (not query or groups != 1 or second or
                panels != 16 or len(inputs) != 1 or len(joined) != panels or
                tuple(inputs[0].shape) != (panels * 32 * k // 1024, 1024) or
                inputs[0].dtype != tt.bfloat16 or inputs[0].buffer_page_size() != 2048):
            raise ValueError('invalid raw_x wide stripe')
    else:
        if (panels not in (16,32,64) or len(inputs) != panels or len(joined) != panels*query or
                gate != bool(up) or
                any(tuple(x.shape) != (k*groups//32,1024) or x.dtype != tt.bfloat16 for x in inputs)):
            raise ValueError('invalid wide stripe')
    pitch = outputs[0].buffer_page_size()
    width = n*4
    if mode == weight_stream.SECOND and k == QB_SLICE[1]:                  # the queries are the first numbers of rows that may be wider
        width = 4*outputs[0].shape[1]
    bf = gate or mode == weight_stream.GROUPED
    for y in outputs:
        size = pitch*y.shape[0]
        if (y.buffer_page_size() != pitch or pitch%128 or
                ((bf or query) and (pitch!=2048 or y.dtype!=tt.bfloat16 or y.shape[0]!=(ATTN.q_rank//32 if query else n//32))) or
                (not (bf or query) and size != 32*width)):
            raise ValueError('invalid wide destination')
    wpitch = page_bytes(bits)
    phase = weight_stream._BFP_PHASE.get(dims,0) if bits == 4 else 0
    defines = dict(CHUNK_MODE=mode, CHUNK_K=k, CHUNK_GROUPS=groups, CHUNK_PANELS=panels, CHUNK_PITCH=wpitch,
                   RAPIDTT_BFP_PHASE=phase)
    if second:
        defines['CHUNK_COMPRESS_PAIR']=1
    if raw_x:
        defines['MATRIX_RAW_X']=1
    grid = q.device.compute_with_storage_grid_size()
    stripes = n//32
    if (grid.x,grid.y)!=(11,10) or panels!=16:
        raise ValueError('unexpected U2a tile')
    defines.update(geometry(dims,bits))
    gx,gy=defines['MATRIX_X'],defines['MATRIX_Y']
    if gx > 10:
        raise ValueError(f'col-10 contract violation: MATRIX_X={gx} > 10')
    rt,nt=defines['MATRIX_R'],defines['MATRIX_N']
    wn=nt*(1+gate)
    ksplit = _use_ksplit(dims, bits)
    lin_dual = _use_linear_dual(dims)
    kc,depth = weight_slots(k,bits,rt,bf,query,second,mode,nt=nt,ksplit=ksplit,raw_x=raw_x)
    if kc != k//32:
        defines['MATRIX_KC'] = kc
    defines['MATRIX_WDEPTH'] = depth
    dual_noc = mode != weight_stream.LINEAR or lin_dual
    if dual_noc:
        defines['MATRIX_FLUSH'] = 1
        defines['MATRIX_APIPE'] = APIPE
    untilize = mode in (weight_stream.SECOND, weight_stream.DOWN) or lin_dual
    if untilize:
        defines['MATRIX_UNTILIZE'] = 1
    chunks = (k // 32) // kc
    if dual_noc:
        defines['MATRIX_DUAL'] = 1
    if ksplit:
        defines['MATRIX_KSPLIT'] = 1
    gsplit = dual_noc and (not ksplit) and groups == 2 and gx == 10 and (nt == 1 or (nt == 2 and dims == weight_stream.OA_SLICE))
    if gsplit:
        defines['MATRIX_GSPLIT'] = 1
    lanes12 = _use_lanes12(dims, bits)
    if lanes12:
        defines['MATRIX_LANES12'] = 1
        if mode == weight_stream.SECOND and k == 1280 and bits == 4 and stripes == 256:
            defines['MATRIX_QB_BAL'] = 1
        elif mode == weight_stream.DOWN and stripes == 160:
            defines['MATRIX_REV_LANE'] = 1
    dual_wr = dual_noc and untilize and nt == 2 and depth >= 2
    if dual_wr:
        defines['MATRIX_DUAL_WR'] = 1
    dual_bfwr = dual_noc and bf and rt == 2 and (nt == 1 or (nt == 2 and not gate)) and depth >= 2
    if dual_bfwr:
        defines['MATRIX_DUAL_BFWR'] = 1
    ct2 = dual_noc and wn == 2 and not (dual_bfwr and nt == 1)
    if ct2:
        defines['MATRIX_CT2'] = 1
    dual_qwr = dual_noc and query and nt == 2 and depth >= 2
    if dual_qwr:
        defines['MATRIX_DUAL_QWR'] = 1
    untilize2 = (dual_wr and rt == 2 and (chunks == 1 or ksplit) and not second and
                 pitch % 256 == 0 and width % 256 == 0)
    if untilize2:
        defines['MATRIX_UNTILIZE2'] = 1
    # Both data movers write the results: the first one has not the time to do it alone.
    both = untilize2 and _all_banks(width, pitch, stripes)
    if dual_noc and not both:
        defines['MATRIX_NOC0_WR'] = 1
    total_lanes = 12 if lanes12 else gx
    gcols = (total_lanes // 2) if gsplit else total_lanes
    g_range = stripes // groups
    n_items = g_range // nt
    tail_items = n_items % gcols
    tail_rsplit_bf = dual_bfwr and (not ksplit) and (tail_items > 0) and (2 * tail_items <= gcols)
    tail_rsplit_q = (dual_qwr and (not ksplit) and (rt == 2) and (nt == 2) and
                     (tail_items > 0) and (2 * tail_items <= gcols) and ((g_range - tail_items * nt) >= 40))
    tail_rsplit_u = (dual_wr and (not untilize2) and (not ksplit) and (rt == 2) and (nt == 2) and
                     (tail_items > 0) and (2 * tail_items <= gcols))
    tail_rsplit = tail_rsplit_bf or tail_rsplit_q or tail_rsplit_u
    if tail_rsplit:
        defines['MATRIX_TAIL_RSPLIT'] = 1
    xstream = (dual_noc and (not ksplit) and (not raw_x) and
               (mode in (weight_stream.QUERY, weight_stream.GATE, weight_stream.GROUPED, weight_stream.LINEAR)) and
               chunks > 1 and ((rt * kc) % 2 == 0))
    if xstream:
        xchunks = chunks if chunks <= 12 else (2 if chunks > 8 else chunks)
        defines['MATRIX_XSTREAM'] = 1
        defines['MATRIX_XCHUNKS'] = xchunks
    out = (2048 if bf else 4096)
    x_tiles = (2 * rt * kc) if ksplit else (rt * k // 32)
    n_pairs = stripes // (groups * gx * nt) if ksplit else 0
    partial_bytes = (4096 * n_pairs * rt * nt) if ksplit else 0
    used = 2048*x_tiles + page_bytes(bits)//8*depth*wn*kc + 2048*4*query + partial_bytes + 2048*32*raw_x
    cap = min(CB_LIMITS[q.card], cb_limit())
    odepth = 4
    if dual_bfwr and used + out*16 <= cap:
        odepth = 16
    elif dual_bfwr and used + out*8 <= cap:
        odepth = 8
    elif untilize and (not ksplit) and used + out*4*rt*nt <= cap:
        odepth = 4*rt*nt
    elif untilize and (not ksplit) and used + out*3*rt*nt <= cap:
        odepth = 3*rt*nt
    elif (untilize or dual_qwr) and used + out*2*rt*nt <= cap:
        odepth = 2*rt*nt
    elif (untilize or dual_qwr) and used + out*rt*nt <= cap:
        odepth = max(odepth, rt*nt)
    out_step = (nt * rt) if (untilize or dual_bfwr) else 0
    lag2 = (dual_noc and (not ksplit) and depth >= 2 and
            (dual_wr or dual_bfwr) and out_step > 0 and odepth >= 3 * out_step)
    if lag2:
        defines['MATRIX_LAG2'] = 1
    slab=mailbox(q)
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(gx-1,gy-1))])
    tensors = [*inputs,*outputs,*joined]
    args = [x.buffer_address() for x in tensors] + [ptr,up or second,pitch,width,slab.buffer_address()]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(gx*gy):
        math[i%gx][i//gx] = [i,gx*gy,stripes]
        data[i%gx][i//gx] = [i,gx*gy,stripes,*args]
    def kernel(side,cfg):
        source, rev = _source('v41_chunk_matrix_compute' if side is None else 'v41_chunk_matrix_io')
        return tt.KernelDescriptor(kernel_source=source, core_ranges=cores,
            compile_time_args=[] if side is None else tt.TensorAccessorArgs(_backing(inputs[0])).get_compile_time_args(),
            runtime_args=math if side is None else data, config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side or 0)),*((k,str(v)) for k,v in defines.items())])
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi2 if phase else tt.MathFidelity.HiFi4,
                                      fp32_dest_acc_en=True, math_approx_mode=False)
    if ksplit:
        u2d = tt.UnpackToDestMode
        cfg.unpack_to_dest_mode = [u2d.UnpackToDestFp32 if i == 17 else u2d.Default for i in range(64)]
    kernels = [kernel(0,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0,tt.NOC.NOC_0)),
               kernel(1,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1,tt.NOC.NOC_1)),kernel(None,cfg)]
    allocation=[]
    def cb(ids,dtype,size,count):
        allocation.append(size*count)
        return tt.CBDescriptor(size*count,cores,[tt.CBFormatDescriptor(i,dtype,size) for i in ids])
    weight = {4:tt.bfloat4_b,8:tt.bfloat8_b,16:tt.bfloat16}[bits]
    cb0_ids = [0] if raw_x else ([0, 2] if dual_noc else [0])
    cb1_ids = [1, 4] if dual_noc else [1]
    cbs = [cb(cb0_ids,tt.bfloat16,2048,x_tiles), cb(cb1_ids,weight,wpitch//8,depth*wn*kc),
           cb([16,18] if both else [16],tt.bfloat16 if bf else tt.float32,2048 if bf else 4096,odepth)]
    if raw_x:
        cbs.append(cb([5, 6],tt.bfloat16,2048,32))
    if ksplit:
        cbs.append(cb([17],tt.float32,4096,n_pairs*rt*nt))
    elif query:
        cbs.append(cb([17],tt.bfloat16,2048,4))
    guard(q.card,sum(allocation))
    desc = tt.ProgramDescriptor(kernels=kernels,cbs=cbs)
    if defer:
        return [*tensors,slab],desc   # wire: co-issued later inside a wire round's launch
    q.append(tt.generic_op,[*tensors,slab],desc)
