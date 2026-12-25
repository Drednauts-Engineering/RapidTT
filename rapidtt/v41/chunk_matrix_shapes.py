"""Shapes of the attention matrices of one part (spec/layout.py), and plain matrices without groups: those of the draft's seed."""
from . import weight_stream
from ..spec import LAYOUT, MODEL
from .bfp import page_bytes
from .graph import _backing, KERNELS, _source, expert_mailbox

ATTN = MODEL.attention
HEADS = ATTN.heads//LAYOUT.parts
# One part of a matrix, like stream.OA_SLICE: the queries of its heads, its columns of the second output projection.
QB_SLICE = (HEADS*ATTN.head_dim, ATTN.q_rank, 1, weight_stream.SECOND)
OB_SLICE = (MODEL.hidden//LAYOUT.parts, ATTN.out_groups*ATTN.out_rank, 1, weight_stream.SECOND)
COMPRESSOR = (2*ATTN.kv_dim, MODEL.hidden, 1, weight_stream.LINEAR)    # value and gate in one program
QKV_ROW = 34560     # words of a row on the hub (v41_chunk_matrix_io.cpp): the queries of all heads, Q_a, KV
# Words of a row that has only the queries of a part, and 2 KB more that nobody uses: rows that are 32 KB apart ask the same places of the GDDR. Q_b takes 97 us
# into those, and 75 into these (tests/test_v41_chunk_matrix.py).
RAW_ROW = QB_SLICE[0]+512


def tiled(q, inputs, key, k):
    panels = len(inputs)
    if any(tuple(x.shape) != (32, k) or x.dtype != q.tt.bfloat16 for x in inputs):
        raise ValueError('invalid rows to tilize')
    outputs = [q.buffer(('panels.tile', key, i), k//32, 1024, q.tt.bfloat16) for i in range(panels)]
    q.op('v41_chunk_tilize', [*inputs, *outputs], [k,1], work=panels*k//32,
         scratch=4096, dual=True, defines={'CHUNK_PANELS': panels})
    return outputs


def dense(q, dims, inputs, outputs, ptr, *, bits=None):
    """32 FP32 rows of n values per panel. The addresses, formats and K order are those of the decode programs."""
    tt, (n,k,groups,mode) = q.tt, dims
    panels = len(inputs)
    if bits is None:
        bits = q.weight_width(ptr)
    if (mode != weight_stream.LINEAR or groups != 1 or panels not in (1,2,4,8) or len(outputs) != panels or
            any(tuple(x.shape) != (k//32,1024) or x.dtype != tt.bfloat16 for x in inputs)):
        raise ValueError('invalid stripe')
    pitch = outputs[0].buffer_page_size()
    width = n*4
    if pitch%128 or any(y.buffer_page_size() != pitch or pitch*y.shape[0] != 32*width for y in outputs):
        raise ValueError('invalid destination')
    wpitch = page_bytes(bits)
    phase = weight_stream._BFP_PHASE.get(dims,0) if bits == 4 else 0
    defines = dict(CHUNK_K=k, CHUNK_PANELS=panels, CHUNK_PITCH=wpitch, RAPIDTT_BFP_PHASE=phase)
    grid = q.device.compute_with_storage_grid_size()
    stripes = n//32
    # One physical row per X broadcast. Whole rows only: no strand waits for an absent last peer.
    mailbox=expert_mailbox(q)
    if not mailbox or (grid.x,grid.y)!=(11,10):
        raise ValueError('prefill requires pre-trace Blackhole X mailboxes')
    gx=next(w for w in (11,10,9,8) if stripes%w==0)
    gy=min(grid.y,stripes//gx)
    defines.update(CHUNK_ROW_CAST=gx,RAPIDTT_CAST_CHUNK=8192)
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(gx-1,gy-1))])
    tensors = [*inputs,*outputs]
    args = [x.buffer_address() for x in tensors] + [ptr,0,pitch,width,mailbox]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(gx*gy):
        math[i%gx][i//gx] = [i,gx*gy,stripes]
        data[i%gx][i//gx] = [i,gx*gy,stripes,*args]
    def kernel(side,cfg):
        source, rev = _source('v41_chunk_plain_matrix_compute' if side is None else 'v41_chunk_plain_matrix_io')
        return tt.KernelDescriptor(kernel_source=source, core_ranges=cores,
            compile_time_args=[] if side is None else tt.TensorAccessorArgs(_backing(inputs[0])).get_compile_time_args(),
            runtime_args=math if side is None else data, config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side or 0)),*((k,str(v)) for k,v in defines.items())])
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi2 if phase else tt.MathFidelity.HiFi4,
                                      fp32_dest_acc_en=True, math_approx_mode=False)
    kernels = [kernel(0,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0,tt.NOC.NOC_0)),
               kernel(1,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1,tt.NOC.NOC_1)),kernel(None,cfg)]
    def cb(ids,dtype,size,count):
        return tt.CBDescriptor(size*count,cores,[tt.CBFormatDescriptor(i,dtype,size) for i in ids])
    weight = {4:tt.bfloat4_b,8:tt.bfloat8_b,16:tt.bfloat16}[bits]
    cbs = [cb([0],tt.bfloat16,2048,k//32), cb([1,4],weight,wpitch//8,k//32), cb([16],tt.float32,4096,2)]
    q.append(tt.generic_op,tensors,tt.ProgramDescriptor(kernels=kernels,cbs=cbs))
