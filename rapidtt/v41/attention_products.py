"""The matrix products of attention: Q @ K^T and P @ V over face-ordered FP32 tiles.

Only they use Tensix source precision. The sink, softmax and RoPE are FP32.
"""
from ..kernel_files import KERNELS
from ..spec import MODEL
from .graph import _source


# Fixed pitch across layers, independent of how many tiles this replay touches.
_PITCH = (MODEL.attention.window+MODEL.index.keep)//32


def _product(g, a, kv, dst, config, *, qk):
    """Assign whole output tiles. K is never split across workers."""
    tt = g.tt
    chunks = int(config['RAPIDTT_TILED_CHUNKS'])
    columns, depth = (chunks, 16) if qk else (16, chunks)
    tasks = g.batch*(1 if 'RAPIDTT_TP' in config or 'DRAFT_CARD' in config else 2)*columns
    grid = g.device.compute_with_storage_grid_size()
    gx = min(tasks, grid.x)
    gy = min((tasks+gx-1)//gx, grid.y)
    workers = gx*gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx-1, gy-1))])
    tensors = [g.ctrl, a] if 'RAPIDTT_ATT_L1' in config else [g.ctrl, a, kv, dst]
    base = [t.buffer_address() for t in tensors] + [g.slots]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(workers):
        data[i%gx][i//gx] = [i, workers, tasks] + base
        math[i%gx][i//gx] = [(tasks+workers-i-1)//workers]

    def kernel(name, cfg, rt, args, side=0):
        path, rev = _source(name)
        defines = [('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)),
                   ('RAPIDTT_TILED_QK', str(int(qk))), *config.items()]
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
                                   compile_time_args=args, runtime_args=rt, config=cfg,
                                   compiler_include_paths=[str(KERNELS)], defines=defines)

    args = tt.TensorAccessorArgs(g.ctrl).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    kernels = [kernel('v41_attention_products_io', tt.ReaderConfigDescriptor(), data, args),
               kernel('v41_attention_products_io', tt.WriterConfigDescriptor(), data, args, 1),
               kernel('v41_attention_products_compute', cfg, math, [depth])]
    # Fixed reservations prevent CB wrap in a partial PV reduction. The reader
    # publishes the live K count on one line with two independent consumers.
    def tile(i, n):
        if i != 1 and 'RAPIDTT_TP' in config:
            fmt = tt.CBFormatDescriptor(i, tt.float32, 2048, tt.TileDescriptor(16, 32, False))
            return tt.CBDescriptor(n*2048, cores, [fmt])
        return tt.CBDescriptor(n*4096, cores, [tt.CBFormatDescriptor(i, tt.float32, 4096)])
    cbs = [tile(0, depth), tile(1, depth), tile(16, 2)]
    cbs.append(tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(i, tt.uint32, 64) for i in (8, 9)]))
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs))
