"""The matrices of the learned index, and the projection of the key records of a block. See chunk_index_products for the other two."""
from . import parallel
from ..spec import MODEL
from .graph import _source, KERNELS

# (outputs, inputs) of the index matrices: the queries of all heads, the weight of every head, the key of a record.
QUERY = MODEL.index.heads*MODEL.index.dim, MODEL.attention.q_rank
HEAD_WEIGHTS = MODEL.index.heads, MODEL.hidden
KEY = MODEL.index.dim, MODEL.attention.kv_dim
RANKED_FROM = {l.mixer.lookup.ranked_from for l in MODEL.layers if l.mixer.lookup}


def _sync(q):
    from .chunk_matrix import mailbox
    return mailbox(q)


def project(q, name, inputs, outputs):
    """The keys of all records of a block, in the FP32 dot order of the decoder. Four rows per bank, the weight resident."""
    b, tt = q.batch, q.tt
    n, k = KEY
    grid = q.device.compute_with_storage_grid_size()
    if (b < 256 or b != 32*len(inputs) or len(inputs) != len(outputs) or (grid.x, grid.y) != (11, 10) or
            any(tuple(x.shape) != (32, k) for x in inputs) or any(tuple(y.shape) != (32, n) for y in outputs)):
        raise ValueError('invalid wide Indexer shape')
    key = ('vector', name)
    strips, blocks, rows = n//4, k//256, 4
    if key not in q.weights:
        raw = q.dev.weight(name).reshape(strips, 4, blocks, 16, 2, 4, 2)
        q.weights[key] = q.const(raw.transpose(0, 2, 1, 3, 6, 5, 4).reshape(-1, 1024))
    w = q.weights[key]
    gx, gy = grid.x, grid.y
    workers = gx*gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx-1, gy-1))])
    slab, sync = parallel._slab(q), _sync(q)
    args = [w.buffer_address(), sync.buffer_address(), 0, *(a.buffer_address() for a in [*inputs, *outputs])]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for t in range(workers):
        data[t % gx][t//gx] = [t, 1, 1, *args]
        math[t % gx][t//gx] = [t, 1, 1]
    defs = {'CHUNK_INDEX_K': blocks, 'CHUNK_INDEX_STRIPS': strips, 'CHUNK_INDEX_ROWS': rows,
            'CHUNK_INDEX_BANKS': b//rows, 'CHUNK_PANELS': b//32, 'CHUNK_X_TENSORS': len(inputs),
            'CHUNK_INDEX_X_PAGE2K': 0, 'CHUNK_INDEX_XCAST': 0, 'CHUNK_INDEX_WCAST': 1,
            'CHUNK_INDEX_GX': gx, 'CHUNK_INDEX_GY': gy, 'CHUNK_INDEX_WORKERS': workers}
    access = tt.TensorAccessorArgs(w).get_compile_time_args()
    def kernel(side, cfg):
        path, rev = _source('v41_chunk_index_products_compute' if side is None else 'v41_chunk_index_products_io')
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, config=cfg,
           compile_time_args=access if side is not None else [], runtime_args=data if side is not None else math,
           compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side or 0)),
                                                         *((k2, str(v)) for k2, v in defs.items())])
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                     dst_full_sync_en=True, math_approx_mode=False)
    u = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [u.UnpackToDestFp32]*2+[u.Default]*62
    kernels = [kernel(0, tt.ReaderConfigDescriptor()), kernel(1, tt.WriterConfigDescriptor()), kernel(None, cfg)]
    def cb(i, size, count, dtype):
        return tt.CBDescriptor(size*count, cores, [tt.CBFormatDescriptor(i, dtype, size)])
    cbs = [cb(i, 4096, count, tt.float32) for i, count in ((0, 2*blocks), (1, strips*blocks), (16, 16))]
    cbs.extend(cb(i, 64, 4, tt.uint32) for i in (10, 11))
    cbs.append(cb(12, 64, 2, tt.uint32))
    q.append(tt.generic_op, [w, *inputs, *outputs, slab, sync], tt.ProgramDescriptor(kernels=kernels, cbs=cbs))
