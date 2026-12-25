"""Products with FP32 matrices, on the SFPU. A strip is what gives four outputs: a tile for every 256 inputs."""
import numpy as np

from ..kernel_files import KERNELS
from ..spec import MODEL
from ..spec.kernels import choose
from .graph import _source
from .weight_stream import host_u32


def _mailbox(g, grid):
    # One L1 line per core, shared by all vector multicasts on this queue.
    # Count and ready flags start at zero and are reset on device every time.
    key = 'vector.mailbox'
    if key not in g.weights:
        tt = g.tt
        data = np.zeros((grid.x*grid.y, 16), np.uint32)
        cfg = tt.create_sharded_memory_config(
            data.shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT,
            orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[key] = host_u32(tt, data).to(g.device, cfg)
    return g.weights[key].buffer_address()


def _guard(g, first):
    """Defines of the kernels for a query of the learned index: its cores end early while no row has reached position `first`
    (kernels/v41_index_gate.hpp, which has to know of the slots)."""
    from .kv_plan import slot_defines
    return [] if first is None else [('RAPIDTT_INDEX_FIRST', str(first)), *sorted(slot_defines().items())]


# The hyper-connections have 24 outputs, and the heads of the index 32: only six
# or eight strips, so each (strip, row) chain gets its own core. One sender per W
# strip and per input row reads DRAM once and multicasts in chunks. Arithmetic unchanged.
_GRID_CHUNK = 4   # W pages per sender flag; X uses four pages (16 K blocks)


def _grid_vector(g, src, w, dst, strips, blocks, grid, first):
    tt, batch = g.tt, g.batch
    rt = tt.RuntimeArgs()
    # Compute (s, b) at x=1+s, y=1+b. Each W sender sits above its column
    # and each X sender left of its row, so every NoC0 multicast runs
    # right/down from its source. Both CB ranges share the same L1 addresses.
    cores = tt.CoreRangeSet([
        tt.CoreRange(tt.CoreCoord(1, 0), tt.CoreCoord(strips, 0)),
        tt.CoreRange(tt.CoreCoord(0, 1), tt.CoreCoord(strips, batch))])
    common = [batch, strips, blocks, src.buffer_address(), w.buffer_address(),
              dst.buffer_address(), _mailbox(g, grid)]
    guard = _guard(g, first)
    extra = [g.ctrl.buffer_address()] if guard else []
    for s in range(strips):
        rt[1+s][0] = [1, s, 0, *common, 1+s, 1, 1+s, batch, *extra]
        for b in range(batch):
            rt[1+s][1+b] = [0, s, b, *common, 1+s, 0, 0, 1+b, *extra]
    for b in range(batch):
        rt[0][1+b] = [2, 0, b, *common, 1, 1+b, strips, 1+b, *extra]
    defines = [('RAPIDTT_VECTOR_GRID', str(_GRID_CHUNK)), *guard]

    def kernel(source, cfg, static):
        path, rev = _source(source)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
            compile_time_args=static, runtime_args=rt, config=cfg,
            compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev), *defines])

    # DM1/NoC1 reads DRAM. DM0/NoC0 owns every multicast, handshake and write.
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    static = list(tt.TensorAccessorArgs(src).get_compile_time_args())
    kernels = [kernel('v41_sfpu_grid_io', cfg, [side]+static) for side, cfg in enumerate(movers)]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32]*2 + [unpack.Default]*62
    kernels.append(kernel('v41_sfpu_products_compute', cfg, []))
    cbs = [tt.CBDescriptor(n*4096, cores, [tt.CBFormatDescriptor(k, tt.float32, 4096)])
           for k, n in ((0, blocks//4), (1, blocks), (16, 2))]
    if guard:
        cbs.extend(tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(k, tt.uint32, 64)]) for k in (8, 9))
    g.append(tt.generic_op, [src, w, *([g.ctrl] if guard else []), dst], tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def _all_rows(g, src, w, dst, strips, blocks, grid, first, at=0):
    """All rows at once: every core reads its strips of the matrix once and has the rows in its L1. at: the place of the first output in the rows of dst."""
    tt, n = g.tt, grid.x*grid.y
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(grid.x-1, grid.y-1))])
    most = -(-strips//n)                        # strips of a core
    together = min(most, 4 if g.batch < 8 else 3)               # so many of them have room for their sums in the registers
    ring = min(2*together, most)                # in L1: those that are used, and as many on their way
    sort = most > 2                             # the inputs, once for all strips
    guard = _guard(g, first)
    defines = [('NN_WIDE', str(grid.x)), ('VECTOR_CORES', str(n)), ('VECTOR_ROWS', str(g.batch)), ('VECTOR_BLOCKS', str(blocks)),
               ('VECTOR_TOGETHER', str(together)), ('VECTOR_RING', str(ring)), ('VECTOR_SORTED', str(int(sort))),
               ('VECTOR_PITCH', str(4*dst.shape[1])), ('VECTOR_FIRST', str(4*at)), *guard]
    used = [src, w, dst, *([g.ctrl] if guard else [])]
    common = [strips, *(t.buffer_address() for t in used)]

    def kernel(source, cfg, static):
        path, rev = _source(source)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=static, runtime_args=tt.RuntimeArgs(),
                                   common_runtime_args=common, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=[('GRAPH_REV', rev), *defines])
    accessor = list(tt.TensorAccessorArgs(src).get_compile_time_args())
    kernels = [kernel('v41_sfpu_rows_io', cfg, [side, *accessor]) for side, cfg in enumerate((tt.ReaderConfigDescriptor(), tt.WriterConfigDescriptor()))]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32]*3+[mode.Default]*61
    kernels.append(kernel('v41_sfpu_rows_compute', cfg, []))
    cbs = [tt.CBDescriptor(pages*size, cores, [tt.CBFormatDescriptor(i, dtype, size)]) for i, dtype, size, pages in (
        (0, tt.float32, 4096, (g.batch+3)//4*blocks), (1, tt.float32, 4096, ring*blocks), (16, tt.float32, 4096, 2),
        *([(2, tt.float32, 4096, (g.batch+3)//4*blocks)] if sort else []),
        *((i, tt.uint32, 64, 1) for i in (8, 9) if guard))]
    flags = [tt.SemaphoreDescriptor(i, core_ranges=cores, initial_value=0) for i in range(2)]
    g.append(tt.generic_op, [src, w, *used[3:], dst], tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=flags))


def panels(g, name, rows, cols, data=None):
    """An FP32 matrix on the card. data: the rows, if they are only a part of the matrix with this name."""
    key = 'vector' if data is None else 'tp.vector', name
    if key not in g.weights:
        # One face per output. Swap bits 0 and 3 of K within each 16 words:
        # even/odd face columns hold consecutive 8-lane steps, each in the
        # register order 0,2,4,6,1,3,5,7 of the shuffled input.
        raw = (g.dev.weight(name) if data is None else data).reshape(rows//4,4,cols//256,16,2,4,2)
        g.weights[key] = g.const(raw.transpose(0,2,1,3,6,5,4).reshape(-1,1024))
    return g.weights[key]


def vector(g, src, name, dst, rows, cols, *, index_start=None, index_shard=None, at=0):
    """FP32 rows times an FP32 matrix. index_start: a query of the learned index, skipped before that position. index_shard: the rows of the matrix, if they are
    only a part of it (index_quarters.py), whose results stand in dst from column `at` on."""
    if cols%256 or rows%4:
        raise ValueError('invalid vector geometry')
    if index_start is not None:
        from .kv_plan import LONG_CONTEXT, slot_count
        # Any number of slots. The last row speaks for the whole group only if all of them are one sequence;
        # else the controls say how far the farthest is (kernels/v41_index_gate.hpp).
        if (g.context != LONG_CONTEXT or g.slots != slot_count(LONG_CONTEXT) or
                not name.endswith(('.indexer.attn_q_b.weight', '.indexer.proj.weight'))):
            raise ValueError('only 1M Indexer queries can be skipped')
    strips, blocks = rows//4, cols//256
    if index_shard is not None:
        if not (index_start and cols==MODEL.attention.q_rank and not rows%(2*MODEL.index.dim) and index_shard.shape==(rows,cols) and
                name.endswith('.indexer.attn_q_b.weight') and 0 <= at <= dst.shape[1]-rows):
            raise ValueError('invalid part of the queries of the index')
    w = panels(g, name, rows, cols, index_shard)
    grid = g.device.compute_with_storage_grid_size()
    how = choose('product.fp32', rows=g.batch, strips=strips)
    if how == 'once':
        return _all_rows(g, src, w, dst, strips, blocks, grid, index_start, at)
    if index_shard is not None:
        raise ValueError(f'no part of a matrix for {g.batch} rows')
    if how == 'grid':
        return _grid_vector(g, src, w, dst, strips, blocks, grid, index_start)
    # Each panel reads one weight tile for up to four real batch rows.
    # Split panels across spare cores before sharing the weights.
    split = min(g.batch, max((g.batch+3)//4, grid.x*grid.y//strips))
    tasks = split*strips
    tt = g.tt
    gx = min(tasks,grid.x)
    gy = min(grid.y,(tasks+gx-1)//gx)
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(gx-1,gy-1))])
    rt = tt.RuntimeArgs()
    args = [g.batch,split,strips,blocks,src.buffer_address(),w.buffer_address(),dst.buffer_address()]
    edges, guard = [src, w, dst], _guard(g, index_start)
    if guard:
        args.append(g.ctrl.buffer_address())
        edges.append(g.ctrl)
    for i in range(gx*gy):
        rt[i%gx][i//gx] = [i, gx*gy]+args

    def kernel(source, cfg, static):
        path, rev = _source(source)
        return tt.KernelDescriptor(kernel_source=path,core_ranges=cores,
            compile_time_args=static,runtime_args=rt,config=cfg,
            compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev), *guard])

    kernels = [kernel('v41_sfpu_products_io',cfg,[side]+list(tt.TensorAccessorArgs(src).get_compile_time_args()))
               for side,cfg in enumerate((tt.ReaderConfigDescriptor(),tt.WriterConfigDescriptor()))]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True,math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32] + [mode.Default]*63
    kernels.append(kernel('v41_sfpu_products_compute',cfg,[]))
    cbs = [tt.CBDescriptor(n*4096,cores,[tt.CBFormatDescriptor(k,tt.float32,4096)])
           for k,n in ((0,16),(16,2))]
    if guard:
        cbs.extend(tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(k, tt.uint32, 64)]) for k in (8, 9))
    g.append(tt.generic_op,edges,tt.ProgramDescriptor(kernels=kernels,cbs=cbs))
