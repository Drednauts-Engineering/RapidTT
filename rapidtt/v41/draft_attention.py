"""DSpark attention: a persistent target ring and one private proposal block."""
from ..kernel_files import KERNELS
from ..spec import MODEL, STATE
from .draft_features import linear
from .draft_formats import FORMATS
from .graph import _source
from .weight_stream import LINEAR


_BLOCK, _LAYERS, _ATTN = MODEL.draft.block, len(MODEL.draft.layers), MODEL.draft.layers[0].mixer
SEED = (_LAYERS*_ATTN.kv_dim, MODEL.hidden, 1, LINEAR)      # one projection for the windows of all layers
CHUNKS = (_ATTN.window+_BLOCK+31)//32                       # tiles of 32 keys: the window and the private block


def window(g, layer):
    if not 0 <= layer < _LAYERS or g.slots < 1 or tuple(g.ctrl.shape) != (g.batch, 256):
        raise ValueError('invalid draft attention layer or controls')
    plane = STATE[f'draft.kv.{layer}']
    return g.cache(plane.name, g.slots * plane.rows, plane.words)


def settings(g, rows, ahead=0):
    """What the attention kernels are compiled for. ahead: positions behind the context that the phases must reach."""
    return {'RAPIDTT_ATTN_PREFIX': '0', 'RAPIDTT_ATTN_CONTEXT': str(g.context+ahead), 'RAPIDTT_TILED_DRAFT': str(rows),
            'RAPIDTT_TILED_PITCH': str(CHUNKS), 'RAPIDTT_TILED_CHUNKS': str(CHUNKS)}


def seed(g, main_x):
    """Append target rows, including verifier write-ahead, to the windows of all layers at absolute positions % 160.

    One N = 1536 projection of [wkv0; wkv1; wkv2], then a core for each row of each window. Each column is the dot product
    that a separate N = 512 program computes: one 32-column stripe per core, the same K order."""
    if (not 1 <= g.batch <= 32 or tuple(main_x.shape) != (g.batch, MODEL.hidden) or
            main_x.dtype != g.tt.bfloat16):
        raise ValueError('invalid draft seed input')
    kv3 = g.temp('draft.attn.seed.kv3', g.batch, SEED[0])
    linear(g, main_x, SEED, 'seed', kv3, FORMATS['seed'])
    tt = g.tt
    windows = [window(g, layer) for layer in range(_LAYERS)]
    norms = [g.input(f'mtp.{layer}.attn.kv_norm.weight') for layer in range(_LAYERS)]
    total = _LAYERS * g.batch
    gx = min(total, 11)
    gy = (total + gx - 1) // gx
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
    access = tt.TensorAccessorArgs(kv3)
    static = list(access.get_compile_time_args())
    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
    tensors = [g.ctrl, kv3, *norms, *windows]
    cra_dm = [*access_cra, *(t.buffer_address() for t in tensors), g.slots, g.batch, gx]
    cra_c = [g.batch, gx]
    rt_empty = tt.RuntimeArgs()
    path_io, rev_io = _source('v41_draft_inputs_io')
    path_c, rev_c = _source('v41_draft_inputs_compute')
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    base_defs = [('DRAFT_PREP_SEED', '1'), ('RAPIDTT_ATTN_PREFIX', '0'),
                 ('RAPIDTT_ATTN_CONTEXT', str(g.context)), ('DRAFT_PREP_CRA_BASE', str(len(access_cra)))]
    kernels = [
        tt.KernelDescriptor(kernel_source=path_io, core_ranges=cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_dm,
            config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_io), *base_defs])
        for side, cfg in enumerate(movers)
    ]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i == 0 else unpack.Default for i in range(64)]
    kernels.append(tt.KernelDescriptor(kernel_source=path_c, core_ranges=cores,
        compile_time_args=[], runtime_args=rt_empty, common_runtime_args=cra_c,
        config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_c), *base_defs]))
    cbs = [
        tt.CBDescriptor(2 * 4096, cores, [tt.CBFormatDescriptor(0, tt.float32, 4096)]),
        tt.CBDescriptor(64, cores, [tt.CBFormatDescriptor(8, tt.uint32, 64)]),
        tt.CBDescriptor(4096, cores, [tt.CBFormatDescriptor(16, tt.float32, 4096)]),
    ]
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def blocks(g, layer, half, aux, merged, fresh, out, rows):
    """All sequences, each with so many rows, in as few launches as they fit into: at 16 cores a row, six rows."""
    people, most = g.batch//rows, max(1, 6//rows)
    launches = -(-people//most)
    for i in range(launches):
        start, end = (rows*(people*n//launches) for n in (i, i+1))
        heads(g, layer, half, aux, merged, fresh, out, row_base=start, rows=rows, together=end-start if end-start > rows else 0)


def heads(g, layer, half, aux, merged, fresh, out, *, row_base=None, rows=_BLOCK, together=0):
    """Attention of one half of the heads, 0 or 1, in L1, on 80 cores: the rows of a sequence see its window and each other.
    row_base: the rows of the sequence start there. Without it they are the only ones, and the second half finds the phases and
    the fresh rows in the packet that the leaf has received (draft_fused.prepare). together: the rows of several sequences from there on, with 16 cores
    for each instead, and the five tiles of each window distributed over that sequence's rows."""
    tt = g.tt
    grid = g.device.compute_with_storage_grid_size()
    if not 1 <= rows <= _BLOCK or (grid.x, grid.y) != (11, 10) or not g.draft_box:
        raise ValueError(f'the attention of the draft takes 1..{_BLOCK} rows of a sequence, on 11x10 cores')
    ring, sinks = window(g, layer), g.input(f'mtp.{layer}.attn.attn_sink')
    height, tail = divmod(16*together or 80, 10)
    parts = [tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(9, height-1))]
    if tail:
        parts.append(tt.CoreRange(tt.CoreCoord(0, height), tt.CoreCoord(tail-1, height)))
    cores = tt.CoreRangeSet(parts)
    tensors = [g.ctrl, aux, merged, ring, fresh, sinks, out]
    access_obj = tt.TensorAccessorArgs(g.ctrl)
    access = list(access_obj.get_compile_time_args())
    access_cra = list(getattr(access_obj, 'get_common_runtime_args', lambda: [])())
    cra_dm = [*access_cra, *(t.buffer_address() for t in tensors), g.slots, g.draft_box]
    config = {**settings(g, rows), 'DRAFT_CARD': half, 'DRAFT_ATTN_COMMON_ARGS': 1, 'DRAFT_ATTN_CRA_BASE': len(access_cra)}
    if together:
        if row_base is None or not 2*rows <= together <= 6 or together % rows or row_base+together > g.batch:
            raise ValueError('one launch needs whole sequences on two to six rows')
        config['DRAFT_ATTN_TOGETHER'] = 1
    if row_base is not None:
        cra_dm.append(row_base)
        config['DRAFT_ATTN_GROUP'] = 1
    rt_empty = tt.RuntimeArgs()

    def kernel(name, cfg, static, cra, *side):
        path, rev = _source(name)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
            compile_time_args=static, runtime_args=rt_empty, common_runtime_args=cra, config=cfg,
            compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), *((k, str(v)) for k, v in config.items()), *(('GRAPH_SIDE', str(i)) for i in side)])

    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    kernels = [kernel('v41_draft_attention_io', cfg, access, cra_dm, side) for side, cfg in enumerate(movers)]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    # CB 0,1 feed matmul_tiles (Default); CB 2,6,16 feed copy_tile (UnpackToDestFp32).
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i in (2, 6, 16) else unpack.Default for i in range(64)]
    kernels.append(kernel('v41_draft_attention_compute', cfg, [], []))
    fp32, bf16, u32 = (tt.float32, 4096), (tt.bfloat16, 2048), (tt.uint32, 64)
    # Aliased pairs ((2,5), (6,7), (16,19), (17,18)) MUST be 1-page so both endpoints stay at offset 0.
    kv_tiles = (CHUNKS+rows-1)//rows if together else 1
    cbs = [tt.CBDescriptor(pages*size, cores, [tt.CBFormatDescriptor(i, dtype, size) for i in ids])
           for ids, (dtype, size), pages in (
               ((0,), fp32, 8), ((1,), fp32, 8), ((2, 5), fp32, 1), ((6, 7), fp32, 1), ((16, 19), fp32, 1), ((17, 18), bf16, 1),
               ((20,), fp32, 1), ((21,), fp32, kv_tiles), ((22,), fp32, 1), ((23,), u32, 16), ((8,), u32, 2), ((9,), u32, 2), ((10,), u32, 2))]
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs))
