"""DSpark conditioning from the mHC inputs to the last three target blocks."""
from ..kernel_files import KERNELS
from ..spec import HUB, MODEL
from ..spec.kernels import choose
from .draft_fold import fold
from .draft_formats import FORMATS
from .graph import _source, expert_mailbox
from .weight_stream import LINEAR, descriptor, tile_m

TAP = (MODEL.hidden, MODEL.hidden, 1, LINEAR)       # one layer's part of main_proj


def linear(g, src, dims, name, dst, bits):
    """BF16 rows of a step of the target times a matrix of the draft (draft.Draft: main.LAYER or seed)."""
    from . import parallel
    from .l1_slab import slab
    if g.batch > 8:
        for off, rows in parallel.slices(g.batch):
            q = parallel.row_graph(g, rows)
            x = g.buffer(('seed.x', rows), rows, dims[1], g.tt.bfloat16)
            y = g.temp(('seed.y', rows, dims[0]), rows, dims[0])
            parallel.slice_copy(q, src, x, start=off)
            linear(q, x, dims, name, y, bits)
            parallel.slice_copy(q, y, dst, dest=off)
        return
    jobs = parallel._jobs(g, (g.dev.ptr(name), 0, 0))
    pipeline = choose('projection.linear', rows=g.batch) == 'pipeline'
    desc = descriptor(g.tt, g.device, dims, src, dst, jobs, 1, dst, tile_m(g.batch), bits=bits, tp_dense=pipeline, seed=pipeline,
                      mailbox=slab(g, 'seed.cast', 512) if pipeline else expert_mailbox(g))
    g.append(g.tt.generic_op, [src, dst], desc)


def finish(g):
    """Sum the K-slices of main_proj in FP32, normalize and convert them: BF16 main_x, a core for each row."""
    parts = [g.locals[f'draft.features.part.{layer}'] for layer in MODEL.draft.taps]
    gamma = g.input('mtp.0.main_norm.weight')
    main_x = g.buffer('draft.features.main_x', g.batch, MODEL.hidden, g.tt.bfloat16)
    tt = g.tt
    gx = min(g.batch, 11)
    gy = (g.batch + gx - 1) // gx
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
    access = tt.TensorAccessorArgs(parts[0])
    static = list(access.get_compile_time_args())
    access_cra = list(getattr(access, 'get_common_runtime_args', lambda: [])())
    tensors = [*parts, gamma, main_x]
    cra_dm = [*access_cra, *(t.buffer_address() for t in tensors), g.batch, gx]
    cra_c = [g.batch, gx]
    rt_empty = tt.RuntimeArgs()
    path_io, rev_io = _source('v41_draft_features_io')
    path_c, rev_c = _source('v41_draft_features_compute')
    movers = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1),
              tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
    defs_io = [('GRAPH_REV', rev_io), ('DRAFT_FEAT_CRA_BASE', str(len(access_cra)))]
    kernels = [
        tt.KernelDescriptor(kernel_source=path_io, core_ranges=cores,
            compile_time_args=[side] + static, runtime_args=rt_empty, common_runtime_args=cra_dm,
            config=cfg, compiler_include_paths=[str(KERNELS)], defines=defs_io)
        for side, cfg in enumerate(movers)
    ]
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    unpack = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i in (0, 1, 2) else unpack.Default for i in range(64)]
    kernels.append(tt.KernelDescriptor(kernel_source=path_c, core_ranges=cores,
        compile_time_args=[], runtime_args=rt_empty, common_runtime_args=cra_c,
        config=cfg, compiler_include_paths=[str(KERNELS)], defines=[('GRAPH_REV', rev_c)]))
    cbs = [
        tt.CBDescriptor(6 * 4096, cores, [tt.CBFormatDescriptor(0, tt.float32, 4096)]),
        tt.CBDescriptor(5 * 4096, cores, [tt.CBFormatDescriptor(1, tt.float32, 4096)]),
        tt.CBDescriptor(2 * 4096, cores, [tt.CBFormatDescriptor(2, tt.float32, 4096)]),
        tt.CBDescriptor(2 * 2048, cores, [tt.CBFormatDescriptor(16, tt.bfloat16, 2048)]),
    ]
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return main_x


def mean_key(layer):
    return f'draft.features.mean.{layer}'


def capture(g, layer, h):
    """Read the pre-attention state before its owner updates it in place. project() needs the mean after the experts."""
    if layer not in MODEL.draft.taps or tuple(h.shape) != (g.batch, MODEL.streams_dim) or h.dtype != g.tt.uint32:
        raise ValueError('invalid DSpark feature tap')
    fold(g, 'Mean', [h, g.buffer(mean_key(layer), g.batch, MODEL.hidden, g.tt.bfloat16)])


def project(g, layer):
    """The main_proj K-slice of one tap: FP32 [B, 5120] part of the layer (reads the layer's mean)."""
    if layer not in MODEL.draft.taps:
        raise ValueError('invalid DSpark feature tap')
    mean = g.locals.get(mean_key(layer))
    if mean is None:
        raise ValueError(f'DSpark tap {layer} projected before its mean')
    part = g.temp(f'draft.features.part.{layer}', g.batch, MODEL.hidden)
    name = f'main.{layer}'
    linear(g, mean, TAP, name if g.card == HUB else (g.card, name), part, FORMATS['main'])
