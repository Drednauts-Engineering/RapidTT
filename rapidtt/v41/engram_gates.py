"""FP32 Engram gates for four state/key pairs and one shared value per row."""
from ..spec import MODEL
from ..spec.kernels import choose

_WIDTH, _STREAMS = MODEL.hidden, MODEL.hc.streams


def engram(g, h, kv, *, kv_b=None):
    """Apply the projected Engram value to h in place. kv_b: the value and the keys come in two halves; the kernel reads
    both, which saves the copy into one buffer."""
    from .index import program
    from .graph import KERNELS, _source, _backing
    from . import chunk_expert_products

    weight = g.input(f'blk.{g.layer}.engram_gate.weight')
    kernel = choose('ngram.gate', rows=g.batch, halves=1 if kv_b is None else 2)
    if kernel == 'passes':
        rows, stripes = g.batch*_STREAMS, _WIDTH//1024
        stats = g.temp('hw.engram.stats', rows, stripes*64)
        for update, tensors in ((0, [h, kv, weight, stats]), (1, [h, kv, stats])):
            program(g, 'v41_engram_gates', tensors, work=rows*stripes, unpack=(0,),
                    buffers={0: (g.tt.float32, 4096, 6), 16: (g.tt.float32, 4096, 2)},
                    config={'RAPIDTT_ENGRAM_WIDTH': _WIDTH, 'RAPIDTT_ENGRAM_STREAMS': _STREAMS,
                            'RAPIDTT_ENGRAM_UPDATE': update, 'RAPIDTT_ENGRAM_FUSED': 0,
                            'RAPIDTT_DUAL_NOC': 1},
                    alias={0: 1})
        return

    use_kv2 = kv_b is not None
    tt = g.tt
    grid = g.device.compute_with_storage_grid_size()
    work, gx, gy = g.batch, grid.x, grid.y
    workers = gx * gy
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx - 1, gy - 1))])
    box = chunk_expert_products.mailbox(g)
    tensors = [h, kv, weight, box] + ([kv_b] if use_kv2 else [])
    base_ptrs = [h.buffer_address(), kv.buffer_address(), weight.buffer_address(), box.buffer_address()]
    params = (base_ptrs + [kv_b.buffer_address(), gx, gy]) if use_kv2 else (base_ptrs + [gx, gy])
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    q_div, q_rem = divmod(work, workers)
    for i in range(workers):
        x, y = i % gx, i // gx
        cnt = q_div + (1 if i < q_rem else 0)
        lo = i * q_div + min(i, q_rem)
        data[x][y] = [i, workers, work, *params]
        math[x][y] = [cnt, lo]

    defs = [
        ('RAPIDTT_ENGRAM_WIDTH', str(_WIDTH)),
        ('RAPIDTT_ENGRAM_STREAMS', str(_STREAMS)),
        ('RAPIDTT_ENGRAM_UPDATE', '0'),
        ('RAPIDTT_ENGRAM_FUSED', '1'),
        ('RAPIDTT_ENGRAM_ROW_MODE', '1'),
        ('RAPIDTT_ENGRAM_KV2', str(int(use_kv2))),
    ]

    def kernel(suffix, cfg, rt, static, side=0):
        path, rev = _source('v41_engram_gates' + suffix)
        return tt.KernelDescriptor(
            kernel_source=path, core_ranges=cores, compile_time_args=static, runtime_args=rt,
            config=cfg, compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)), *defs],
        )

    access = tt.TensorAccessorArgs(_backing(h)).get_compile_time_args()
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i in (0, 1, 2, 3, 4) else mode.Default for i in range(64)]
    ks = [
        kernel('_io', tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0), data, access, 0),
        kernel('_io', tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1), data, access, 1),
        kernel('_compute', cfg, math, []),
    ]
    f = tt.float32
    # CB 0 (h: 10), CB 1 (k: 10), CB 2 (weight: 20), CB 3 (v: 10), CB 4 (acc/gate: 2), CB 16 (out: 10) -> 248 KiB total
    bufs = ((0, 10), (1, 10), (2, 20), (3, 10), (4, 2), (16, 10))
    cbs = [tt.CBDescriptor(4096 * n, cores, [tt.CBFormatDescriptor(i, f, 4096)]) for i, n in bufs]
    g.append(tt.generic_op, tensors, tt.ProgramDescriptor(kernels=ks, cbs=cbs))
