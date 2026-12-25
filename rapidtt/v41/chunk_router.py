"""The router of the experts, in two launches: chunk_router on 110 cores, then expert_router.

  R1 chunk_router   loads W first (2 KiB pages, cast in 4x8 KiB into the resident CB3), multiplies, and adds the five
                 splits of K in L1 (all columns in parallel, FP32, in the order (((s0+s1)+s2)+s3)+s4; cb_ht and cb_lt are
                 free by then and hold cb_fold and cb_uout). It writes the logits untilized, 256 B per bank.
                 The two rows of a split are neighbours, one hop apart, on the overflow
                 panels 22..31, with balanced 6+6 output tiles and 4+4 double-buffered cb_x (0 extra L1!).
  R2 expert_router    the selection program of the decoder, one row per task. The control row says whether it is an image's: the
                 router has another bias for those, which decides about the experts and not about their weights
"""
from . import fpu_products
from ..kernel_files import KERNELS
from ..spec import LAYOUT, MODEL
from .graph import _source, _backing
from .index import program

LANES = 22
# The biases of the router: for text, and for the rows of images.
BIASES = 'exp_probs_b', 'exp_probs_b_vl' if MODEL.vision else 'exp_probs_b'


def rows_program(g, name, tensors, *, data, math, buffers, unpack, args, config={}):
    """Explicit per-worker runtime args. Worker i is logical core (i%11, i//11)."""
    tt = g.tt
    workers = len(data)
    if not 0 < workers <= 110 or len(math) != workers or len(tensors) < 2:
        raise ValueError(f'invalid NEP geometry for {name}')
    full, rest = divmod(workers, 11)
    ranges = []
    if full:
        ranges.append(tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(10, full - 1)))
    if rest:
        ranges.append(tt.CoreRange(tt.CoreCoord(0, full), tt.CoreCoord(rest - 1, full)))
    cores = tt.CoreRangeSet(ranges)
    base = [t.buffer_address() for t in tensors] + [int(a) for a in args]
    rd, mt = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i in range(workers):
        rd[i % 11][i // 11] = [i, workers, workers] + base + list(data[i])
        mt[i % 11][i // 11] = list(math[i])
    defs = [(k, str(v)) for k, v in config.items()]

    def kernel(suffix, cfg, rt, side=0):
        path, rev = _source(name + suffix)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
                                   compile_time_args=tt.TensorAccessorArgs(_backing(tensors[0])).get_compile_time_args(),
                                   runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)), *defs])

    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                     math_approx_mode=False)
    mode = tt.UnpackToDestMode
    cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i in unpack else mode.Default for i in range(64)]
    kernels = [kernel('_io', tt.ReaderConfigDescriptor(), rd),
               kernel('_io', tt.WriterConfigDescriptor(), rd, 1),
               kernel('_compute', cfg, mt)]
    cbs = []
    for k, val in buffers.items():
        if isinstance(k, tuple):
            # Aliased CB descriptor: key=(cb_id0, cb_id1, ...), val=(total_bytes, [(cb_id, dtype, page_size), ...])
            total_b, fmts = val
            cbs.append(tt.CBDescriptor(total_b, cores, [tt.CBFormatDescriptor(cid, dt, sz) for cid, dt, sz in fmts]))
        else:
            dtype, size, n = val
            cbs.append(tt.CBDescriptor(size * n, cores, [tt.CBFormatDescriptor(k, dtype, size)]))
    g.append(tt.generic_op, list(tensors), tt.ProgramDescriptor(kernels=kernels, cbs=cbs))


def mailbox(g):
    """Private persistent L1 counters (16x16 B lines per core), zero between programs."""
    from .weight_stream import host_u32
    import numpy as np
    key = 'router.cast'
    if key not in g.weights:
        tt = g.tt
        v = np.zeros((110, 64), 'I')
        cfg = tt.create_sharded_memory_config(v.shape, tt.CoreGrid(y=10, x=11), tt.ShardStrategy.HEIGHT,
                                              orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[key] = host_u32(tt, v).to(g.device, cfg)
    return g.weights[key]


def weights(g):
    name = f'blk.{g.layer}.ffn_gate_inp.weight'
    key = ('vec_mfpu', name)
    if key not in g.weights:
        g.weights[key] = g.const(fpu_products._pages(g.dev.weight(name)))
    return g.weights[key]


def select(g, logits, info):
    """The experts of every row of a chunk from its logits. Rows behind the end of a partial chunk (dead controls) route
    nowhere."""
    from .panel import Panel
    m, u = logits.shape[0], g.tt.uint32
    if tuple(g.ctrl_view.shape) != (LAYOUT.parts*m, 256):
        raise ValueError('expected the chunk control rows')
    bias, image_bias = (g.input(f'blk.{g.layer}.{name}.bias') for name in BIASES)
    program(g, 'v41_expert_router', [logits, bias, info, Panel(g.ctrl_view, g.part, LAYOUT.parts), image_bias],
            work=m, buffers={0: (u, 4096, 1), 16: (u, 4096, 1), 24: (u, 128, 1)}, unpack=(0,),
            config={'HW_ROUTE_DEAD': 1, 'HW_ROUTE_SLOTS': int(g.slots)})


def route(g, x, info, logits, request):
    """x: (1024,5120) FP32 rows; info (1024,32); logits (1024,384); request: x again, as BF16 tiles for the experts."""
    m = x.shape[0]
    panels = m // 32
    tt = g.tt
    if (panels != 32 or m % 32 or tuple(x.shape) != (m, MODEL.hidden) or tuple(info.shape) != (m, 32) or
            tuple(logits.shape) != (m, MODEL.moe.experts)):
        raise ValueError('invalid NEP router geometry')
    if tuple(request.shape) != (m * MODEL.hidden // 1024, 1024):
        raise ValueError('request must hold M rows in BF16 tile pages of 1024 values')
    w = weights(g)
    if tuple(w.shape) != (480, 2048):
        raise ValueError('unexpected router pages')
    box = mailbox(g)
    fp, bf = tt.float32, tt.bfloat16
    jobs = [2 if (i % LANES) % 11 < 10 else 1 for i in range(110)]
    # The circular buffers take 1,007,616 B, all that the receive FIFO of the links leaves. Those in parentheses share memory:
    #   cb_x=8 (32,768 B, two times 4),
    #   (cb_hi=8, cb_at=8, cb_g2=4 FP32) (16,384 B: the products of group 2),
    #   (cb_lo=8, cb_g0=4 FP32) (16,384 B: the products of group 0),
    #   cb_w=384 (786,432 B: all weights of the core),
    #   cb_st=4 (8,192 B),
    #   (cb_ht=32, cb_fold=16 FP32) (65,536 B: the four parts of other cores, 4 tiles each),
    #   (cb_lt=32, cb_uout=4 FP32) (65,536 B: the four tiles of logits),
    #   (cb_ar=8, cb_sig=1, cb_g1=4 FP32) (16,384 B: the signal of the partner, and the products of group 1).
    buffers = {
        0: (fp, 4096, 8),
        (1, 8, 16): (16384, [(1, bf, 2048), (8, bf, 2048), (16, fp, 4096)]),
        (2, 10): (16384, [(2, bf, 2048), (10, fp, 4096)]),
        3: (bf, 2048, 384),
        4: (bf, 2048, 4),
        (5, 11): (65536, [(5, bf, 2048), (11, fp, 4096)]),
        (6, 12): (65536, [(6, bf, 2048), (12, fp, 4096)]),
        (7, 9, 13): (16384, [(7, bf, 2048), (9, bf, 2048), (13, fp, 4096)]),
    }
    rows_program(g, 'v41_chunk_router', [x, w, logits, box], data=[()] * 110, math=[(j, i) for i, j in enumerate(jobs)],
                args=(panels, 0, request.buffer_address()), unpack=(0, 10, 11, 13, 16), buffers=buffers)
    select(g, logits, info)
