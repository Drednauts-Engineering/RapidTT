"""Single-wave native EP, 1 to 16 rows. The resident and x16 streams have independent
credits. The pair of movers uses both NoCs even on waves with PCIe traffic.
The optional L1 intermediate is owned by the device from attach until close.
"""
from ..spec import HUB, MODEL
from ..spec.kernels import choose
from .weight_stream import DOWN, EXPERT, GATE, tile_m

MAX_BATCH = 16
BATCHES = range(1, MAX_BATCH + 1)
COLD_DEPTH = 4
COLD_SLOTS = {GATE: (1, 2), DOWN: (2, 2)}  # whole native projections (4,2)
HOT = {GATE: 8, DOWN: 6}  # two projections, in 5/3-page bursts
CB_LIMIT = (1_133_248, 1_199_680)
JOB_BYTES = 320
MID_SHARD = 20*1024  # 16 KiB data + 4 KiB private pool rendezvous and X slice
# The compute kernel does not read this any more: phases 0 and 2 are all for its products (v41_phase_sums.hpp). The rotations of X and after the GLU have all four.
_BFP_PHASE = {GATE: 2, DOWN: 0}

# What is switched on in the kernels (v41_expert_products_io.cpp, v41_expert_products_compute.cpp, v41_packet_io.hpp, v41_packet_sfpu.hpp). The results are the same
# bits without any of it; this combination was the fastest.
# The kernels also have EP_FAST & 8 and & 16, EP_W6 and EP_W8. They were no faster, and nothing defines them.
_VARIANT = (
    ('EP_FAST',
     1              # Gate with multicast, DM0: reads H32 and its slice of X before the workers check in
     | 2            # Gate with multicast, DM1: reads the first resident stripe while X arrives
     | 4            # DM1: releases output pages when their writes have left, with one barrier per wave
     | 128          # DM0: bursts over PCIe take turns, so that reads of resident pages do not wait behind them
     | 16384        # Gate of one row: one root reads X for all workers
     | 32768        # compute: reads the job table from L1 after one fence, not each value through the mailbox
     | 65536        # as RAPIDTT_BFP_PHASE below: nobody reads it any more
     | 131072       # Down: 60 % of the native bytes and two of three compact pages go to DM0
     | 262144       # compact pages: two faces to DEST at once, one shift-mask per pack, 862 operations per page
     | 524288       # contiguous ranges of stripes by measured cost, Gate jobs in the order of their formats
     | 2097152      # compact homes: a second Down stripe in flight, the dictionary of a job stays in L1
     | 4194304),    # Down: output lines as single packets
    ('EP_W3', 1),   # Gate with multicast: two roots, one per NoC, while H32 is read
    ('EP_W4', 1     # PCIe bursts of a stripe one after the other, the first published before the second arrives
              | 2   # X in packets of 16 KiB, published burst by burst
              | 4   # compute: waits for X after the first weights are decoded
              | 8   # compact pages published in chunks; Down: 65 % of the native bytes go to DM0
              | 16      # addresses of the L1 middle without divisions, stripes rotated over the eight DRAM banks
              | 32),    # Down: each mover brings half of the first window, on its own NoC
    ('EP_W5', 1),   # ranges of stripes that change neither format nor job: the smallest slowest worker
    ('EP_W7', 1))   # compute: pages reach DEST by the hardware semaphores alone


def allocate_mid(tt, card):
    """At most 48 window starts. 36 shards/window x 2 BF16 stripes, staggered
    across 108 cores; 16 windows/core. No multicast or cross-program CB alias.
    """
    import numpy as np
    from .weight_stream import EXPERT_CB_BYTES, host_u32
    if tt.get_memory_view(card, tt.BufferType.TRACE).total_bytes_allocated_per_bank:
        raise ValueError('the L1 between Gate and Down must be there before the first trace')
    free = tt.get_memory_view(card,tt.BufferType.L1).largest_contiguous_bytes_free_per_bank
    if free < EXPERT_CB_BYTES+MID_SHARD+4096:
        raise MemoryError(f'{free} bytes of L1 are free on every worker, the expert programs need {EXPERT_CB_BYTES+MID_SHARD+4096}')
    data = np.zeros((110,MID_SHARD//4), np.uint32)
    cfg = tt.create_sharded_memory_config(data.shape, tt.CoreGrid(y=10,x=11), tt.ShardStrategy.HEIGHT,
                                          orientation=tt.ShardOrientation.ROW_MAJOR)
    return host_u32(tt, data).to(card, cfg)


def burst(blocks):
    return next(i for i in range(8, 0, -1) if blocks % i == 0)


def descriptor(tt, device, dims, x, out, jobs, m, *, slots, pages=None, hadamard=0, mailbox=0,
               xcast=False, swizzled=True, middle=0, reply=None, early=False, warm=False, draft=False, receiving=False,
               fills=False, aside=None, there=False):
    """One EP program (Gate: x -> mid in dense window order; Down: mid windows -> y rows). fills: the experts that come from host RAM go to
    compact homes, and not to homes with native pages. aside: the Fetch (aside.py) that brings them to their homes beside the programs. there: this is Down, right behind Gate
    for the same jobs on this card, whose table is still in the L1."""
    from .graph import KERNELS, _source
    n, k, groups, mode = dims
    if dims not in EXPERT or m not in (1, 2, 4, 8) or not 1 <= slots <= (96 if m == 8 else 48):
        raise ValueError('TFMT EP needs a Gate or Down expert queue of M <= 8')
    gate = mode == GATE
    if xcast and (not gate or m != 8 or not mailbox or slots > 48) or gate and not hadamard:
        raise ValueError('XCAST needs Gate at M=8 (slots<=48) with a mailbox; Gate needs H32')
    blocks, stripes = k//256, n//32
    b = burst(blocks)
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    workers = gx*gy
    if xcast and workers < 80:
        raise ValueError('XCAST needs >= 80 workers')
    cold = pages is not None
    if warm and not swizzled:
        raise ValueError('TI GDDR requires bank-swizzled pages')
    if fills and not (cold and warm == 2):
        raise ValueError('compact homes are filled from host RAM, with TB1920 packets')
    if aside is not None and not fills:
        raise ValueError('what comes beside the programs goes to compact homes')
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(gx-1, gy-1))])
    active = list(range(workers))
    if draft and (cold or warm or swizzled or m != 8 or not middle or reply is not None or
                  slots not in [MODEL.draft.layers[0].ffn.top_k*rows for rows in (2, 3, 4, 5, 6, 7, 8, 12)]):
        raise ValueError('expected 3 slots per A22D row')
    if receiving and (gate or early):
        raise ValueError('expected a receiving Down (DSpark)')
    if early or receiving:
        if (early and (not mailbox or reply is None)) or workers!=110 or gx!=11 or gate:
            raise ValueError('bad early Down grid')
        # Leave the two socket workers to run the sender or the receiver.
        active = [i for i in active if i not in (11,16)]
        workers = len(active)
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(x,y),tt.CoreCoord(u,v))
                                 for x,y,u,v in ((0,0,10,0),(1,1,4,1),(6,1,10,1),(0,2,10,9))])
    args = [blocks, mode]
    for t in (x, out, jobs):
        args.extend(tt.TensorAccessorArgs(t).get_compile_time_args())
    base = [t.buffer_address() for t in (x, out, jobs)]
    mapped = [pages.buffer_address(), pages.shape[0]] if cold else [0, 0]
    if middle and (gx,gy) != (11,10):
        raise ValueError('distributed middle needs 11x10')
    if reply is not None and (gate or cold or not swizzled):
        raise ValueError('early reply is for native peer Down only')
    tx = [0,0,0] if reply is None else [a.buffer_address() if a is not None else 0 for a in reply]
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    for i,j in enumerate(active):
        dm_args = base + [i] + mapped + [hadamard, mailbox, middle, *tx, slots//MODEL.moe.top_k]
        if aside is not None:
            dm_args += [aside.places[0][0] | aside.places[0][1] << 16, aside.arrivals]          # and these behind them: tep::ASIDE_ARG
        data[j % gx][j // gx] = dm_args                         # (assigned once: ttnn's vector is not a list)
        math[j % gx][j // gx] = [i]
    xt = blocks*8
    stage = (2*k*2 if gate and not xcast and m > 1 and slots > 48 else
             m*k*2 if gate and not xcast and m > 1 else
             (m-1)*k*2 if not gate and m > 1 else 0) + 64
    c4, c2 = COLD_SLOTS[mode]
    if gate and slots > 48 and warm and cold:
        c2 = 1  # matches c4=1 (1 full projection, 4 bursts) so 2xCB_X + 2-row stage fit under 1000 KiB
    hot = HOT[mode]
    stage = max(stage,2112 if reply is not None else 64)
    scratch = 64*slots + 64 + 1024 + (0 if aside is None else 64)
    if warm:
        # Private 2x1024 B per-projection LUT cache tail on both DM0 (CB_SCRATCH) and DM1 (CB_STAGE).
        stage += 2048
        scratch += 2048
    # The eliminated row staging area funds a second pair of GU PCIe
    # packets. DM0 prefetches these alongside tagged resident reads.
    compact = (4 if xcast or m <= 4 else 2) if gate else 6
    defines = [('RAPIDTT_WORKERS', str(workers)), ('RAPIDTT_STRIPES', str(stripes)), ('RAPIDTT_ROWS', str(m)),
               ('RAPIDTT_BURST', str(b)), ('RAPIDTT_JOB_SLOTS', str(slots)), ('EXPERT_COLD', str(int(cold))),
               ('EXPERT_WARM', str(int(warm))), ('EXPERT_COLD_DEPTH', str(COLD_DEPTH)), ('RAPIDTT_COLD_SLOTS4', str(c4)),
               ('RAPIDTT_COLD_SLOTS2', str(c2)), ('RAPIDTT_SCRATCH_PAGES', str(scratch//64)),
               ('RAPIDTT_STAGE_PAGES', str(stage//64)), ('EXPERT_TI_SLOTS', str(compact)),
               ('EXPERT_SWIZZLED', str(int(swizzled))), ('EXPERT_HOT_SLOTS', str(hot)),
               ('EXPERT_L1_MID', str(int(bool(middle)))), ('EXPERT_REPLY', str(int(reply is not None)))]
    if early:
        defines += [('EP_EARLY','1')]
    if there:
        defines.append(('EP_TABLE_THERE', '1'))
    if draft:
        defines.append(('RAPIDTT_BFP_PHASE', '2'))
    if m == 8 and swizzled and _BFP_PHASE[mode]:
        defines.append(('RAPIDTT_BFP_PHASE', str(_BFP_PHASE[mode])))
    if xcast:
        defines += [('EXPERT_XCAST', '1'), ('RAPIDTT_GRID_X', str(gx)), ('RAPIDTT_GRID_Y', str(gy))]
        if not draft:
            defines.append(('EXPERT_XROT', '1'))
    if gate and m == 1 and mailbox:
        if workers < 80:
            raise ValueError('the X broadcast needs >= 80 workers')
        defines += [('EXPERT_XONE', '1'), ('RAPIDTT_GRID_X', str(gx)), ('RAPIDTT_GRID_Y', str(gy))]
    defines += [(name, str(value)) for name, value in _VARIANT]
    # Only the draft, which receives an already rotated X. On the target Gate would wait longer for its rotation, and Down took as long as without it in every step of four cards: the core
    # that ends last does not end earlier for a first stripe that comes earlier, but the larger program began 1.7 us later on a leaf.
    if draft and _VARIANT and m == 8 and slots <= 48 and (xcast if gate else middle):
        defines.append(('EP_SOON', '1'))  # one resident projection during X delivery or the first L1 window
    if fills:
        defines.append(('EXPERT_FILL_TB', '1'))
    if aside is not None:
        defines.append(('EXPERT_ASIDE', str(len(aside.places))))
        if m > 1 and slots <= 48:
            defines.append(('EXPERT_SPLIT_HEADERS', '1'))

    def kernel(name, compile_args, rt, cfg):
        path, rev = _source(name)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=compile_args,
                                   runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=defines + [('GRAPH_REV', rev)])

    used = 0
    def cb(ids, dtype, page, count=1, tiled=False, *, pack=False):
        nonlocal used
        used += page*count
        if pack:
            views = [tt.CBFormatDescriptor(i, dtype, page, None) for i in ids]
            views.append(tt.CBFormatDescriptor(17, tt.uint32, page, tt.TileDescriptor(4, 16, False)))
            return tt.CBDescriptor(page*count, cores, views)
        tile = tt.TileDescriptor(m, 32, False) if tiled and m < 32 else None
        return tt.CBDescriptor(page*count, cores, [tt.CBFormatDescriptor(i, dtype, page, tile) for i in ids])

    tiles = 8*b
    # The table of the jobs first, so that it has the same place in Gate and in Down: see there.
    cbs = [cb([7, 10, 11], tt.uint32, JOB_BYTES, slots), cb([8, 9], tt.uint32, 64),
           cb([0], tt.bfloat16, m*64, 2*xt if not gate or (not xcast and m > 1 and slots > 48) else xt, True),
           cb([1, 4], tt.bfloat4_b, 576, hot*tiles),          # hot BFP4 halves (DM0, DM1)
           cb([6, 14], tt.bfloat4_b, 320, hot*tiles),         # hot BFP2_B halves, declared BFP4_B
           cb([2], tt.uint32, 64, stage//64),
           cb([3], tt.uint32, 64, scratch//64),
           cb([5], tt.uint32, 64, 16 if cold else 1),
           cb([16], tt.bfloat16, m*64, 2, True) if gate else cb([16], tt.float32, m*128, 2, True)]
    if cold:
        cbs += [cb([12], tt.bfloat4_b, 576, c4*xt), cb([13], tt.bfloat4_b, 320, c2*xt),
                cb([15], tt.uint32, blocks*1792+1024+64, compact)]  # PCIe + LUT + valid
    if cold or warm:
        # Header views 18/19 and mantissa view 17 have independent credits.
        # Hot-only c1 keeps a second GU stripe in flight. c0 reserves one
        # when warm, or just two input bursts if only CB15 supplies TI.
        if warm and cold and not gate:
            span = blocks * 2   # the second stripe in flight (+60 KiB out of 588 KiB free L1)
        elif gate and slots > 48 and warm and not cold:
            span = blocks * 3  # 1.5 stripes ahead (fits 2xCB_X + 2-row stage under EXPERT_CB_BYTES)
        else:
            span = blocks*(2 if gate else 1)*(2 if warm and not cold else 1)
        cbs += [cb([18,19] if warm else [19], tt.bfloat4_b, 320, 8*span, pack=True),
                cb([20,21] if warm else [20], tt.uint32, 4096, span if warm else 2*b)]
        if cold:
            cbs.append(cb([23], tt.uint32, 64))  # PACK -> DM1 native fill fence
    if gate:
        cbs += [cb([24], tt.bfloat16, 2048), cb([26], tt.bfloat16, m*64, 2 if m > 1 and slots > 48 else 1, True)]
        if xcast and not draft:
            cbs += [cb([25], tt.bfloat16, m*64, 2, True), cb([27], tt.bfloat16, m*64, 2, True)]
    elif middle and m > 1:
        cbs.append(cb([28], tt.uint32, 64))  # DM0 has brought its half of the first window
    # 64-byte alignment is exact for each allocation here. Apply c0's
    # stricter cap to any descriptor not known to be a peer return.
    from .weight_stream import EXPERT_CB_BYTES
    if used > min(EXPERT_CB_BYTES, CB_LIMIT[int(reply is not None)]):
        raise ValueError(f'EP program needs {used} B of L1 per worker')
    cfg = tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if cold or warm:
        unpack = tt.UnpackToDestMode
        cfg.unpack_to_dest_mode = [unpack.UnpackToDestFp32 if i == 20 else unpack.Default for i in range(64)]
    reader = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0)
    writer = tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1)
    return tt.ProgramDescriptor(kernels=[kernel('v41_expert_products_io', [0]+args, data, reader),
                                         kernel('v41_expert_products_io', [1]+args, data, writer),
                                         kernel('v41_expert_products_compute', [blocks, int(gate)], math, cfg)], cbs=cbs)


def append(g, x, mid, y, jobs, sends=None):
    """Gate and Down of one layer on one card, for the jobs of its dispatch. sends: takes Down, (tensors, descriptor), into a launch that sends its rows, too, while the later ones
    are still computed: the choice 'early' for 'experts.return'."""
    from .graph import expert_mailbox
    from .expert_packets import aside, fills, warm_mode
    from .expert_store import h_tile
    expert_set, m = g.dev.expert_set, 8 if g.batch > 8 else tile_m(g.batch)
    kernel, box, h = choose('experts.gate', rows=g.batch), expert_mailbox(g), h_tile(g).buffer_address()
    host = g.dev.weight_pages if g.card == HUB else None         # The hub also reads experts from host RAM.
    for dims, src, dst in zip(EXPERT, (x, mid), (mid, y), strict=True):
        gate = dims[3] == GATE
        early = not gate and sends is not None
        desc = descriptor(g.tt, g.device, dims, src, dst, jobs, m, slots=MODEL.moe.top_k*g.batch,
                          pages=None if host is None else host.meta, hadamard=h if gate else 0,
                          mailbox=box if early or gate and kernel != 'each' else 0, xcast=gate and kernel == 'multicast',
                          warm=warm_mode(expert_set, g.card, g.layer), middle=expert_set.mid[g.card],
                          early=early, reply=None if gate else getattr(g, 'ep_tx', None),
                          fills=fills(g.dev, g.card, g.layer), aside=aside(g.dev, g.card, g.layer), there=not gate)
        if early:
            sends(([src, jobs, g.ep_tx[0]], desc))
        else:
            g.append(g.tt.generic_op, [src, jobs, dst], desc)
