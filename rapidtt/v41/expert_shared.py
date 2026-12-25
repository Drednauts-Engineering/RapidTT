"""The shared expert, on the leaf if there is one: Gate and Up into a tiled middle, then Down.

`_program` and `shared_program` support both `gate=True` (72 Gate/full owners + 38 Up-prefix helpers)
and `gate=False` (ordered split-K Down across all 110 workers, max 14 pages/worker, with light-core
L1 multicast of `shared.mid` replacing 110x redundant DRAM reads).

On a card that does all by itself the program that hands out the routed experts runs beside Gate and Up, which then do without
the last worker: 37 helpers are enough for the same most pages of a worker.
"""
import numpy as np

from ..spec import LAYOUT, MODEL
from .graph import KERNELS, _source, expert_mailbox
from .l1_slab import combine
from .reference_experts import names
from .weight_stream import EXPERT_CB_BYTES, STASH_GAP, STASH_HEAD, table

INNER = MODEL.moe.shared_inner
ROWS = 8                    # of a tile. More rows come in slices, and a program for so many leaves no core to another one


def append(p, x, y, *, pool=None, beside=None):
    """Both programs of p's layer. pool: owner of the middle, which several slices of rows share. beside: a program for the corner."""
    b = p.batch
    if beside is not None and b > ROWS:
        raise ValueError('no core is free')
    if b > ROWS:
        from . import parallel
        for off, rows in parallel.slices(b):
            q = parallel.row_graph(p, rows)
            # One pair of staging planes per width. No layer overlaps a
            # later Shared GU on this card's command queue.
            sx = p.buffer(('shared.x', rows), rows, MODEL.hidden, p.tt.bfloat16)
            sy = p.temp(('shared.y', rows), rows, MODEL.hidden)
            parallel.slice_copy(q, x, sx, start=off)
            append(q, sx, sy, pool=p.locals)
            parallel.slice_copy(q, sy, y, dest=off)
        return
    if p.card != LAYOUT.shared_card:
        raise ValueError('the shared expert runs on another card')
    ptrs = tuple(p.dev.pinned[n][-1] for n in names(p.layer, None))
    if any(p.weight_width(a) != 4 for a in ptrs):
        raise ValueError('unexpected Shared format')
    mid = p.buffer('shared.mid', ROWS, INNER, p.tt.bfloat16, pool=pool)
    jobs, _ = table([(ptrs, np.arange(b), np.ones(b, np.float32))], b)
    jobs[0, 74:77] = [t.buffer_address() for t in (x, mid, y)]
    meta = p.const(jobs)
    # Both restore the FP32 prefix in DST, so the sums keep the order of K.
    up, down = getattr(p, 'stash', {}).pop('shared', (None, None))
    shared_gu(p, x, mid, meta, ptrs, beside, up)
    shared_down(p, mid, y, meta, ptrs, down)


def _program(tt, device, name, flags, tensors, make_args, buffers, fp32, corner=False, stash=None):
    """corner: the last worker has no other part than to receive the multicast, on one of its data movers. The first buffer is the place of that. stash: where the weights,
    the second one, may be in L1 already, behind their line (weight_prefetch.py)."""
    grid = device.compute_with_storage_grid_size()
    if (grid.x, grid.y) != (11, 10):
        raise ValueError('pool requires the P150A 11x10 worker grid')
    everywhere = cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(10,9))])
    dm, tr = tt.RuntimeArgs(), tt.RuntimeArgs()
    for core in range(110-corner):
        dm[core%11][core//11], tr[core%11][core//11] = make_args(core)
    receive = dm
    if corner:
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(10,8)),tt.CoreRange(tt.CoreCoord(0,9),tt.CoreCoord(9,9))])
        flags['SHARED_CORNER'], receive = 1, tt.RuntimeArgs()
        for core in range(110):
            receive[core%11][core//11] = make_args(core)[0]
    if stash is not None:
        flags['SHARED_STASH'] = STASH_HEAD
    flags.update(RAPIDTT_WORKERS=110, RAPIDTT_ROWS=8, RAPIDTT_BFP_PHASE=2)
    defs = [(k,str(v)) for k,v in flags.items()]
    access = [p for t in tensors for p in tt.TensorAccessorArgs(t).get_compile_time_args()]
    def kernel(label, cfg, rt, args, cores=cores):
        path, rev = _source(label)
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, compile_time_args=args,
                                   runtime_args=rt, config=cfg, compiler_include_paths=[str(KERNELS)],
                                   defines=defs + [('GRAPH_REV',rev)])
    cbs=[]
    if sum(page*n for _,_,page,n,_ in buffers)>EXPERT_CB_BYTES:
        raise ValueError('pool CBs exceed reserved L1')
    tile=tt.TileDescriptor(8,32,False)
    for ids,dtype,page,n,short in buffers:
        cbs.append(tt.CBDescriptor(page*n,cores if cbs else everywhere,[tt.CBFormatDescriptor(i,dtype,page,tile if short else None)
                                                 for i in ids]))
    if stash is not None:
        gap = stash-sum(page*n for ids,_,page,n,_ in buffers if 1 not in ids)
        if gap <= 0 or corner:
            raise ValueError('the buffers of this program reach the weights in L1')
        cbs += [*(tt.CBDescriptor(n,cores,[tt.CBFormatDescriptor(i,tt.uint32,n)]) for i,n in ((STASH_GAP,gap),(STASH_HEAD,64))), cbs.pop(1)]
    cfg=tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,fp32_dest_acc_en=True)
    unpack=tt.UnpackToDestMode
    cfg.unpack_to_dest_mode=[unpack.UnpackToDestFp32 if i in fp32 else unpack.Default for i in range(64)]
    read=tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0,tt.NOC.NOC_0)
    write=tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1,tt.NOC.NOC_1)
    return tt.ProgramDescriptor(kernels=[kernel(name+'_io',read,dm,[0]+access),kernel(name+'_io',write,receive,[1]+access,everywhere),
                                         kernel(name+'_compute',cfg,tr,[])],cbs=cbs)


def shared_program(tt,device,src,dst,jobs,batch,ptrs,box,mid,gate,corner=False,stash=None):
    if not (1<=batch<=8 and box and mid and all(ptrs)):
        raise ValueError('invalid Shared job')
    flags=dict(POOL_GU=int(gate),RAPIDTT_GRID_X=11,RAPIDTT_GRID_Y=10)
    def args(w):
        return [src.buffer_address(),dst.buffer_address(),w,batch,*ptrs,box,mid,jobs.buffer_address()],[w]
    u,b,f=tt.uint32,tt.bfloat16,tt.float32
    cbs=[([0],b,512,160 if gate else 72,True),([1,4],tt.bfloat4_b,576,(28 if gate else 14)*8,False),
         ([2],f,4096,1,False),([3],u,64,16,False),([10],u,320,1,False),
         ([16],b if gate else f,512 if gate else 1024,1,True),([17],f,1024,2,True)]
    return _program(tt,device,'v41_expert_shared',flags,(src,dst),args,cbs,(2,),corner,stash)


def shared_gu(g, x, mid, jobs, ptrs, beside=None, stash=None):
    """72 Gate/full owners + 38 Up-prefix helpers; FP32 prefix restored to DST, exact K continuation."""
    desc = shared_program(g.tt, g.device, x, mid, jobs, g.batch, ptrs, expert_mailbox(g),
                          g.dev.expert_set.mid[g.card], True, beside is not None, stash)
    if beside is not None:
        return combine(g, ([x, jobs, mid], desc), beside)
    g.append(g.tt.generic_op, [x, jobs, mid], desc)


def shared_down(g, mid, y, jobs, ptrs, stash=None):
    """Ordered split-K Shared Down across 110 workers (max 14 pages/worker) with light-core L1 mid multicast."""
    desc = shared_program(g.tt, g.device, mid, y, jobs, g.batch, ptrs, expert_mailbox(g),
                          g.dev.expert_set.mid[g.card], False, stash=stash)
    g.append(g.tt.generic_op, [mid, jobs, y], desc)
