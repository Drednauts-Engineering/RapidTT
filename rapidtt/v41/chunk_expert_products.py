"""The matrices of the experts of a chunk: every expert once, for all rows that chose it, 32 rows at a time."""
from . import weight_stream, expert_store
from .graph import KERNELS, _source, _backing
from .chunk_buffers import guard
from .chunk_expert_jobs import SLOTS
from ..spec import HUB, MODEL
from functools import cache
import numpy as np
# Gate and Up run in 6 bands on 108 cores, Down in 5 on 100. v41_chunk_expert_lists.cpp shares the experts out among them.
# Eleven or thirteen one-row bands were slower on four cards: hot experts made them wait for each other.
GU_BANDS,DN_BANDS=6,5
GU_TI_PAGES=32  # of packets for each data mover, 8 * GU_TI_CHUNK. With GU_CB16 the CBs of Gate take 1,008,512 B of 1,015,808 B
DN_TI_PAGES=24  # 8 * DN_TI_CHUNK
TI_PAGE=2560    # a packet has 2,048 of them, and the exponents of its tiles 512
GU_TI_TRID=4    # chunks of a data mover in flight
DN_TI_TRID=4
GU_TI_CHUNK=4   # the data movers take turns
DN_TI_CHUNK=3   # divides 9 and DN_TI_PAGES
DN_TI_ALL=3     # panels of a compact expert from which on Down makes all of its stripes first (v41_chunk_expert_groups.hpp)
GU_CB16=4
SPLITTERS=8     # cores of v41_chunk_expert_lists.cpp
MAILBOX=240     # words of the flags on every core
LEFT=247        # word of u4.work: how many results a dispatch has left for a second pass, if there may be one (chunk_expert_jobs.dispatch)
TOP_K=MODEL.moe.top_k
HIDDEN_TILES,INNER_TILES=MODEL.hidden//32,MODEL.moe.inner//32
ROW_BYTES=4*MODEL.hidden  # FP32


@cache
def caps(n):
    if n not in (1024,2048,4096):raise ValueError(n)
    terms=min(TOP_K*n,9216 if n==4096 else 7808)
    panels=(terms+31*SLOTS)//32
    assert panels<=512 and panels*HIDDEN_TILES*2048<=terms*ROW_BYTES and TOP_K*1024<=terms
    return panels,terms


SECOND=caps(4096)[1]*ROW_BYTES  # of GDDR on every card, for the results of the second pass over a whole chunk. The first one's have been there before


def split(q,jobs,pages,twice=False):
    """In the third row of cores: v41_chunk_expert_places.cpp has some of the first two at the same time (chunk_experts.fuse_rowmap)."""
    cap,terms=caps(q.batch);tt=q.tt
    work=q.temp('jobs.work',GU_BANDS+DN_BANDS,256);fault=q.locals['jobs.fault']=q.const(np.zeros((1,16),'I'))
    io=[jobs,q.temp('jobs.addr',SLOTS,16),q.temp('jobs.slots',cap,64),work,fault]
    cores=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,2),tt.CoreCoord(SPLITTERS-1,2))])
    args=tt.RuntimeArgs()
    for i in range(SPLITTERS):
        args[i][2]=[i,SPLITTERS,SPLITTERS,*(t.buffer_address() for t in io),int(pages.shape[0]) if pages is not None else 0]
    scratch=SLOTS*320+max(2*GU_BANDS*1024+SLOTS*64,-(-cap//(SPLITTERS-2))*256+16*320)
    path,rev=_source('v41_chunk_expert_lists')
    kernel=tt.KernelDescriptor(kernel_source=path,core_ranges=cores,compile_time_args=tt.TensorAccessorArgs(_backing(jobs)).get_compile_time_args(),
        runtime_args=args,config=tt.ReaderConfigDescriptor(),compiler_include_paths=[str(KERNELS)],
        defines=[('GRAPH_REV',rev),('GRAPH_SIDE','0'),('EXPERTS_PANELS',str(cap)),('CHUNK_ROWS',str(q.batch)),('EXPERTS_TERMS',str(terms)),*([('EP_TWICE','1')] if twice else [])])
    q.append(tt.generic_op,io,tt.ProgramDescriptor(kernels=[kernel],cbs=[tt.CBDescriptor(scratch,cores,[tt.CBFormatDescriptor(0,tt.uint32,64)])]))
    return work


def execute(batch,pages):
    from .chunk_views import View
    q=batch.q;cap,terms=caps(q.batch)
    x=View(batch.y,cap*HIDDEN_TILES,1024,q.tt.bfloat16,2048,0)
    y=View(batch.mid,cap*INNER_TILES,1024,q.tt.bfloat16,2048,0)
    assert batch.y.shape[0]>=terms and batch.y.shape[1]==MODEL.hidden
    work=split(q,batch.jobs,pages,batch.twice)
    meta=q.locals['jobs.slots'];address=q.locals['jobs.addr'];fault=q.locals['jobs.fault']
    q.op('v41_chunk_expert_rows',[batch.rotated,meta,x,work],work=cap*HIDDEN_TILES//8,scratch=66560,dual=True)
    if batch.lots:batch.lots.wait(q,q.layer,0,fault)
    return [grouped(q,x,y,meta,address,work,True,pages,fault),
            grouped(q,y,batch.y,meta,address,work,False,pages,fault)]


def mailbox(g):
    key='jobs.cast'
    if key not in g.weights:
        tt=g.tt;a=np.zeros((110,MAILBOX),'I')
        cfg=tt.create_sharded_memory_config(a.shape,tt.CoreGrid(y=10,x=11),tt.ShardStrategy.HEIGHT,
                                            orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[key]=weight_stream.host_u32(tt,a).to(g.device,cfg)
    return g.weights[key]


def grouped(g,x,y,tuples,index,tasks,gate,pages,fault):
    tt=g.tt;gx=9 if gate else 10;xt=HIDDEN_TILES if gate else INNER_TILES
    grid=g.device.compute_with_storage_grid_size()
    if (grid.x,grid.y)!=(11,10):raise ValueError('unexpected grid')
    bands=GU_BANDS if gate else DN_BANDS
    box=mailbox(g);h=expert_store.h_tile(g)
    tensors=[x,y,tuples,index,h,box,tasks,pages if pages is not None else index,fault]
    base=[t.buffer_address() for t in tensors]
    ranges=[tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(gx-1,9))]
    if gate:
        ranges.append(tt.CoreRange(tt.CoreCoord(9,0),tt.CoreCoord(10,8)))
    cores=tt.CoreRangeSet(ranges)
    nworkers=bands*2*gx
    data=tt.RuntimeArgs();math=tt.RuntimeArgs()
    for row in range(10):
        for col in range(gx):
            data[col][row]=[row*gx+col,nworkers,0,*base]
            math[col][row]=[0]
    if gate:
        for bx in range(2):
            for by in range(9):
                wid=90+bx*9+by
                data[9+bx][by]=[wid,nworkers,0,*base]
                math[9+bx][by]=[0]
    warm_mode=2 if g.dev.expert_set.warm_packet==1920 else 1
    cb20_pages=GU_TI_PAGES if gate else DN_TI_PAGES
    ti_trid=GU_TI_TRID if gate else DN_TI_TRID
    ti_chunk=GU_TI_CHUNK if gate else DN_TI_CHUNK
    defs=dict(
        EXPERT_COLD=1,EXPERT_WARM=warm_mode,EXPERT_SWIZZLED=1,
        EXPERT_HOT_SLOTS=2*xt//8//(5 if gate else 3),RAPIDTT_BURST=5 if gate else 3,
        RAPIDTT_STRIPES=INNER_TILES if gate else HIDDEN_TILES,U3_GATE=int(gate),RAPIDTT_ROWS=32,
        EXPERTS_BANDS=bands,EXPERTS_CB20_PAGES=cb20_pages,
        EXPERTS_TI_TRID=ti_trid,EXPERTS_TI_ALL=DN_TI_ALL,EXPERTS_TI_CHUNK=ti_chunk,
    )
    if g.card==HUB and getattr(g.dev,'fetch',None) is not None:defs['EXPERTS_BROUGHT']=1        # borrowed cores bring some experts (chunk_expert_fetch.py)
    def kernel(side,cfg):
        src,rev=_source('v41_chunk_expert_products_compute' if side is None else 'v41_chunk_expert_products_io')
        return tt.KernelDescriptor(kernel_source=src,core_ranges=cores,
            compile_time_args=[xt//8,int(gate)] if side is None else tt.TensorAccessorArgs(_backing(x)).get_compile_time_args(),
            runtime_args=math if side is None else data,config=cfg,compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side or 0)),*((k,str(v)) for k,v in defs.items())])
    cfg=tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,fp32_dest_acc_en=True,math_approx_mode=False)
    u=tt.UnpackToDestMode
    cfg.unpack_to_dest_mode=[u.UnpackToDestFp32 if i in (20,21) else u.Default for i in range(64)]
    ks=[kernel(0,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0,tt.NOC.NOC_0)),
        kernel(1,tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1,tt.NOC.NOC_1)),kernel(None,cfg)]
    sizes=[]
    def cb(ids,kind,pitch,n):
        if isinstance(ids,int):ids=[ids]
        sizes.append(pitch*n)
        return tt.CBDescriptor(pitch*n,cores,[tt.CBFormatDescriptor(i,kind,pitch) for i in ids])
    blocks=xt//8
    if gate and (blocks%GU_TI_CHUNK or GU_TI_PAGES%GU_TI_CHUNK or not 0<GU_TI_PAGES):
        raise ValueError('GU_TI_PAGES')
    if not gate and (blocks%DN_TI_CHUNK or DN_TI_PAGES%DN_TI_CHUNK or not blocks<=DN_TI_PAGES<=6*blocks):
        raise ValueError('DN_TI_PAGES')
    weight=4*2*xt
    cbs=[
        cb(0,tt.bfloat16,2048,xt*(1 if gate else 2)),
        cb(1,tt.bfloat4_b,576,128 if gate else weight),     # Gate and Up: a stripe of both in the packets of host RAM, and their dictionaries
        cb(2,tt.uint32,64,70 if gate else 72),
        cb(16,tt.bfloat16 if gate else tt.float32,2048 if gate else 4096,GU_CB16 if gate else 16),
        cb([10,11],tt.uint32,1024,1),
        cb(22,tt.uint32,256,4 if gate else 1),
        *(tt.CBDescriptor(TI_PAGE*cb20_pages,cores,[tt.CBFormatDescriptor(i,tt.uint32,TI_PAGE,tt.TileDescriptor(16,32,False))]) for i in (20,21)),
        cb(23,tt.uint32,64,8),
    ]
    sizes.append(2*TI_PAGE*cb20_pages)
    sizes.append(320*weight)
    cbs.append(tt.CBDescriptor(320*weight,cores,[
        tt.CBFormatDescriptor(6,tt.bfloat4_b,320),
        tt.CBFormatDescriptor(19,tt.bfloat4_b,320),
        tt.CBFormatDescriptor(17,tt.uint32,320,tt.TileDescriptor(4,16,False)),
    ]))
    if gate:cbs.extend([cb(24,tt.bfloat16,2048,1),cb(26,tt.bfloat16,2048,8)])
    guard(g.card,sum(sizes))
    g.append(tt.generic_op,tensors,tt.ProgramDescriptor(kernels=ks,cbs=cbs))
    return sum(sizes)
