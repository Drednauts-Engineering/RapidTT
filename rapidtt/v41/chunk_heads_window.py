"""Four full causal window planes, fused inverse to face-major BF16 O_a."""
from .chunk_heads import layout, mailbox
from .graph import KERNELS, _source, _backing
from .chunk_buffers import guard
from .chunk_matrix_shapes import ATTN, HEADS
from .kv_plan import plan, slot_positions


def append(planes):
    g=planes[0][0]
    assert len(planes)==4 and g.slots>=1 and not plan(g.layer,32).capacity
    tt=g.tt;ts=[]
    def ranges(first,last):
        parts=[]
        while first<last:
            y,x=divmod(first,11);n=min(11-x,last-first)
            parts.append(tt.CoreRange(tt.CoreCoord(x,y),tt.CoreCoord(x+n-1,y)))
            first+=n
        return parts
    cores=tt.CoreRangeSet(ranges(0,104))
    active=tt.CoreRangeSet([a for b in range(4) for a in ranges(26*b,26*b+16)])
    buf={**layout(tt),5:(tt.float32,4096,2),3:(tt.float32,4096,80),4:(tt.float32,4096,5),24:(tt.float32,4096,5),
         26:(tt.float32,4096,1),27:(tt.float32,4096,2),17:(tt.bfloat16,2048,16)}
    buf[13]=(tt.uint32,2048,2)
    guard(g.card,sum(size*n for _,size,n in buf.values()))
    cbs=[tt.CBDescriptor(size*n,cores,[tt.CBFormatDescriptor(i,dtype,size)]) for i,(dtype,size,n) in buf.items()]
    data,math=tt.RuntimeArgs(),tt.RuntimeArgs()
    for b,(c,q,window,coeff,out) in enumerate(planes):
        w_rows,w_cols=tuple(window.shape)
        if (c.layer!=g.layer or w_rows not in (160, g.slots*160) or w_cols!=512 or
                tuple(q.shape)!=(32*HEADS,ATTN.head_dim) or tuple(coeff.shape)!=(32,128) or
                out.shape[0]!=HEADS*ATTN.head_dim//32 or out.buffer_page_size()!=2048):
            raise ValueError('wrong U5 Flash geometry')
        args=[q,window,g.input(f'blk.{g.layer}.attn_sinks.weight'),coeff,c.ctrl,out,mailbox(g)]
        ts.extend(args);params=[a.buffer_address() for a in args]
        for i in range(26):
            y,x=divmod(b*26+i,11);data[x][y]=[i,26,26,*params,26*b,g.part,160 if w_rows>160 else 0]
            if i<16:math[x][y]=[1]
    def kernel(suffix,cfg,rt,static,side=0):
        path,rev=_source('v41_chunk_heads_window_'+suffix)
        return tt.KernelDescriptor(kernel_source=path,core_ranges=active if suffix=='compute' else cores,
                compile_time_args=static,runtime_args=rt,config=cfg,compiler_include_paths=[str(KERNELS)],
                defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side)),('CHUNK_DECODER','0'),('CHUNK_ADAPT','0'),('WINDOW_W5','1')]
                        +[('RAPIDTT_SLOTS',str(g.slots)),('RAPIDTT_SLOT_CONTEXT',str(slot_positions(g.context)))])
    cfg=tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,fp32_dest_acc_en=True,
                                   dst_full_sync_en=True,math_approx_mode=False)
    u=tt.UnpackToDestMode
    cfg.unpack_to_dest_mode=[u.UnpackToDestFp32 if i in (0,4,5,25,26,27) else u.Default for i in range(64)]
    static=tt.TensorAccessorArgs(_backing(q)).get_compile_time_args()
    kernels=[kernel('io',tt.ReaderConfigDescriptor(),data,static),kernel('io',tt.WriterConfigDescriptor(),data,static,1),kernel('compute',cfg,math,[])]
    g.append(tt.generic_op,ts,tt.ProgramDescriptor(kernels=kernels,cbs=cbs))
