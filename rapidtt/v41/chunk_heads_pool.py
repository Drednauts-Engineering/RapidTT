"""FlashMLA planes of 32-query panels on disjoint 11x5 rectangles, which read their records from the page pool.

append()    a panel on each plane. chunk_records.attend launches eight of them after chunk_heads_slab. The card decides which of the two does the work: these planes only
            when the records that the 512 queries selected did not fit into the compact slab (record_meta).
direct()    two panels on each, all of whose queries see at most 512 records: the first rows of a text (chunk_records.ways).
"""
from .chunk_heads import layout, mailbox
from .kv_plan import plan, plane_rows, page_table
from .graph import KERNELS, _source, _panel_args
from .chunk_buffers import guard
from .chunk_matrix_shapes import ATTN, HEADS
from ..spec import MODEL

CONSUMERS=32        # of the 55 cores of a plane


def _checked(terms):
    """The graph and the plan of these panels."""
    g=terms[0][0]
    spec=plan(g.layer,32)
    look=MODEL.layers[g.layer].mixer.lookup
    if not look or 'RAPIDTT_PAGED_KV' not in spec.config:raise ValueError('expected a layer with a KV plane in the page pool')
    for c,q,window,records,selected,coeff,out in terms:
        if (tuple(window.shape) not in ((160,512),(g.slots*160,512)) or tuple(q.shape)!=(32*HEADS,ATTN.head_dim) or
                tuple(out.shape)!=(HEADS*ATTN.head_dim//32,1024) or tuple(coeff.shape)!=(32,128) or
                tuple(selected.shape)!=(32,look.keep) or tuple(records.shape)!=(plane_rows(spec.capacity),96)):
            raise ValueError('wrong Q64 geometry')
    return g,spec,look.ratio


def _slots(window):
    """Rows of a slot in this window. 0: it has only one."""
    return 160 if window.shape[0]>160 else 0


def append(pair,meta):
    g,spec,ratio=_checked(pair)
    assert len(pair)==2 and g.slots>=1
    params=[]; ts=[]
    for plane,(c,q,window,records,selected,coeff,out) in enumerate(pair):
        args=[q,window,records,selected,g.input(f'blk.{g.layer}.attn_sinks.weight'),out,mailbox(g),c.ctrl]
        pt=page_table(c)
        params.append([*(t.buffer_address() for t in args),ratio,g.part,55*plane,coeff.buffer_address(),
                       pt.buffer_address(),_slots(window),meta.buffer_address()])
        ts.extend([*args,pt,meta,coeff])
    _launch(g,'v41_chunk_heads_pool_io',params,ts,{**spec.config,'RAPIDTT_PT_TENSOR_IDX':'12'},panels=1,groups=6)


def direct(terms):
    g,spec,ratio=_checked(terms)
    if len(terms)!=4:raise ValueError('two panels for each plane')
    params=[]; ts=[]
    for plane in range(2):
        some=terms[2*plane:2*plane+2]
        common=[some[0][3],g.input(f'blk.{g.layer}.attn_sinks.weight'),mailbox(g)]
        pt=page_table(g)
        params.append([*(t.buffer_address() for t in common),ratio,g.part,55*plane,pt.buffer_address()])
        ts+=[*common,pt]
        for c,q,window,_,_,coeff,out in some:
            args=[q,window,out,c.ctrl,coeff]
            params[-1]+=[*(t.buffer_address() for t in args),_slots(window)]
            ts+=args
    _launch(g,'v41_chunk_heads_first_io',params,ts,spec.config,panels=2,groups=1)


def _launch(g,io,params,ts,defs,panels,groups):
    """panels: of a plane. groups: of 32 records, that a core that decodes them can hold."""
    tt=g.tt
    def rect(x,y,w,h):
        return tt.CoreRange(tt.CoreCoord(x,y),tt.CoreCoord(x+w-1,y+h-1))
    parts=[[],[]]
    for y in (0,5):
        parts[0].extend((rect(0,y,11,2),rect(0,y+2,10,1)))
        parts[1].extend((rect(10,y+2,1,1),rect(0,y+3,11,2)))
    cores=tt.CoreRangeSet([rect(0,0,11,10)])
    buf={**layout(tt,True),5:(tt.float32,4096,2),17:(tt.bfloat16,2048,4),12:(tt.uint32,1024,1),0:(tt.uint32,4096,4),
         1:(tt.bfloat16,2048,4),13:(tt.uint32,2048,2*panels),7:(tt.float32,4096,16),11:(tt.uint32,4096,24),
         14:(tt.uint32,6144,1),16:(tt.float32,4096,16*groups)}
    guard(g.card,sum(size*n for _,size,n in buf.values()))
    cbs=[tt.CBDescriptor(size*n,cores,[tt.CBFormatDescriptor(i,dtype,size)])
         for i,(dtype,size,n) in buf.items()]
    kernels=[]
    accessor=tt.TensorAccessorArgs(ts[0])
    static=accessor.get_compile_time_args()
    for dec,(offset,count) in enumerate(((0,CONSUMERS),(CONSUMERS,55-CONSUMERS))):
        region=tt.CoreRangeSet(parts[dec])
        data,math=tt.RuntimeArgs(),tt.RuntimeArgs()
        for plane in range(2):
          for i in range(count):
            y,x=divmod(i+offset+55*plane,11)
            math[x][y]=[1]
        def kernel(suffix,cfg,rt,static,side=0):
            path,rev=_source(io if suffix=='io' else 'v41_chunk_heads_pool_compute' if dec else 'v41_chunk_heads_window_compute')
            io_defs,kwargs=[],{}
            if suffix=='io':
                io_defs,kwargs=_panel_args(accessor,count,count,params[0]+params[1],RAPIDTT_CHUNK_PAIR=len(params[0]))
            return tt.KernelDescriptor(kernel_source=path,core_ranges=region,
                compile_time_args=static,runtime_args=rt,config=cfg,compiler_include_paths=[str(KERNELS)],
                defines=[('GRAPH_REV',rev),('GRAPH_SIDE',str(side^dec)),('CHUNK_DECODER',str(dec)),
                         ('CHUNK_ADAPT','1'),*defs.items(),*io_defs],**kwargs)
        cfg=tt.ComputeConfigDescriptor(math_fidelity=tt.MathFidelity.HiFi4,fp32_dest_acc_en=True,math_approx_mode=False)
        u=tt.UnpackToDestMode
        cfg.unpack_to_dest_mode=[u.UnpackToDestFp32 if i in (0,4,5,25,26) else u.Default for i in range(64)]
        kernels.extend([kernel('io',tt.ReaderConfigDescriptor(),data,static),
                        kernel('io',tt.WriterConfigDescriptor(),data,static,1),
                        kernel('compute',cfg,math,[])])
    g.append(tt.generic_op,ts,tt.ProgramDescriptor(kernels=kernels,cbs=cbs))
