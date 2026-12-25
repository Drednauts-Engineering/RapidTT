"""Whole-expert grouped prefill: dispatch the rows of an interval, then run every expert once."""
import numpy as np
from . import expert_store, expert_jobs as only
from ..spec import HUB, LAYOUT, MODEL
from .chunk_buffers import guard
from .graph import KERNELS, _source


SLOTS = 192  # experts of one rank: the most a card can be asked for (v41_chunk_expert_lists.cpp)


def table(g):
    """A job table: a page for each expert, then those with the rows of all."""
    return g.temp('scratch.jobs',SLOTS+(MODEL.moe.top_k*g.batch+46)//40,80)


def dispatch(g,route,x,mid,y,index,survey,shard=None,later=None,lots=None):
    """later: the table of a second pass over a whole chunk. It gets the experts for whose rows the first one has no room, and chunk_expert_products.split tells
    the host how many rows these are. Their results go behind those of the first pass. lots: a chunk_expert_fetch.Lots, if the experts of host RAM
    have come to homes on the hub before."""
    dev, l, b = g.dev,g.layer,g.batch
    if (b%128 or b not in (1024,2048,4096) or
            tuple(route.shape)!=(b,32) or tuple(index.shape)!=(b,16)):
        raise ValueError('a pass over the experts has 1,024, 2,048 or 4,096 rows')
    pages = SLOTS+(MODEL.moe.top_k*b+46)//40
    jobs = g.temp('layer.count',1,80) if survey else table(g)
    key = ('supply.stats',l)
    if key not in g.weights:
        g.weights[key] = g.const(np.zeros((1,16),'I'))
    ts=[route,only._bank(g,shard,lots),x,mid,y,index,jobs,*([] if later is None else [later]),g.weights[key]]
    args=[b,50 if LAYOUT.layer_rank(l)==g.rank else 10,0]
    defs=dict(CHUNK_ROWS=b)
    if later is not None:
        if survey or b!=4096:raise ValueError('only a whole chunk has a second pass')
        defs['EP_TWICE']=1
    if lots is not None and (survey or b not in (1024,4096)):raise ValueError('only a whole chunk and its quarters have experts that come to homes')
    if l in getattr(dev,'mirror_layers',()):defs['EP_MIRROR_CARD']=g.card
    # Bank, empty job, CSR, pair slab, alignment line, stats, mirror, 64-row inverse DMA.
    scratch=4*(MODEL.moe.experts*4+b*38+80*(1+pages))+64*(1+1+1+64)  # 32-word route rows (was 16)
    slots=dev.panel_slots.get(l,())
    if not g.card and dev.panel_cache and slots:
        cache,bounds=only._panel_cache(g,slots)
        ts.extend(cache); args.extend(bounds)
        defs['RAPIDTT_PANEL_CACHE']=1
        scratch+=4*only._PANEL_WORDS+64
    guard(g.card,scratch)
    # Single 4096 admission: one 650 KiB scratch on one dispatch worker.
    from .chunk_expert_products import caps
    defs['EXPERTS_TERMS']=caps(b)[1]
    if survey:defs['WINDOW_SURVEY']=1
    if g.card==HUB and g.experts_later:
        # A whole chunk on the hub, the critical card, only publishes the inverse map: 6 words per row in 2 KiB pages, and
        # one page more (112 KiB). chunk_experts.fuse_rowmap writes the row map from it.
        inv=g.ep_buf.get('passes.inv')
        if inv is None:inv=g.ep_buf['passes.inv']=g.empty((4*MODEL.moe.top_k*b+2047)//2048+1,512)
        defs['EXPERTS_DEFER_ROWMAP']=1;defs['EXPERTS_INV_ARG']=len(ts)+len(args)
        args.append(inv.buffer_address());g.expert_places=inv
    if not survey and b==4096:
        # 32 cores on (0..7, 0..3); chunk_experts.fuse_rotate gives the other 78 to the rotation.
        from .graph import _backing
        from . import chunk_expert_products
        tt=g.tt
        nw=32;cb_sz=458752
        guard(g.card,cb_sz)
        box=chunk_expert_products.mailbox(g)
        defs['EXPERTS_MBOX_ARG']=len(ts)+len(args)
        args.append(box.buffer_address())
        cores=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0,0),tt.CoreCoord(7,3))])
        params=[t.buffer_address() for t in ts]+list(args)
        rt=tt.RuntimeArgs()
        for w in range(nw):
            rt[w&7][w>>3]=[w,nw,nw,*params]
        path,rev=_source('v41_chunk_expert_jobs')
        k=tt.KernelDescriptor(
            kernel_source=path,core_ranges=cores,
            compile_time_args=tt.TensorAccessorArgs(_backing(ts[0])).get_compile_time_args(),
            runtime_args=rt,config=tt.ReaderConfigDescriptor(),compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV',rev),('GRAPH_SIDE','0'),*((dk,str(dv)) for dk,dv in defs.items())])
        cbs=[tt.CBDescriptor(cb_sz,cores,[tt.CBFormatDescriptor(0,tt.uint32,64)])]
        g.append(tt.generic_op,list(ts)+[box],tt.ProgramDescriptor(kernels=[k],cbs=cbs))
        return jobs
    g.op('v41_chunk_expert_jobs',ts,args=args,work=1,scratch=min(scratch,350*1024),defines=defs)
    if scratch>350*1024:
        tt=g.tt;desc=g.ops[-1][2]
        desc.cbs=[tt.CBDescriptor((scratch+63)//64*64,desc.kernels[0].core_ranges,[tt.CBFormatDescriptor(0,tt.uint32,64)])]
    return jobs


class Expert:
    """shard: of the experts, if the rank has several and computes one at a time (chunk_experts_few.py)."""
    twice=False     # one of two passes over the same rows
    lots=None       # the experts of host RAM have come to homes: of this layer from the end of the one before on
    def __init__(self,q,x,route,shard=None):
        self.q,self.x,self.route,self.shard=q,x,route,shard
        b=q.batch
        # At most 7 padded slots per expert. Gate spill uses dead FP32 Y
        # in 16KiB interleaved pages; Down spill stays in packed middle.
        pairs=MODEL.moe.top_k*b
        assert max(0,(pairs+7*SLOTS)//8*(MODEL.hidden//256)-110*48)*4096<=pairs*4*MODEL.hidden
        self.index=q.temp('scratch.index',b,16)
        self.rotated=q.buffer('scratch.rotated',b,MODEL.hidden,q.tt.bfloat16)
        self.mid=q.locals['scratch.mid']
        self.y=q.locals['scratch.y']

    def assign(self,survey,later=None,lots=None):
        """later: the second pass, which has the room behind this one's in Y. lots: see dispatch()."""
        if later:
            self.twice=later.twice=True
            later.jobs=table(later.q)
        self.lots=lots
        self.jobs=dispatch(self.q,self.route,self.rotated,self.mid,self.y,self.index,survey,self.shard,later and later.jobs,lots)

    def stream(self,rotate=True):
        """rotate: not if the rotated input is still there, from the other shard."""
        from . import chunk_expert_products
        q,tt=self.q,self.q.tt
        pages=q.dev.weight_pages.meta if q.card==HUB else None
        if q.card==HUB and pages is None:raise ValueError('no x16 weight map')
        if rotate:
            h=expert_store.h_tile(q)
            q.append(tt.generic_op,[self.x,self.rotated,h],expert_store.rotate_program(tt,q.device,self.x,self.rotated,h,q.batch))
        chunk_expert_products.execute(self,pages)
