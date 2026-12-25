"""Owner-only rectangular work and retained state.

Only CQ-local L1, never shared across physical devices. A device executes these
commands in order, including the boundary between plans and eager/trace runs.
"""
import numpy as np
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .weight_stream import host_u32

# Bytes within each height-sharded page; transpose slots for A and Router
# are mutually exclusive between commands. Mailboxes are topology-specific.
INPUT = 8320                    # 8 KiB image + 8 x 16-byte row status
PARTIAL = 1664                  # X:1280 + 5 x 64-byte partials + alignment
QB = INPUT + PARTIAL
TREE = QB + 512
LOW = TREE + 512
STRIDE = LOW + 512
# The layers in which a leaf computes a band of 80 stripes of its columns of the second n-gram projection.
BANDS = tuple(range(3, 13, 10*LAYOUT.ranks*80*32//MODEL.ngram_kv_dim))
ENGRAM = f'blk.{MODEL.ngram_layers[1]}.engram_kv.weight'


def slab(g, name='slab.l1', size=STRIDE):
    if name not in g.weights:
        tt = g.tt
        grid = g.device.compute_with_storage_grid_size()
        if (grid.x,grid.y) != (11,10) or size%64:
            raise ValueError('expected 11x10 P150A worker grid and aligned shards')
        data = np.zeros((110,size//4),np.uint32)
        cfg = tt.create_sharded_memory_config(data.shape,tt.CoreGrid(y=10,x=11),tt.ShardStrategy.HEIGHT,
                                              orientation=tt.ShardOrientation.ROW_MAJOR)
        g.weights[name] = host_u32(tt,data).to(g.device,cfg)
    return g.weights[name].buffer_address()


def both(g, left, right):
    """Two programs for one launch, (tensors, descriptor) each. Both descriptors were built for disjoint physical rectangles; K-order,
    per-worker CB data types and per-kernel math settings are unchanged."""
    (a,da),(b,db) = left,right
    return [*a,*b], g.tt.ProgramDescriptor(kernels=list(da.kernels)+list(db.kernels), cbs=list(da.cbs)+list(db.cbs))


def combine(g, left, right):
    g.append(g.tt.generic_op, *both(g,left,right))


def precompute(group, layer, src=None):
    """Stage L14 on the c1 leaves. K-complete 80-stripe bands, five for each of two leaves.

    No attention state is consumed; only the gate/add remains at L14. The
    next attention's Q_a can run on c0 while each leaf fills its own packet.
    """
    from . import parallel, weight_stream
    g,p,e = group.g,group.peer,group.edges
    b,owner = g.batch,g.rank==LAYOUT.ngram_rank
    start,join = MODEL.ngram_layers
    dim,half = MODEL.ngram.width,MODEL.ngram_kv_dim//LAYOUT.ranks
    pages = parallel.wire_pages(b,half*4)
    direct,hub = e.direct,(LAYOUT.ngram_rank,HUB)
    own = parallel.cards(group)
    if layer==start:
        x=p.bf16(b,dim)
        ways=[direct.one(own,hub,(rank,LEAF),src,x,'ngram14.x') for rank in range(LAYOUT.ranks)]
        if owner:direct.send(g,*ways)
        group.ngram14 = x,p.temp('ngram14.y',pages,512),ways[g.rank]
    elif layer in BANDS:
        x,y,way=group.ngram14
        first=BANDS.index(layer)*80
        if not first:direct.wait(p,way)                 # it has been there for long
        name=ENGRAM+parallel.SUFFIX
        card,n,k,w=p.dev.pinned[name]
        if (card,n,k,p.weight_width(w)) != (LEAF,half,dim,8):
            raise ValueError('expected leaf-only L14 halves')
        jobs=parallel._jobs(p,(w,0,0))
        m=weight_stream.tile_m(b)
        box=slab(p,'ngram14.cast',512) if m==8 else 0
        desc=weight_stream.descriptor(p.tt,p.device,(n//len(BANDS),k,1,weight_stream.LINEAR),x,y,jobs,1,y,m,
            bits=8,tp_wire=True,tp_dense=True,quarter=m==8,band=first,mailbox=box)
        p.append(p.tt.generic_op,[x,y],desc)
    elif layer==join:
        # Every leaf writes its half of the columns into the rows of the owner's hub.
        _,y,_=group.ngram14
        del group.ngram14
        out=g.temp('engram.kv',b,MODEL.ngram_kv_dim) if owner else None
        ways=[direct.one(own,(rank,LEAF),hub,y,parallel.Place.there(b,MODEL.ngram_kv_dim*4,rank*half*4,half*4,tensor=out),'ngram14.y') for rank in range(LAYOUT.ranks)]
        direct.send(p,ways[g.rank])
        if owner:
            direct.wait(g,*ways)
            return out
