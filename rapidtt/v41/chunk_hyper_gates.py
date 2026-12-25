"""The gates of the residual streams for all rows of a chunk, with the matrix that the steps have on the card (fpu_products.py).

It has one stripe, and 40 parts of its inputs. Their FP32 results are added in the order of the steps: 16, 16 and 8 of them.
Three programs follow each other, so none waits for the slab of another one.
"""
from . import parallel, fpu_products
from ..spec import MODEL
from .index import program


def mixes(g, h, prefix, gates):
    b,name = g.batch,prefix+'fn.weight'
    if (b not in (32,64,128,256) or tuple(h.shape)!=(b,MODEL.streams_dim) or
            tuple(gates.shape)!=(b,32)):
        raise ValueError('invalid prefill MFPU shape')
    key = ('vec_mfpu',name)
    if key not in g.weights:
        g.weights[key] = g.const(fpu_products._pages(g.dev.weight(name)))
    w,slab = g.weights[key],parallel._slab(g)
    tt = g.tt
    fp,bf = tt.float32,tt.bfloat16
    cfg = {'CHUNK_PANELS': b//32}
    program(g,'v41_chunk_gates_pack',[h,slab],config=cfg,work=(b//8)*80,
            buffers={0:(fp,4096,4),1:(tt.uint32,64,128),16:(bf,2048,6)},unpack=(0,))
    program(g,'v41_chunk_gates_product',[w,slab],work=40,config=cfg,
            buffers={0:(bf,2048,32),1:(bf,2048,16),2:(tt.uint32,64,32),16:(fp,4096,2)})
    program(g,'v41_chunk_gates_fold',[gates,slab],work=b//4*2,config=cfg,
            buffers={0:(fp,4096,6),16:(fp,4096,2)},unpack=(0,))
    program(g,'v41_hyper_gates',[h,g.input(prefix+'scale.weight'),g.input(prefix+'base.weight'),gates],
            work=g.batch,config={'RAPIDTT_HC_BURST':5},unpack=(0,1),
            buffers={0:(fp,4096,2),1:(fp,4096,10),16:(fp,4096,1)})
