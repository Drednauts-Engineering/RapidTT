"""The weights that every card needs for the rows it owns, exchanged between the hosts once."""
import numpy as np
from . import fpu_products, dense_pages
from .chunk_router import BIASES
from .weight_shares import _exchange
from ..spec import LAYOUT, MODEL

# Of GDDR on the hub and on the leaf, for the second bank of images (chunk_layer_four.Chunk). prefill_mib (spec/room.py) has room for one, and on the
# hub for the shared expert twice.
BANK=6<<20,26<<20


def images(dev,link,l):
    # Only the host of a layer has its dense pages. They cross by the channel of weight_shares, whose frames have checksums.
    current=f'blk.{l}.';layer=MODEL.layers[l];out={};stage=dense_pages.Store(link.rank,dev.store)
    def transfer(key,shape,make):
        a=_exchange(link,LAYOUT.layer_rank(l),str(key),int(np.prod(shape)),make)
        out[key]=a.reshape(shape).copy()
    hidden,inner=MODEL.hidden,layer.ffn.shared_inner
    for op,n,k in (('gate',inner,hidden),('up',inner,hidden),('down',hidden,inner)):
        name=current+'ffn_'+op+'_shexp.weight'
        transfer('layer.'+op,(n//32*(k//256|1),1152),lambda:stage.get(name,n,k)[1])
    for op,shape in [('ffn_gate_inp.weight',(480,2048)),('hc_attn_fn.weight',(640,384)),('hc_ffn_fn.weight',(640,384))]:
        name=current+op
        transfer(('vec_mfpu',name),shape,lambda:fpu_products._pages(dev.weight(name)))
    for op in ('attn_norm.weight','ffn_norm.weight','hc_attn_scale.weight','hc_ffn_scale.weight',
               'hc_attn_base.weight','hc_ffn_base.weight',*(name+'.bias' for name in BIASES)):
        name=current+op
        n,=dev.store.tensors[name].shape
        transfer(name,(1,(n+15)//16*16),lambda:np.pad(dev.weight(name).astype('f').reshape(-1),(0,-n%16)))
    if layer.ngram:
        name=current+'engram_gate.weight'
        transfer(name,(MODEL.hc.streams,hidden),lambda:dev.weight(name))
    from .chunk_front import gamma_image
    if name:=gamma_image(l):
        # wire: every card runs attention_inputs for its own rows (FP32 KV-A gamma).
        transfer(name,(1,layer.mixer.kv_dim),lambda:np.ascontiguousarray(dev.weight(name),np.float32).reshape(1,-1))
    from .chunk_index_products import pack
    if l in MODEL.selectors:
        # Every card projects how much each head of the index counts, for its own rows.
        name=current+'indexer.proj.weight'
        transfer(('ranking.proj',l),(MODEL.index.heads*hidden//1024,1024),lambda:pack(dev.weight(name)))
    from .chunk_layer_four import shared_image
    out['layer.shared']=shared_image({k:out.pop(k) for k in ('layer.gate','layer.up','layer.down')})
    return out


def bootstrap(dev,link):
    return [images(dev,link,l) for l in range(MODEL.depth)]


def into_ram(dev,images):
    """The images of all layers go to the RAM that the cards read (chunk_weight_feed.py). dev.chunk_images: where they are."""
    from .chunk_weight_feed import Stages
    places=[(some,key) for some in images for key in some]
    dev.stages=Stages(dev.tt,dev.cards,[some[key][0] if key=='layer.shared' else some[key] for some,key in places])
    for (some,key),image in zip(places,dev.stages.images,strict=True):
        some[key]=(image,some[key][1]) if key=='layer.shared' else image
    dev.chunk_images=images
