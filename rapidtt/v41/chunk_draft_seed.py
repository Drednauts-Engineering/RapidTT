"""The new rows of the draft model's windows from the rows of a chunk, with the matrices that the steps have on the cards."""
from . import draft_features, draft_attention, chunk_matrix_shapes, parallel
from ..spec import MODEL
from .attention_inputs import prepare
from .draft_formats import FORMATS


def project(groups,layer):
    g=groups[0].g
    fs=[a.features for a in groups]
    means=[f.locals[draft_features.mean_key(layer)] for f in fs]
    parts=[f.temp(f'draft.features.part.{layer}',32,MODEL.hidden) for f in fs]
    inputs=chunk_matrix_shapes.tiled(g,means,'seed',MODEL.hidden)
    chunk_matrix_shapes.dense(g,draft_features.TAP,inputs,parts,fs[0].dev.ptr(f'main.{layer}'),
                   bits=FORMATS['main'])


def finish(groups):
    g=groups[0].g
    fs=[a.features for a in groups]
    inputs=chunk_matrix_shapes.tiled(g,[draft_features.finish(f) for f in fs],'seed',MODEL.hidden)
    kv3=[f.temp('draft.attn.seed.kv3',32,draft_attention.SEED[0]) for f in fs]
    chunk_matrix_shapes.dense(g,draft_attention.SEED,inputs,kv3,fs[0].dev.ptr('seed'),
                   bits=FORMATS['seed'])
    width=MODEL.draft.layers[0].mixer.kv_dim
    # Commit chronologically: the 256 rows of a block wrap this ring.
    for f,t in zip(fs,kv3,strict=True):
        if getattr(f,'dspark_seeded',False): raise ValueError('duplicate prefill seed')
        for layer in range(len(MODEL.draft.layers)):
            kv=f.temp('draft.attn.seed.kv',32,width)
            parallel.copy(f,t,kv,src_rows=layer*width*4,dst_rows=0,width=width*4)
            cfg={'RAPIDTT_ATTN_PREFIX':'0','RAPIDTT_ATTN_CONTEXT':str(f.context)}
            prepare(f,kv,None,None,draft_attention.window(f,layer),cfg,kv_norm=f'mtp.{layer}.attn.kv_norm.weight',seed=True)
        f.dspark_seeded=True
