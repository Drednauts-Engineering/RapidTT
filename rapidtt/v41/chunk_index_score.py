"""Score a window of the key plane, or the blocks that an earlier lookup nominated, for the queries of a panel pair.

Multiply (group = 4) with a compact pack of one tile (COMPACT_OUT), the packed queries of CB 1 and the fused SFPLOADMACRO
reduction: kernels/index_score_*.cpp and v41_chunk_index_score_fused.hpp.
"""
from ..spec import MODEL
from .index import program


def _sync(g):
    from .chunk_matrix import mailbox
    return mailbox(g)


def paged(g, query, weights, packed_keys, scores, spec, *, part=0, blocks=None):
    """64 queries over a window of 131,072 keys, or 32 over the blocks of `blocks`. The full score slab stays at 32 MiB.

    A panel's controls select its stride on replay. Passes above the live
    extent send only empty compute headers. No prefix bucket in the plan key.
    """
    from .kv_plan import page_table
    tt = g.tt
    look = MODEL.layers[spec.layer].mixer.lookup
    subset = blocks is not None
    rows, pages = (32, 8) if subset else (64, 64)
    if (g.batch != rows or 'RAPIDTT_PAGED_KV' not in spec.config or
            tuple(packed_keys.shape) != spec.tiles_shape or
            tuple(query.shape) != (rows*look.heads, look.dim) or tuple(weights.shape) != (rows, look.heads) or
            tuple(scores.shape) != (rows*pages, 2048) or
            subset != bool(look.candidates) or (subset and tuple(blocks.shape) != (32,look.candidates.blocks)) or
            not 0 <= part < (1 if subset else spec.capacity//131072)):
        raise ValueError('invalid native NEP panel')
    cfg = dict(spec.config, RAPIDTT_SCORE_PACKED=1, RAPIDTT_SCORE_FP32=0, RAPIDTT_SCORE_ROWS=8, RAPIDTT_SCORE_PANELS=1, RAPIDTT_EXACT_Q=1,
               ROWS_SCORE_GROUP=4, ROWS_SCORE_BATCH=rows, ROWS_SCORE_QUERIES=3 if subset else 6, ROWS_SCORE_KSLOTS=11,
               INDEX_WIDE=int(not subset), INDEX_SUBSET=int(subset), INDEX_DENSE_PAGES=120)
    u, f = tt.uint32, tt.float32
    # A window: two K stripes per CB, and CB0 and CB2 hold three queries per side.
    buffers = {
        0:(f,4096,8 if subset else 12), 2:(f,4096,4 if subset else 12), 1:(f,4096,1), 9:(u,64,4),
        10:(u,2048 if subset else 4096,2), 11:(u,576,3), 12:(u,1024,2),
        24:(tt.bfloat16,2048,12 if subset else 24), 25:(tt.bfloat8_b,1088,16*22),
        26:(tt.bfloat8_b,1088,16*22), 16:(f,4096,12),
    }
    pt=g.record_pages if hasattr(g,'record_pages') else page_table(g)
    tensors=[g.ctrl,query,weights,packed_keys,scores,_sync(g),pt]
    if subset:
        tensors.append(blocks)
        buffers.update({13:(u,8192,4),14:(u,4096,2)})
    assert sum(b*n for _,b,n in buffers.values()) <= 1_015_808
    program(g,'v41_chunk_index_score',tensors,work=320 if subset else 110, buffers=buffers,
            config=cfg,args=(part,),unpack=(1,))
