"""The best keys, and at the nominating layers the best blocks, of the whole key plane for 64 queries: 131,072 keys at a time."""
from ..spec import MODEL
from .chunk_matrix import mailbox
from .index import program


def reduce(g, spec, scores, summary, maxima, part):
    blocks = int(maxima is not None)
    u = g.tt.uint32
    buffers = {0:(u,4096,4), 9:(u,64,4), 10:(u,4096,2), 16:(u,4096,2+4*blocks)}
    tensors = [g.ctrl,scores,summary]+([maxima] if blocks else [])
    program(g,'v41_chunk_index_best',tensors,work=110,buffers=buffers,args=(part,),unpack=(0,),
            config=dict(spec.config, RAPIDTT_TREE_LEAF=1, INDEX_BLOCKS=blocks, INDEX_WIDE=1))


def tree(g, spec, src, out, groups, part, kind):
    """Kinds 0, 1, 2 select group IDs, final keys and L20 block IDs."""
    u = g.tt.uint32
    buffers = {0:(u,4096,1), 8:(u,64,16), 9:(u,64,16), 10:(u,4096,1),
               16:(u,4096,8), 17:(u,4096,4), 20:(u,8192,11), 21:(u,8192,44)}
    tensors = [g.ctrl, src, out, mailbox(g)]+([groups] if kind==1 else [])
    if kind:
        tensors.append(g.temp('best.running.'+str(kind),64,MODEL.candidates.blocks if kind==2 else MODEL.index.keep))
    config = dict(spec.config, RAPIDTT_TREE_SHORT_L1=1, RAPIDTT_TREE_GX=11,
                  RAPIDTT_TREE_LEAVES=8, RAPIDTT_TREE_MAX_LEAVES=5,
                  RAPIDTT_TREE_MAX_OWNED=1, RAPIDTT_TREE_LEAF=1, RAPIDTT_TREE_ROOT=0,
                  RAPIDTT_TREE_KEYS=0, RAPIDTT_TREE_GROUP=64, RAPIDTT_TREE_SUMMARY=0,
                  RAPIDTT_TREE_MAP=0, RAPIDTT_TREE_RETIRED=0, INDEX_KIND=kind, INDEX_WIDE=1)
    program(g,'v41_chunk_index_top',tensors,work=(110,1088,576)[kind],buffers=buffers,args=(part,),unpack=(0,),config=config)


def windows(g, spec, query, gates, packed, out, candidates):
    """64 queries per scan, 64 score pages per query. Retain only the
    winning scores in scratch. Output tensors double as the running IDs."""
    from . import chunk_index_score
    nominates=spec.layer in MODEL.nominators
    assert g.batch==64 and (candidates is not None)==nominates
    scores=g.temp('attn.scores',4096,2048)
    summary=g.temp('dsa.tree.maxima',64,2048)
    groups=g.temp('dsa.tree.groups',64,MODEL.index.keep)
    maxima=g.temp('dsa.blocks.maxima',512,2048) if nominates else None
    for part in range(spec.capacity//131072):
        chunk_index_score.paged(g,query,gates,packed,scores,spec,part=part)
        reduce(g,spec,scores,summary,maxima,part)
        tree(g,spec,summary,groups,None,part,0)
        tree(g,spec,scores,out,groups,part,1)
        if maxima is not None: tree(g,spec,maxima,candidates,None,part,2)
