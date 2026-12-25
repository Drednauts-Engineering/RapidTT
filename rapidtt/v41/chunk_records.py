"""KV records of a block on every card. Only logical IDs cross the wire: each card resolves them with its own page table."""
from .index import program
from .kv_plan import page_table
from . import chunk_heads_slab, chunk_heads_pool
from ..spec import MODEL


def prepare(g,spec,ctrl,selected,records,slab,meta,inverse,block,lookup):
    if lookup:
        maps=g.temp('records.maps',1024,1024)
        merged=g.temp('records.rank',32,2064)
        for stage in range(3):
            g.op('v41_chunk_records_compact',[ctrl,selected,maps,merged,meta,inverse],
                 (MODEL.layers[spec.layer].mixer.lookup.ratio,),work=32,scratch=305152,defines={'RECORDS_PASS':stage})
    t=g.tt
    program(g,'v41_chunk_records_expand',[records,slab,meta,inverse,page_table(g)],work=4096,
            config=spec.config,args=(block,),unpack=(0,),buffers={
        0:(t.uint32,4096,2),1:(t.bfloat16,2048,2),9:(t.uint32,64,2),
        10:(t.uint32,256,1),11:(t.uint32,1024,1),16:(t.bfloat16,2048,4)})


def ways(ctrl,ratio):
    """Which programs of a block's attention have something to do in each block of a chunk: ((the first one of attend(), its others, those of
    chunk_heads_pool.direct()), ...). ctrl: the controls of its rows. The last ones are for blocks whose queries see 512 records at most. Between the
    others v41_chunk_records_compact.cpp decides like this. Behind 65,536 records that depends on how many of them the queries select together, and only the
    card knows it: so both have to be there."""
    out=[]
    for k in range(0,len(ctrl),512):
        (start,slot),last=map(int,ctrl[k,:2]),ctrl[k+511,:2].tolist()
        full=slot<8 and start+512<=1<<20 and last==[start+511,slot]
        slab,direct=full and start>=512*ratio,slot<8 and (start+512)//ratio<=512
        out.append((slab,not direct and (not slab or (start+512)//ratio>65536),direct))
    return tuple(out)


def attend(parts,slab,meta,turned):
    """parts: the terms of chunk_heads_slab.append(), with the queries of Q_b. The compact slab holds the records that the 512 queries selected together, if
    they fit. Otherwise meta says so, and the card skips the first program and runs the others, which read the page pool. These want the queries of
    v41_chunk_rope_32: turned(part) appends that and says where they are, for each panel."""
    chunk_heads_slab.append(parts,slab,meta)
    for part,terms in enumerate(parts):
        terms=[(c,q,*rest) for (c,_,*rest),q in zip(terms,turned(part),strict=True)]
        for j in range(0,len(terms),2):
            chunk_heads_pool.append(terms[j:j+2],meta)


def pick(g,selection,meta,inverse,row,dst):
    """The records that a row of the chunk has selected, by their numbers in the KV plane, to the only row of dst. In `selection` the rows
    of a block may have places in the slab instead (v41_chunk_records_compact.cpp). selection, meta, inverse: those of all blocks."""
    if tuple(dst.shape)!=(1,selection.shape[1]):raise ValueError(f'no row of {tuple(selection.shape)} for {tuple(dst.shape)}')
    g.op('v41_chunk_records_pick',[selection,meta,inverse,dst],[row],work=1,scratch=2048+64+4096)
