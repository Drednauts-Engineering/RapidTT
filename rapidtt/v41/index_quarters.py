"""The learned index on several cards: its queries, and for large prefixes four independent exact scans.

The stage owner is chronological quarter 0, its leaf 1, other hub/leaf 2/3:
quarters count from the owner, not by LAYOUT.shard as the columns of Q do.
A global top-512 winner must be in its quarter's stable top 512. Those lists
are ordered by ID, so the ordinary stable tree over the compact concatenation
has exactly the same ties. L20 sends every 8-key maximum for global block
nomination, not just maxima of blocks that supplied a token winner.
"""
import numpy as np

from ..spec import HUB, LAYOUT, MODEL
from .direct_wire import Place
from .index import program
from .index_blocks import candidates
from .index_score import score
from .index_top import top512
from .parallel import _fan, _merge, cards


def query_split(owner):
    """Outputs of the projection that gives the queries of the index, for every card (LAYOUT.shard). The hub of the owner has other work meanwhile. 1,280 of them are three
    strips of sfpu_products.py for a core, and they lie in whole KiB."""
    part = {2: 2560, 4: 1280}[LAYOUT.shards]
    split = [part]*LAYOUT.shards
    split[LAYOUT.shard(owner, HUB)] = MODEL.index.heads*MODEL.index.dim-part*(LAYOUT.shards-1)
    return split


def query_start(group, spec, qr, meanwhile):
    """The queries of the index on all cards: exact FP32 SFPU strips of sfpu_products.py, no split K and no sum over the cards. The owner sends the normalized Q_a (qr), and the others
    write their outputs straight into its rows. meanwhile(c): what card c does as soon as it has done its part, the projection Q_b.

    Returns on the owner's hub what stands in the place of the projection there: finish(dst, gates) computes the hub's own part and the weights of the heads (gates),
    and waits for the others."""
    from .sfpu_products import vector
    own, direct, g = cards(group), group.edges.direct, group.g
    owner, b, k = (LAYOUT.layer_rank(spec.layer),HUB), spec.batch, MODEL.attention.q_rank
    if (owner[0]==g.rank)!=(qr is not None):
        raise ValueError('only the owner has the Q_a of the index')
    name = f'blk.{spec.layer}.indexer.attn_q_b.weight'
    split = query_split(owner[0])
    first = np.cumsum((0,*split)).tolist()
    x = [c.temp('attn.qr',b,k) for c in own]
    group.edges.move(own,direct.fan(own,owner,qr,x,'tp.index.qr'))
    w, before = (g.dev.weight(name),0) if g.rank == owner[0] else (g.dev.tp_index[name],first[LAYOUT.shard(g.rank,HUB)])

    def part(c, dst, at=0):
        shard = LAYOUT.shard(c.rank,c.card)
        vector(c,x[c.card],name,dst,split[shard],k,index_start=MODEL.layers[spec.layer].mixer.lookup.ranked_from,
               index_shard=w[first[shard]-before:first[shard+1]-before],at=at)
    rows = g.temp('attn.query',b,first[-1]) if g.rank == owner[0] else None
    others = {(c.rank,c.card): (c,c.temp('tp.index.y',b,split[LAYOUT.shard(c.rank,c.card)])) for c in own if (c.rank,c.card) != owner}
    coming = []
    for shard in range(LAYOUT.shards):
        if (card := divmod(shard,LAYOUT.cards)) != owner:
            place = Place.of(rows,4*first[shard],4*split[shard]) if rows is not None else Place.there(b,4*first[-1],4*first[shard],4*split[shard])
            coming.append(direct.one(own,card,owner,others[card][1] if card in others else None,place,'tp.index.y'))
    coming = [t for t in coming if t]               # None: between two cards of the other host
    for card, (c,y) in others.items():
        part(c,y)
        direct.send(c,*(t for t in coming if t.way.sender == card))
        meanwhile(c)
    if rows is None:
        return None

    def finish(dst, gates):
        if dst is not rows:
            raise ValueError('the queries of the index come to another place')
        part(g,rows,first[LAYOUT.shard(*owner)])
        gates()
        meanwhile(g)
        direct.wait(g,*coming)
    return finish


def full(group, spec, packed):
    g,p = group.g,group.peer
    b,owner,width = g.batch,LAYOUT.layer_rank(spec.layer),spec.capacity//LAYOUT.shards
    if not spec.packed_keys or (packed is not None) != (owner==g.rank):
        raise ValueError('invalid distributed index owner')
    packet = [c.temp('scan.delta',8*b+(b+15)//16+8,512) for c in (g,p)]
    sources = []
    if g.rank != owner:
        _fan(group,owner,packet,'scan.delta')
    for i,c in enumerate((g,p)):
        quarter = LAYOUT.cards*(c.rank!=owner)+i  # from the owner, unlike LAYOUT.shard
        config = {**spec.config, 'RAPIDTT_QUARTER': quarter}
        tiles = packed if not quarter else c.cache(f'scan.tiles.{spec.layer}',width//8,272)
        query = c.temp('dsa.rotated',b*MODEL.index.heads,MODEL.index.dim)
        weights = c.temp('attn.weights',b,MODEL.index.heads)
        c.op('v41_index_quarters_inputs',[c.ctrl,query,weights,tiles,packet[i]],
             work=33*b+8,scratch=1088,defines=config)
        if not quarter:
            _fan(group,owner,packet,'scan.delta')
        sources.append((c,config,tiles,query,weights))
    pages = 2 if spec.paired else 66  # scores and IDs + 32K L20 block maxima
    out = []
    for c,config,tiles,query,weights in sources:
        scores = c.temp(('scan.scores',width),b*width//2048,2048)
        score(c,query,weights,tiles,scores,config,'full')
        ids = c.temp('scan.local',b,MODEL.index.keep)
        top512(c,scores,ids,config,'full')
        ts = [c.ctrl,scores,ids]
        if not spec.paired:
            maxima = c.temp('scan.blocks',b*16,2048)
            u32 = c.tt.uint32
            program(c,'v41_index_blocks',[c.ctrl,scores,maxima],work=b*128,unpack=(0,),
                    buffers={0:(u32,4096,2),8:(u32,64,1),9:(u32,64,1),16:(u32,4096,2)},
                    config={**config,'RAPIDTT_BLOCK_SORT':0})
            ts.append(maxima)
        out.append(c.temp(('scan.top',pages),b*pages,512))
        c.op('v41_index_quarters_pack',ts+[out[-1]],work=b*(32+pages-2),scratch=2048,defines=config)
    leaf = g.temp(('scan.leaf',pages),b*pages,512)
    group.edges.between(p,g,out[1],leaf,'scan.leaf')
    remote = g.temp(('scan.remote',pages),b*2*pages,512)
    if owner != g.rank:
        _merge(g,out[0],leaf,remote)
    group.edges.across(g,1-owner,remote,'scan.remote')
    if owner != g.rank:
        return
    scores,table = (g.temp(name,b,2048) for name in ('scan.list','scan.ids'))
    ts = [out[0],leaf,remote,scores,table]
    if not spec.paired:
        maxima = g.temp('dsa.blocks.maxima',b*64,2048)
        ts.append(maxima)
    g.op('v41_index_quarters_join',ts,work=4*b*pages,scratch=2048,defines=spec.config)
    top512(g,scores,g.locals['attn.selected'],spec.config,'merge',remap=table)
    if not spec.paired:
        g.locals['attn.blocks'] = candidates(g,None,spec.config,maxima=maxima)
