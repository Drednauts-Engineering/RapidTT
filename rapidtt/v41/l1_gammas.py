"""The scales of the norms (gammas) stay in the L1 of the cores of card 0. They are small, and every step reads all of them.

  * 1,280 B pitch: those of the norms before the attention and the experts of the 20 layers of a rank, and on rank 1 that of
    the last norm: 640 / 656 pages = 6 rows = 7,680 B for a core (`v41_hyper_streams_io.cpp` Normalize, HOT_GAMMA). A single rank has
    40 layers: 12 rows = 15,360 B;
  * 5,120 B pitch: one row for the short ones: of the keys and values, of the queries of the lookup layers, of the
    compressor and of the keys of the index (`v41_attention_inputs_io.cpp`, `v41_compressor_io.cpp`, HOT_GAMMA) = 5,120 B for a core.

Together 12,800 B of data for a core, in 16,384 B (one height-sharded 4 KiB-aligned shard on the 11 x 10 grid).
Card 1 has no such bank: a gamma there, and one of a layer that card 0 does not own, comes from GDDR (`g.input`).

Codes identify (first worker, common byte offset); the reader evaluates worker=(first+page)%110 and
offset+=pitch*((first+page)//110). The bank is immutable after install (before any eager program or capture).
"""
import sys
from dataclasses import dataclass
import numpy as np

from ..spec import HUB, LAYOUT, LEAF, MODEL
from .parallel import SLAB_PAGES
from .weight_stream import host_u32

CORES = 110
SHIFT = 21
# The shard is a whole number of these. The chunked prefill needs the padding at the end for kernel
# configurations. The byte offsets and reader codes are identical.
UNIT, HEADS_UNIT = 4096, 256
# How far the circular buffers of a program may reach on card 0, and 4 KiB between them and the lowest buffer that stays.
CB_CAP = 1133248
GUARD = 4096
HV_BYTES = {UNIT: 16384, HEADS_UNIT: 12800} if LAYOUT.ranks > 1 else {UNIT: 20480, HEADS_UNIT: 20480}
SHORT = MODEL.attention.q_rank*4    # slot of a short vector: one FP32 value per output of Q_a


@dataclass(frozen=True)
class Slot:
    offset: int
    first: int
    pages: int
    pitch: int

    def code(self, base):
        if base & 63 or self.offset+base >= 1 << SHIFT:
            raise ValueError('bad worker L1 address')
        return (self.first << SHIFT) | (base+self.offset)


def layout(rank, card, unit=UNIT):
    if rank not in range(LAYOUT.ranks) or card not in (HUB, LEAF):
        raise ValueError('unknown target')
    layers = LAYOUT.layers(rank)
    slots = {}
    offset = 0

    def section(pitch, specs):
        nonlocal offset
        pos = 0
        for name, pages in specs:
            if name in slots or pages < 1 or pitch%64:
                raise ValueError(name)
            slots[name] = Slot(offset+pos//CORES*pitch, pos%CORES, pages, pitch)
            pos += pages
        offset += (pos+CORES-1)//CORES*pitch

    if card != HUB:
        return slots, 0
    pages = MODEL.hidden*4//1280
    norms = [(f'blk.{l}.{s}_norm.weight',pages) for l in layers for s in ('attn','ffn')]
    section(1280,norms+([('output_norm.weight',pages)] if rank == LAYOUT.head_rank else []))
    # One short gamma per worker; no request crosses its slot.
    short = [(f'blk.{l}.attn_kv_a_norm.weight',1) for l in layers]
    for l in MODEL.selectors:
        if l not in layers: continue
        short.append((f'blk.{l}.attn_q_a_norm.weight',1))
        if l in MODEL.sources:
            short.extend([(f'blk.{l}.attn_compressor_norm.weight',1),(f'blk.{l}.indexer.k_norm.weight',1)])
    section(SHORT,short)
    size = (offset+unit-1)//unit*unit
    if size != HV_BYTES[unit]:
        raise ValueError(f'hv.l1 layout is {size} B/core, not {HV_BYTES[unit]}')
    return slots, size


def _weight(dev,rank,card,name):
    if not name.endswith('norm.weight'):
        raise ValueError(f'not a hot vector: {name}')
    a = dev.weight(name)
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    return np.ascontiguousarray(a).view('I')


def image(dev,rank,card,unit=UNIT):
    slots,size = layout(rank,card,unit)
    data = np.zeros((CORES,size),np.uint8)
    for name,slot in slots.items():
        words = np.ascontiguousarray(_weight(dev,rank,card,name)).view('B').reshape(slot.pages,-1)
        width = words.shape[1]
        if width!=slot.pitch and (slot.pitch!=SHORT or width not in (MODEL.attention.kv_dim*4,MODEL.index.dim*4)):
            raise ValueError(f'bad L1 image: {name}: {width} vs {slot.pitch}')
        # At most two partial worker rows per object.
        p = 0
        while p < slot.pages:
            row,col = divmod(slot.first+p,CORES)
            n = min(CORES-col,slot.pages-p)
            start = slot.offset+row*slot.pitch
            data[col:col+n,start:start+width] = words[p:p+n]
            p += n
    return data.view('I').reshape(-1, unit//4)


def upload(g, data):
    tt = g.tt
    conf = tt.create_sharded_memory_config(data.shape,tt.CoreGrid(y=10,x=11),tt.ShardStrategy.HEIGHT,
                                          orientation=tt.ShardOrientation.ROW_MAJOR)
    return host_u32(tt,data).to(g.device,conf)


def install(storage):
    """After sockets + EP middle, before any eager target program or capture. Card 0 only."""
    from .graph import Graph, expert_mailbox
    from .fpu_products import _scratch
    from .sfpu_products import _mailbox
    from .parallel import _slab
    from .expert_products import MID_SHARD
    card = HUB
    g = Graph(storage,card,1,[])
    grid = g.device.compute_with_storage_grid_size()
    tt,rank = g.tt,g.rank
    if (grid.x,grid.y)!=(11,10) or not expert_mailbox(g) or 'gammas.bank' in g.weights:
        raise ValueError('expected fresh official TP4 target')
    _slab(g); _mailbox(g,grid)
    g.dev.scratch = _scratch(g)
    unit = HEADS_UNIT if storage.dev.chunked else UNIT
    slots,size = layout(rank,card,unit)
    cap = CB_CAP
    free = lambda: tt.get_memory_view(g.device,tt.BufferType.L1).largest_contiguous_bytes_free_per_bank
    before = free()
    if before < cap+size+GUARD:
        raise MemoryError(f'r{rank}c{card} hv.l1: {before} free, need {cap+size+GUARD}')
    data = image(g.dev,rank,card,unit)
    bank = g.weights['gammas.bank'] = upload(g,data)
    tt.synchronize_device(g.device)
    after = free()
    if after < cap+GUARD:
        raise MemoryError(f'unsafe worker CB margin: {after}')
    g.weights['gammas.codes'] = {k:s.code(bank.buffer_address()) for k,s in slots.items()}
    addrs = {k:g.weights[k].buffer_address() for k in ('tp4.l1','fpu.scratch','vector.mailbox','gammas.bank')}
    addrs['ep.box'] = expert_mailbox(g)
    addrs['ep.mid'] = g.dev.expert_set.mid[card]
    view = tt.get_memory_view(g.device,tt.BufferType.L1)
    floor = min(a for a in addrs.values() if a)-after
    spans = address_map(addrs,size,floor,cap,MID_SHARD)
    print(f'l1_gammas r{rank}c{card} hv.l1 bytes/core={size} before={before} after={after} '
          f'CB_max={cap} margin={after-cap} total={view.total_bytes_per_bank} '
          f'used={view.total_bytes_allocated_per_bank} spans={spans}', file=sys.stderr,flush=True)


def address_map(addrs,size,floor,cap,mid=16384):
    lengths = {'ep.box':512,'ep.mid':mid,'fpu.scratch':8384,'vector.mailbox':64,
               'tp4.l1':SLAB_PAGES*4096,'gammas.bank':size}
    if set(addrs)!=lengths.keys() or floor<0:
        raise ValueError('unmapped worker region')
    spans = [(a,a+lengths[k],k) for k,a in addrs.items() if a]
    spans.extend([(0,floor,'system'),(floor,floor+cap,'CB')])
    spans.sort()
    for prev,cur in zip(spans,spans[1:]):
        if cur[0]%16 or prev[1]>cur[0] or cur[1]>1536*1024:
            raise MemoryError(f'worker map overlap or overflow: {prev}, {cur}')
    return spans


def code(g,name):
    return getattr(g,'weights',{}).get('gammas.codes',{}).get(name,0)


@dataclass(frozen=True)
class Gamma:
    code: int


def gamma(g,name):
    word = code(g,name)
    return Gamma(word) if word else g.input(name)
