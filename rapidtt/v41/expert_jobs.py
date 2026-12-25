"""Build reusable, card-local expert queues from the live top-six routes."""
import numpy as np

from . import expert_packets
from ..spec import HUB, LAYOUT, LEAF, MODEL, PRECISION
from .direct_wire import DEFINES
from .expert_products import BATCHES, MAX_BATCH
from .weight_stream import WORDS, tile_m


_EXPERTS = MODEL.moe.experts
_PANEL_WORDS, _GUESS_WORDS = 16 + 64*4 + _EXPERTS + 16, 64*2      # PanelCache in v41_expert_replacement.hpp
_QUEUE = 3*64*16 + 128                      # bytes of Queue there, ...
_BRING = _QUEUE + 64*4 + 64                 # ... and of Bring in v41_expert_jobs.cpp
GUESSING = (LAYOUT.shards == 1 or (LAYOUT.shards == 2 and PRECISION.name == 'standard') or
            (LAYOUT.name == '1x2' and PRECISION.name == 'compact'))  # see expert_guess.py
BROUGHT = 4                                 # in a table: the packets of host RAM are in homes on this card. Others: see _table()


def guessing(layer):
    """Every step shares this layer's homes. Only index searches repay the router and the extra transfer between hosts."""
    if not GUESSING or LAYOUT.name != '2x1':
        return GUESSING
    lookup = MODEL.layers[layer].mixer.lookup
    return lookup is not None and lookup.selector == layer


def _panel_cache(g, slots):
    layer = g.layer
    key, failure = ('panel.cache', layer), ('panel.failed', layer)
    seeds = np.asarray(slots)
    if (len(slots) > 64 or seeds.shape != (len(slots), 4) or
            not np.issubdtype(seeds.dtype, np.integer)):
        raise ValueError('expected up to 64 panel cache seeds')
    ids, addresses = seeds[:, 0], seeds[:, 1:]
    # _table has validated each nonempty local row against its preload.
    bank = g.dev.plan.bank[layer]
    if (len(np.unique(ids)) != len(ids) or
            any(not 0 <= eid < _EXPERTS or LAYOUT.expert_rank(eid) != g.rank or (layer, eid) not in g.dev.ram or
                not bank[eid, 0] for eid in map(int, ids))):
        raise ValueError('panel cache seeds must be distinct local RAM experts')
    local = bank[LAYOUT.experts(g.rank)]
    # Card-0 GDDR homes: lane 1 without a RAM segment (the format is in bits 4..7 of the mode).
    homes = (local[:, 0] < 256) & ((local[:, 0] & 0x0f) == 1)
    if (np.any(addresses <= 0) or np.any(addresses > 0xffffffff) or np.any(addresses % 64) or
            np.unique(addresses).size != addresses.size or
            np.isin(addresses, local[homes, 1:]).any()):
        raise ValueError('invalid panel cache destinations')
    if key not in g.weights:
        state = np.zeros((1, _PANEL_WORDS+_GUESS_WORDS*(guessing(layer) and expert_packets.aside(g.dev, HUB, layer) is not None)), np.uint32)
        state[0, 5] = len(slots)
        table = state[0, 16:272].reshape(64, 4)
        table[:, 3] = _EXPERTS
        table[:len(slots), :3] = addresses
        table[:len(slots), 3] = ids
        # Low seven bits of each timestamp are a one-based reverse index.
        state[0, 272+ids.astype(np.intp)] = np.arange(1, len(slots)+1)
        # Slot capacities (v41_expert_jobs.cpp PanelCache::fits): from the seed's own matrix sizes, bit 0 = BFP4 Gate/Up
        # pages, bit 1 = BFP4 Down pages; two bits per slot in the words after the timestamps.
        for i, eid in enumerate(map(int, ids)):
            gate, _, down = g.dev.expert_set.parts(layer, eid)
            cap = int(gate >= expert_packets.matrix_bytes(4)) | (int(down >= expert_packets.matrix_bytes(4)) << 1)
            state[0, 272+_EXPERTS + i//16] |= cap << (2*(i % 16))
        g.weights[key], g.weights[failure] = g.const(state), g.const(np.zeros((1, 16), np.uint32))
    # Authorize writes against immutable capture arguments, not mutable owners.
    # Blaze caches one runtime-argument count per dispatch variant. The
    # number of homes varies by layer, even in the same recorded step.
    bounds = [len(slots), *addresses.ravel().tolist()] + [0] * (3*(64-len(slots)))
    return (g.weights[key], g.weights[failure]), bounds


def _table(g, locations, shard=None, brought=None, sharing=False):
    """Where this card finds each expert, as v41_expert_jobs.cpp reads it. Every address is checked: a kernel would follow it.
    shard: only the experts of this one, as if the others belonged to another rank. brought: {expert: addresses}, the homes to which some of
    host RAM come before this table is used (chunk_expert_fetch.py)."""
    if locations.shape != (_EXPERTS, 4) or not np.issubdtype(locations.dtype, np.integer):
        raise ValueError('invalid supply index')
    ram, expert_set = g.dev.ram, g.dev.expert_set
    owners = getattr(g.dev, 'on_card', None)
    pointers = getattr(g.dev, 'bank', None)
    bank = np.zeros((_EXPERTS, 4), np.uint32)
    for eid in range(_EXPERTS) if sharing else LAYOUT.experts(g.rank):
        lane, gate, up, down = map(int, locations[eid])
        if not (lane or gate or up or down) or shard not in (None, eid % LAYOUT.expert_shards):
            continue
        # The resident lane carries a one-based segment. Move it to Gate so
        # the high bits of the mode remain free for the L1 deduplication index.
        segment, lane = divmod(lane, 256)
        # The formats of Gate/Up and Down (bits 4..7) are copied to the bank mode.
        fmt, lane = lane & 0xf0, lane & 0x0f
        fn = expert_set.wire_bits if (g.layer,eid) in ram else expert_set.bits
        if fmt != fn(g.layer,eid) or not (fmt & 0x30 and fmt & 0xc0):
            raise ValueError(f'wrong transport for expert {eid}')
        # Use the immutable home, not the segment bits: if those are lost,
        # nonzero RAM offsets can look like aligned GDDR addresses.
        key = g.layer, eid
        if key in ram:
            a, b, c = expert_set.wire_parts(*key)
            if (lane-1 != HUB or not 1 <= segment <= 128 or
                    ram[key] != (segment-1, gate) or
                    (owners is not None and key in owners) or
                    (pointers is not None and key in pointers) or
                    up != gate+a or down != up+b or down+c > 1 << 30 or
                    any(x < 0 or x % 64 for x in (gate, up, down))):
                raise ValueError(f'invalid RAM supply entry for expert {eid}')
            if brought and eid in brought:
                bank[eid] = fmt | BROUGHT, *_homes(brought[eid])
                continue
            gate = (segment << 24) | (gate >> 6)
        elif (segment or lane not in (1, 2) or
              (owners is not None and owners.get(key) != lane-1) or
              (pointers is not None and pointers.get(key) != (gate, up, down)) or
              any(x <= 0 or x > 0xffffffff or x % 64 for x in (gate, up, down))):
            raise ValueError(f'invalid GDDR supply entry for expert {eid}')
        if key in getattr(g.dev,'mirror_bank',{}):
            if key in ram or segment:
                raise ValueError('a mirror must be an immutable native resident')
            ptr = (gate,up,down) if lane==g.card+1 else g.dev.mirror_bank[key]
            if any(not 0 < p <= 0xffffffff or p%64 for p in ptr):
                raise ValueError('invalid mirror destination')
            # 8/9 = mirrored home 0/1 (private addresses on this card).
            bank[eid] = (fmt | (7+lane),*ptr)
        elif g.card==HUB and lane-1==LEAF and g.layer in getattr(g.dev,'mirror_layers',()):
            # Cost-only entry on the wide leader. No peer pointers copied.
            bank[eid,0] = fmt | 3
        elif lane == g.card+1:
            extra = sharing and key in g.dev.offered
            if extra and not segment:
                raise ValueError('only packets in RAM can be shared across ranks')
            bank[eid] = ((5 if segment else 2) | fmt | (8 if extra else 0), gate, up, down)
    return bank


def _homes(addresses):
    if len(addresses) != 3 or any(not 0 < a <= 0xffffffff or a % 64 for a in addresses):
        raise ValueError('invalid homes')
    return addresses


def _bank(g, shard=None, lots=None, *, sharing=False):
    """The table of a layer on the card: one for all plans, since the homes of the experts outlive captures. lots: a chunk_expert_fetch.Lots, if the
    experts of host RAM come to homes ahead of the programs."""
    key = 'dispatch.bank', g.layer, *([] if shard is None else [shard]), *([] if lots is None else ['brought', lots.enough])
    if sharing:
        key += ('sharing',)
    if key not in g.weights:
        brought = None if lots is None else lots.homes(g.layer, shard)
        g.weights[key] = g.const(_table(g, g.dev.plan.bank[g.layer], shard, brought, sharing).reshape(1, -1))
    return g.weights[key]


def gaps(g, dst):
    """A bit for every expert still to ask for. A guess already has a home, even while its matrices are on their way."""
    cache, _ = _panel_cache(g, g.dev.panel_slots[g.layer])
    key = 'dispatch.ram', g.layer
    if key not in g.weights:
        present = np.array([(g.layer, e) in g.dev.ram for e in range(_EXPERTS)])
        line = np.zeros((1, 16), 'I')
        line[0, :_EXPERTS//32] = np.packbits(present, bitorder='little').view('<u4')
        g.weights[key] = g.const(line)
    defines = {'RAPIDTT_PANEL_CACHE': '1', 'EP_GAPS': '1'}
    words = _PANEL_WORDS
    if guessing(g.layer):
        defines['RAPIDTT_FORESEE'] = '1'
        words += _GUESS_WORDS
    g.op('v41_expert_jobs', [*cache, g.weights[key], dst], work=1, scratch=4*words+3*64, defines=defines)


def dispatch(g, route, x, mid, y, rowmap, picks=None, *, keep=None, waits=(), tells=(), wire=None, corner=False, misses=None):
    """Append the program that turns routes into jobs, one for each local expert. Returns the table of jobs.
    picks: in a layer with mirrors, the line that says which of them the leaf computes: the hub writes it. keep: a copy of the routes. waits: Direct.waits(),
    if the routes come from another card, or on the leaf the picks. tells: Direct.maker() of the transfer that takes the picks away. wire: see Graph.op().
    corner: returns the table and the program, which is not appended, but goes along with one that leaves it a core (Graph.op)."""
    batch, layer = g.batch, g.layer
    if g.card not in range(LAYOUT.cards) or g.rank not in range(LAYOUT.ranks):
        raise ValueError('invalid expert placement')
    if batch not in BATCHES:
        raise ValueError(f'the routed experts take 1 to {MAX_BATCH} rows, not {batch}')
    pairs = MODEL.moe.top_k*batch   # (row, expert)
    if (tuple(route.shape) != (batch, 32) or tuple(rowmap.shape) != (batch, 16) or
            tuple(x.shape) != (batch, MODEL.hidden) or tuple(mid.shape) != (pairs, MODEL.moe.inner) or
            tuple(y.shape) != (pairs, MODEL.hidden)):
        raise ValueError('invalid dispatch tensor shape')
    # One tile row holds all sources of a job. One job per local expert: its variable-length
    # (coefficient,slot) list occupies the suffix, not a fixed array of 32 token indices.
    height = 8 if batch > 8 else tile_m(batch)
    weights = _bank(g, sharing=misses is not None)
    jobs = g.temp(f'dispatch.jobs.{height}', pairs, WORDS)
    # The L1 bank doubles as the index. Jobs still include one empty header.
    scratch = 4*(_EXPERTS*4 + batch*(32+16) + (1+pairs)*WORDS)
    defines = {}
    if g.dev.expert_set.warm_packet == 1920:
        defines['EXPERT_WARM_TB'] = '1'
    gate, _, down = g.dev.kinds[layer]      # of the GGUF file. The kernel reads neither.
    args = [batch, gate, down]
    if layer in getattr(g.dev, 'mirror_layers', ()):
        # Experts with a home on both cards go where there is less to do. The leaf starts with this much, on the same
        # scale as the cost of a job: it also runs the shared expert.
        defines['EP_MIRROR_CARD'] = str(g.card)
        scratch += 64 + 64      # the picks, and the alignment that route_buf() needs
        args[1] = 20 if LAYOUT.layer_rank(layer) == g.rank else 10
        if tuple(picks.shape) != (1, 16) or bool(tells) != (g.card == HUB):
            raise ValueError('the hub picks a card for the mirrors, and tells the leaf')
    defines['RAPIDTT_EP_TILE'] = str(height)
    key = 'supply.stats', layer
    if key not in g.weights:
        g.weights[key] = g.const(np.zeros((1, 16), np.uint32))
    tensors = [route, weights, x, mid, y, rowmap, jobs, g.weights[key]]
    scratch += 64
    if g.card == HUB and g.dev.panel_cache:
        slots = g.dev.panel_slots.get(layer, ())
        if len(slots):
            cache, bounds = _panel_cache(g, slots)
            fetch = expert_packets.aside(g.dev, g.card, layer)
            # The unused arguments behind this layer's homes can name up to 64-len(slots) temporary ones. A wide batch splits jobs;
            # with six rows or fewer there is usually enough room in the layer itself.
            transient = getattr(g.dev, 'transient', ())
            if transient and fetch is not None and 7 <= batch <= 8:
                defines['RAPIDTT_TRANSIENT'] = str(len(transient))
                for i, home in enumerate(transient[:64-len(slots)], len(slots)):
                    bounds[1+3*i:4+3*i] = home
            tensors.extend(cache)
            args.extend(bounds)
            defines['RAPIDTT_PANEL_CACHE'] = '1'
            scratch += 4*_PANEL_WORDS + 64 + 64  # Flag and CB alignment.
            if fetch is not None:           # the borrowed cores bring the experts that get a home (kernels/v41_expert_fetch.hpp)
                args.extend([fetch.queue, *(x | y << 16 for x, y in fetch.places)])
                defines['RAPIDTT_ASIDE'] = str(len(fetch.places))
                scratch += _BRING
                if guessing(layer):
                    defines['RAPIDTT_FORESEE'] = '1'
                    scratch += 4*_GUESS_WORDS
    if misses is not None:
        if ('RAPIDTT_ASIDE' not in defines or LAYOUT.name != '2x1' or g.dev.helper not in (0, 1) or
                batch > 8 or len(misses) != 2 or any(tuple(t.shape) != (1, 16) for t in misses)):
            raise ValueError('sharing needs the miss lists of both hubs and their compact homes')
        defines.update(EP_MISSES=str(len(tensors)+len(args)), EP_HELPER=str(g.dev.helper), EP_RANK=str(g.rank))
        args.extend(t.buffer_address() for t in misses)
        scratch += 2*64
    if 'EP_MIRROR_CARD' in defines:
        defines['DISPATCH_PICKS'] = str(len(tensors)+len(args))
        args += [picks.buffer_address(), *tells]
    if keep is not None:
        defines['DISPATCH_KEEP'] = str(len(tensors)+len(args))
        args.append(keep.buffer_address())
    if waits:
        defines |= {**DEFINES, 'DISPATCH_WAITS': str(len(tensors)+len(args)), 'WAIT_MANY': str(len(waits)-3)}
        args += waits
    program = g.op('v41_expert_jobs', tensors, args=args, work=1, scratch=scratch, defines=defines, also=[t for t in (picks, keep, *(misses or ())) if t is not None],
                   wire=wire, corner=corner)
    return (jobs, program) if corner else jobs
