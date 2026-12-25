"""Native EP return. Keep all six routed terms in FP32 until the SFPU fold."""
from ..spec import HUB, LAYOUT, LEAF, MODEL
from ..spec.kernels import choose

_WIDTH = MODEL.hidden
_PITCH = 2048
_PAGES = _WIDTH*4//_PITCH   # of one FP32 row
_SLOTS = MODEL.moe.top_k


class _Layout:
    def __init__(self, batch, owner):
        if not 1 <= batch <= 32:
            raise ValueError('invalid local return batch')
        # The first page holds the original 64-byte maps. Each subsequent
        # vector occupies ten pages, addressed by token and route slot.
        rows = batch*(_SLOTS+owner)
        self.shape = (1+rows*_PAGES, _PITCH//4)
        # One 4x16 face strip is two SFPU vectors. Never split a strip or
        # cross a socket page. Seven terms plus metadata fit in <=4 tiles.
        self.lanes = min(_PITCH//4, max(64, 32 << (batch.bit_length()-1)))
        self.work = batch*(_WIDTH//self.lanes)
        self.tiles = max(1, self.lanes//128)
        self.config = {'RAPIDTT_COMBINE_OWNER': int(owner), 'RAPIDTT_COMBINE_LANES': self.lanes,
                       'RAPIDTT_COMBINE_TILES': self.tiles}


def prepare_return(p, rowmap, shared):
    """The packet of card 1 for the hub: its maps, live expert rows and, on the layer's owner, the shared expert's.

    Down writes the rows into their final route slots while later weights are in flight."""
    packet = p.temp(('fold.return', shared is not None), *_Layout(p.batch, shared is not None).shape)
    p.ep_tx = packet, rowmap, shared


def local_return(direct, p, g):
    """Its transfer (direct_wire.py). It ends in the packet of the hub, which the sum reads."""
    if (p.card, g.card, p.rank, p.batch) != (LEAF, HUB, g.rank, g.batch):
        raise ValueError('invalid local return endpoints')
    packet, _, shared = p.ep_tx
    key = 'fold.return', shared is not None
    return direct.beside(p, g, packet, g.temp(key, *packet.shape), key)


def send_return(direct, p, transfer, kernel, down=None):
    """The program that sends it. kernel: the choice for 'experts.return'. down: (tensors, descriptor) of Down, for the one that is early."""
    from .graph import expert_mailbox
    _, rowmap, shared = p.ep_tx
    if (down is not None) != (kernel == 'early'):
        raise ValueError('only an early return shares the launch of Down')
    if kernel == 'whole':
        direct.send(p, transfer)
    else:
        direct.rows(p, transfer, shared is not None, rowmap, shared, expert_mailbox(p) if down else 0, down)


def fold(g, packet, y0, shared, reply, reply_map=None):
    """(tensors, defines, first shard) of the kernels that add up a layer's experts on the hub (here, and hyper_streams.combine_collapse):
    what they read in the places of the leaf's packet and of the other rank's reply. shared: the rows of the shared expert on an
    owner without a leaf."""
    defines, first = {}, g.rank         # the experts that this rank computes. The kernel adds their results, in the order of the IDs
    if packet is None:
        defines['EP_SOLO'], packet = 1, shared
    if reply_map is not None:
        # Either card can have any of the six terms. Use the two maps to fetch them, then the single-rank reduction order.
        if (LAYOUT.name != '2x1' or g.rank != LAYOUT.layer_rank(g.layer) or 'EP_SOLO' not in defines or shared is None or
                tuple(reply_map.shape) != (g.batch, 16) or reply_map.buffer_page_size() != 64 or
                reply is None or tuple(reply.shape) != (_SLOTS*g.batch, _WIDTH) or reply.buffer_page_size() != _WIDTH*4):
            raise ValueError('expected individual rows and map from the other hub')
        defines['EP_BOTH'] = 1
    elif LAYOUT.ranks == 1:
        defines['EP_BOTH'], first, reply = 1, LAYOUT.first_shard(g.layer), y0
    return (packet, y0, reply), defines, first


def combine_local(g, route, map0, y0, packet, dst, remote=None, *, shared=None, owner=None, reply_map=None):
    """Produce a full FP32 rank reply, or the owner sum with shared added last. Replies have the pages of the wire.
    packet: None without a leaf. owner: a rank that has all experts gets no reply."""
    from .index import program

    owner = remote is not None if owner is None else owner
    if reply_map is not None and not owner:
        raise ValueError('only the owner folds individual replies')
    layout = _Layout(g.batch, owner)
    if packet is not None and (tuple(packet.shape) != layout.shape or packet.buffer_page_size() != _PITCH):
        raise ValueError('local return does not match batch or reduction role')
    if choose('residual', rows=g.batch, target=g.target) == 'six':
        # 16 strips of 320 lanes -> 96 tasks on 110 cores (1 task/core, zero 3-task tail).
        layout.lanes = 320
        layout.work = g.batch*(_WIDTH//layout.lanes)
        layout.tiles = ((_SLOTS+1)*layout.lanes+48+1023)//1024
        layout.config['RAPIDTT_COMBINE_LANES'] = layout.lanes
        layout.config['RAPIDTT_COMBINE_TILES'] = layout.tiles
    layout.config['RAPIDTT_COMBINE_DUAL'] = 1
    layout.config['RAPIDTT_REPLY_PAGES'] = 1
    for t, wire in ((remote if reply_map is None else None, True), (dst, not owner)):
        shape = (_PAGES*g.batch, _PITCH//4) if wire else (g.batch, _WIDTH)
        if t is not None and (tuple(t.shape) != shape or t.buffer_page_size() != shape[1]*4):
            raise ValueError('native EP requires FP32 reply and result rows')
    (packet, y0, reply), defines, shard = fold(g, packet, y0, shared if owner else map0, remote, reply_map)
    args = (shard, g.batch)
    if reply_map is not None:
        defines['EP_TERMS'] = 8       # six tensors, two scalars, then the address of the map
        args += (reply_map.buffer_address(),)
    layout.config.update(defines)
    program(g, 'v41_expert_fold', [route, map0, packet, y0, *([reply] if owner else []), dst], work=layout.work,
            buffers={0: (g.tt.float32, 4096, 2*layout.tiles),
                     2: (g.tt.uint32, 256, 2),
                     16: (g.tt.float32, 4096, 2)},
            alias={0: 1},
            config=layout.config, args=args, unpack=(0,))
