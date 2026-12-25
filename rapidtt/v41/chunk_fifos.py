"""Private receive FIFOs on a single explicitly owned, last-allocated L1 shard.

MeshSocket keeps the endpoint/routing/counter ABI. It owns no large payload
area: one 128-byte stub per direction is enough. No decoder socket metadata is
changed. Reserve the common payload only after all potential L1 pins. Each RX
core is unique across both local and remote senders, hence one shard suffices.

The payload stays from the start of the prefill to its end, also while steps of
the decoder run: a card that is ahead may already send into it. The circular
buffers of all programs end below it, of the decoder's too (1,013,568 B at most).
TT-Metal checks that when it compiles a program.
"""
import struct
from .chunk_send import WIDE, LOCAL
from ..spec import LAYOUT

SIZE = 131072   # no program of the prefill may take more than 1,015,808 B of circular buffers next to it (chunk_matrix.cb_limit)
STUB = 128
KEY = 'links.rx'


def l1(e):
    tt = e.device.tt
    return [int(tt.get_memory_view(c, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank)
            for c in e.device.cards]


def addresses(link, local):
    if LAYOUT.ranks == 1:
        return tuple(local)
    form = f'<{LAYOUT.cards}I'
    wire = struct.pack(form, *local)
    link.dest.write(wire); link.dest.flush()
    buf = b''
    while len(buf) < len(wire):
        more = link.source.read(len(wire) - len(buf))
        if not more: raise EOFError('FIFO geometry')
        buf += more
    remote = struct.unpack(form, buf)
    pair = (remote, local) if link.rank else (local, remote)
    result = tuple(v for p in pair for v in p)
    if any(not v or v % 64 for v in result): raise ValueError('unaligned FIFO')
    return result


def open_sockets(e):
    """The links between the hosts: {(card, sending rank): socket}."""
    tt = e.device.tt
    out = {}
    for c in range(LAYOUT.cards):
        for sender in range(LAYOUT.ranks) if LAYOUT.ranks > 1 else ():
            links = []
            for x, y in WIDE[sender]:
                pos = tt.MeshCoreCoord(tt.MeshCoordinate(0, 0), tt.CoreCoord(x, y))
                links.append(tt.SocketConnection(pos, pos))
            cfg = tt.SocketConfig(links, tt.SocketMemoryConfig(tt.BufferType.L1, STUB),
                                  sender_rank=sender, receiver_rank=1-sender)
            out[c, sender] = tt.MeshSocket(e.device.cards[c], cfg)
    return out


def _open_duplex_sockets(e):
    """Open reverse duplex 128-B socket stubs on WIDE[0] (r1->r0) and LOCAL[1] (c0->c1) once per session."""
    tt = e.device.tt
    if LAYOUT.ranks == 1:
        e.chunk_duplex = {}
    elif not getattr(e, 'chunk_duplex', None):
        links = []
        for x, y in WIDE[0]:
            pos = tt.MeshCoreCoord(tt.MeshCoordinate(0, 0), tt.CoreCoord(x, y))
            links.append(tt.SocketConnection(pos, pos))
        cfg = tt.SocketConfig(links, tt.SocketMemoryConfig(tt.BufferType.L1, STUB),
                              sender_rank=1, receiver_rank=0)
        e.chunk_duplex = {c: tt.MeshSocket(e.device.cards[c], cfg) for c in range(LAYOUT.cards)}
    if LAYOUT.cards == 1:
        e.chunk_duplex_local = None
    elif not getattr(e, 'chunk_duplex_local', None):
        links = []
        for x, y in LOCAL[1]:
            pos = tt.MeshCoreCoord(tt.MeshCoordinate(0, 0), tt.CoreCoord(x, y))
            links.append(tt.SocketConnection(pos, pos))
        cfg = tt.SocketConfig(links, tt.SocketMemoryConfig(tt.BufferType.L1, STUB))
        e.chunk_duplex_local = tt.create_socket_pair(e.device.cards[0], e.device.cards[1], cfg)


def reserve(e):
    """The payload, for as long as the prefill is there, and where all cards have theirs: weights['u2b.rx']. Returns the
    buffers, which nothing else keeps, and how much L1 was free before. Dropped, they are freed; the sockets need no more.
    Whether what is left is enough, Prefill.prime asks (chunk_run.cb_guard)."""
    for local in LOCAL:
        for wide in WIDE:
            if not set(wide).isdisjoint(local): raise ValueError('RX core conflict')
    before = l1(e)
    if LAYOUT.shards == 1:              # nobody sends anything
        e.storage.fixed[0][KEY] = ()
        return [], before
    _open_duplex_sockets(e)
    from .weight_stream import host_u32
    import numpy as np
    tt = e.device.tt; shape = (110 * (SIZE // 4096), 1024)
    config = tt.create_sharded_memory_config(shape, tt.CoreGrid(y=10, x=11), tt.ShardStrategy.HEIGHT,
                                             orientation=tt.ShardOrientation.ROW_MAJOR)
    host = host_u32(tt, np.zeros(shape, np.uint32))
    buffers = [host.to(c, config) for c in e.device.cards]
    for c in e.device.cards: tt.synchronize_device(c)
    pointers = addresses(e.link, [b.buffer_address() for b in buffers])
    for pool in e.storage.fixed:
        if KEY in pool: raise ValueError('nested FIFO scope')
        pool[KEY] = pointers
    return buffers, before
