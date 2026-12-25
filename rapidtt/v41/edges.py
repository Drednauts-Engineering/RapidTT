"""The edges between the cards of a step, and of the draft model.

Nearly all goes straight into the memory of the other card (direct_wire.py): only the sender has a program with work, the receiver one that waits. What
still has a receiver goes through sockets: the logits, the experts of a leaf (early.py), the draft for one sequence (draft_wire.py, draft_head.py). A
socket has a connection for each link of the edge, two on every P150A, but one for tables (128 bytes a page).

The two hosts name their transfers in the same order, and a receiver never waits for something that is sent only when it goes on.
"""
from functools import cached_property

from ..spec import HUB, LAYOUT, LEAF
from .direct_wire import Direct

# Second payload core per (edge scope, sender). TT-NN allows at most one
# connection per available fabric link between the two devices (2 here).
PAYLOAD_LINKS = 2
_SECOND = {('host', 0): 10, ('host', 1): 11, ('local', 0): 12, ('local', 1): 13}


class Edges:
    def __init__(self, dev, rank):
        self.tt, self.rank = tt, rank = dev.tt, rank
        self.host, self.local = {}, {}
        if LAYOUT.ranks > 1:
            sender = 1-LAYOUT.head_rank                             # of the logits
            cfg = tt.SocketConfig(*self.config(3+2*sender, 2048, ('host', sender)), sender_rank=sender, receiver_rank=1-sender)
            self.host[sender,2048] = tt.MeshSocket(dev.cards[HUB],cfg)
        for sender in (HUB, LEAF)[:0 if LAYOUT.cards == 1 else 2]:
            # Keep the EP return on core 8. Core 9 returns HC rows directly.
            for i, pitch in enumerate((2048, 128) if sender else (128, 2048)):
                cfg = tt.SocketConfig(*self.config(6+2*sender+i, pitch, ('local', sender)))
                self.local[sender,pitch] = tt.create_socket_pair(dev.cards[sender],dev.cards[1-sender],cfg)
        self.direct = Direct(dev, rank, lambda place: self.nodes[place]) if LAYOUT.shards > 1 else None

    def config(self, core, pitch, scope):
        tt = self.tt
        cores = (core,) if pitch == 128 else (core, _SECOND[scope])[:PAYLOAD_LINKS]
        conns = []
        for c in cores:
            pos = tt.MeshCoreCoord(tt.MeshCoordinate(0,0), tt.CoreCoord(c%8,c//8))
            conns.append(tt.SocketConnection(pos,pos))
        # Eight pages, so that payloads keep streaming on each connection. The logits do with four: L1 is
        # short on the hub that gets them, and every page has its own notice anyway.
        return conns, tt.SocketMemoryConfig(tt.BufferType.L1, (4 if scope[0] == 'host' and pitch == 2048 else 8)*pitch)

    @cached_property
    def nodes(self):
        """(rank, card) -> its fabric node. Each host asks the sockets that it has. The leaves have the same way from their hubs."""
        tt, found = self.tt, {}

        def ends(socket, sender, receiver):
            at = socket.get_active_cores()[0].device_coord
            for place, end in (sender, tt.SocketEndpoint.SENDER), (receiver, tt.SocketEndpoint.RECEIVER):
                found[place] = socket.get_fabric_node_id(end, at)
        for (sender, _), socket in self.host.items():
            ends(socket, (sender,HUB), (1-sender,HUB))
        if LAYOUT.cards > 1:
            ends(self.local[HUB,128][0], (self.rank,HUB), (self.rank,LEAF))
        if LAYOUT.shards == 4:
            hub, leaf, other = (found[place] for place in ((self.rank,HUB), (self.rank,LEAF), (1-self.rank,HUB)))
            found[1-self.rank,LEAF] = tt.FabricNodeId(other.mesh_id, other.chip_id+leaf.chip_id-hub.chip_id)
        return found

    # ---- a step: the programs between these two calls have the transfers of one plan
    def begin(self, *graphs):
        """graphs: one of each card, for the transfers between the hosts."""
        return self.direct and self.direct.begin(*graphs)

    def finish(self):
        if self.direct:
            self.direct.finish()

    # ---- transfers
    def across(self, g, sender, data, key):
        """Between the hubs of the two hosts."""
        (self.direct.send if sender == self.rank else self.direct.wait)(g, self.direct.across(g, sender, data, key))

    def between(self, a, b, x, y, key):
        """From a card to the other one of the same host."""
        transfer = self.direct.beside(a, b, x, y, key)
        self.direct.send(a, transfer)
        self.direct.wait(b, transfer)

    def table(self, a, b, x, y):
        """The same for rows of 128 bytes and programs that belong to no step, those of the draft for one sequence: through a socket."""
        tx, rx = self.local[a.card,128]
        a.append(self.tt.experimental.send_async, x, tx)
        b.append(self.tt.experimental.recv_async, y, rx)

    def move(self, graphs, transfers, send=True, beside=None, along=None, later=()):
        """Programs that send these transfers of direct_wire.py, if somebody else does not, and then those that wait for them. beside: gives what a card
        does while it waits (weight_prefetch.py), or None. It gets the cores that send in this launch. along: gives what the sender computes meanwhile. later: transfers
        that leave in the same launch behind these, and for which nobody waits yet."""
        for g in graphs if send else ():
            if some := [t for t in (*transfers, *later) if t.way.sender == (self.rank, g.card)]:
                self.direct.send(g, *some, op=along and along())
        for g in graphs:
            if some := [t for t in transfers if t.way.receiver == (self.rank, g.card)]:
                op = beside and beside(g, ())
                self.direct.wait(g, *some, op=op, tells=bool(op))

    def gather(self, graphs, places, key, beside=None):
        """Every card sends its part to all others and gets theirs, in one launch: they come at the same time. places: for each card of this host where it has the part of every
        shard, or wants it. beside: see move()."""
        every = [t for shard in range(LAYOUT.shards)
                 for t in self.direct.fan(graphs, divmod(shard, LAYOUT.cards), places[shard % LAYOUT.cards][shard], [p[shard] for p in places], (key, shard))]
        for g in graphs:
            out, coming = ([t for t in every if end(t.way) == (self.rank, g.card)] for end in (lambda way: way.sender, lambda way: way.receiver))
            op = beside and beside(g, {core for t in out for core in t.way.lanes})
            self.direct.send(g, *out, op=op, coming=coming, tells=bool(op))

    def swap(self, a, b, key, out, back):
        """Between the two cards of a host, both ways at once. out: the buffers on a and on b of what a sends. back: the same of what b sends."""
        there = self.direct.beside(a, b, *out, key)
        here = self.direct.beside(b, a, *reversed(back), key)
        self.direct.send(a, there)
        self.direct.send(b, here)
        self.direct.wait(a, here)
        self.direct.wait(b, there)

    def logits(self, g, sender, data):
        """The part of the logits that the host of the head reads right from where it comes in (vocab_head.py). It may still be reading the last
        one when the next one is sent. So the receiver has a program, which runs behind this read."""
        ops = self.tt.experimental
        g.append(ops.send_async if sender == self.rank else ops.recv_async, data, self.host[sender,2048])

    def close(self):
        self.local.clear()
        self.host.clear()
        self.direct = None
