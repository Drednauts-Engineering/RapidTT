"""The sum of a line over the cards, in place: the inside of Cards.sum.

Every card sends its rows of the line to all others, and the cores of the line add them up. kernels/nn_sum.hpp says how. It is one program
for all cards. What is different on each of them stands in L1, in an area that is there as long as the cards are open.
"""
from contextlib import nullcontext

import numpy as np

from .launch import Launch, together
from .rows import everywhere, line

LANES = 2                           # Ethernet channels between two cards
PIECES = 4                          # to so many cores of a card a router can write a packet
STAMP = 64                          # bytes behind a piece, by which its cores see that it is there: nn_sum.hpp
HEAD, SENDERS = 304, 88             # words of the area before the places, and where the numbers of the senders are among them: nn_sum.hpp
NOWHERE = 0xffffffff


def cut(cores, bytes, wide, packet):
    """How to cut a line of so many cores into pieces, when each core has so many bytes to send: cores of a piece, and pieces of a packet,
    of a row of cores, of a lane. A piece stays in a row of cores. The fewest packets of a lane, then the fewest pieces. packet: bytes that one can
    have."""
    best = None
    for n in range(1, wide+1):
        size = n*bytes+STAMP
        if size > packet:
            break
        across = -(-wide//n)
        pieces = cores//wide*across - (-(cores % wide)//n)
        share = -(-pieces//LANES)
        packets = -(-share//min(PIECES, packet//size))
        if best is None or (packets, pieces) < best[0]:
            best = (packets, pieces), (n, -(-share//packets), across, share)
    if best is None:
        raise ValueError(f'{bytes} bytes of a core do not fit into a packet')
    return best[1]


class Exchange:
    def __init__(self, cards):
        self.cards = cards
        tt, (down, across) = cards.tt, cards.shape
        self.links = (across > 1)+(down > 1)
        # Where a card finds the rows of the others: of the one beside it in its row of the mesh behind those of the other row
        self.places = across*(down > 1)+(across > 1)
        self.packet = tt.get_tt_fabric_max_payload_size_bytes() if self.links else 0            # bytes that a packet can have
        self.shape = dict(cards=cards.n, links=self.links, lanes=LANES, places=self.places, packet=self.packet, value=2)
        words = HEAD+2*self.places*self.packet//4
        self.area = everywhere(cards, words)
        if self.area.buffer_address() % 64:
            raise ValueError('stamps need an address that is a multiple of 64')
        tables = []
        for i in range(cards.first, cards.first+cards.per_host):
            w = np.zeros(words, '<u4')
            y, x = divmod(i, across)
            w[0] = i
            w[1:1+cards.n] = [NOWHERE if k == i else self.places-1 if k//across == y else k % across for k in range(cards.n)]
            w[5:7] = np.array([cards.mail.addresses[i-cards.first]], '<u8').view('<u4')             # nn_mail.hpp
            ways = []
            if across > 1:
                ways.append(((y, 1-x), (0, 0, 0, 0), self.places-1))
            if down > 1:                                    # to the other row, and there to the card beside it
                ways.append(((1-y, x), (x == 0, x == 1, y == 1, y == 0) if across > 1 else (0, 0, 0, 0), x))
            for k, (to, hops, place) in enumerate(ways):
                here, there = (cards.mesh.get_fabric_node_id(tt.MeshCoordinate(*c)) for c in ((y, x), to))
                channels = [tt.setup_fabric_connection(cards.mesh, here, there, lane, tt.ProgramDescriptor(), tt.CoreCoord(0, 0))[0]
                            for lane in range(LANES)]
                w[8+16*k:][:7+LANES] = there.chip_id, int(there.mesh_id), *hops, place, *channels
            tables.append(np.broadcast_to(w, (cards.grid.x*cards.grid.y, words)))
        spec = tt.TensorSpec(self.area.shape, tt.uint32, tt.ROW_MAJOR_LAYOUT)
        mine = [tt.host_tensor_from_bytes(np.ascontiguousarray(t).reshape(-1).view(np.uint8), spec) for t in tables]
        tt.copy_host_to_device_tensor(tt.from_host_shards([mine[(i-cards.first) % cards.per_host] for i in range(cards.n)],
                                                          tt.MeshShape(*cards.shape)), self.area)
        if self.links:
            self.shape['header'] = tt.get_tt_fabric_packet_header_size_bytes()
            p = Launch(cards)
            p.move('nn_sum_ways', p.all, common=[0, self.area.buffer_address()], line=1, each=1, tile=8, seats=1, steps=1, **self.shape)
            p.run(self.area, self.area)
            tt.synchronize_device(cards.mesh)               # what a card that is ahead sends must not come before this
            cards.meet()

    def fits(self, x):
        """Whether x is a line that sum() can take."""
        tt, memory = self.cards.tt, x.memory_config()
        if x.dtype not in (tt.bfloat16, tt.float32) or memory.memory_layout != tt.TensorMemoryLayout.WIDTH_SHARDED or memory.buffer_type != tt.BufferType.L1:
            return False
        tile, width = memory.shard_spec.shape
        return tile in (8, 32) and memory == line(self.cards, x.padded_shape[-1], tile) and self._value(x)*width*tile+STAMP <= self.packet

    def _value(self, x):
        return 4 if x.dtype == self.cards.tt.float32 else 2

    def bring(self, p, cores, each, kernel, common, **constants):
        """The program p brings to every card what the first `cores` of each have in the circular buffer line_in, 512 x each bytes: the way of a sum, without
        the sum. kernel: on NoC 0 of all cores, it calls move() of nn_sum.hpp, and finds what has come. common: its arguments, from number `behind` on."""
        if self.cards.n == 1:                           # it only looks at its own
            return p.move(kernel, range(cores), 0, common=common, cards=1, each=each, behind=0, **constants)
        _, together, _, share = one = cut(cores, 512*each, self.cards.grid.x, self.packet)
        head = [0, self.area.buffer_address(), 0, 0]+[sum(v << 8*i for i, v in enumerate(one))]*8
        what = dict(self.shape, line=cores, each=each, tile=8, seats=-(-share//together), steps=1)
        p.buffer(2, p.all, 'uint32', what['seats'], page=self.shape['header']+self.packet)
        p.move(kernel, p.all, 0, common=[*head, *common], behind=len(head), **what, **constants)
        p.move('nn_sum_send', p.all, 1, common=head, **what)
        p.compute('nn_sum_count', p.all, common=head, **what)

    def inside(self, p, y, rows=None, beside=None):
        """The program p begins with the sum of y, a line in BF16, in place. Its kernels do what nn_sum_line, nn_sum_send and nn_sum_compute do, and all cores
        count it (nn_sum.hpp). Returns their first common arguments, and constants. The sum has the buffers 0 to 3. Its senders are all in the first row
        of the grid (nn_sum_ways.cpp). beside: moe.Parts behind the line. All cards have all of them then."""
        return self._layout(p, y, y, rows, alone=False, beside=beside)

    def _layout(self, p, x, y, rows, alone, beside=None):
        shard, value = x.memory_config().shard_spec, self._value(x)
        cores, tile, each, more = shard.grid.num_cores(), shard.shape[0], shard.shape[1]//32, {}
        if beside:
            if (beside.first, beside.each, beside.tile, value) != (cores, each, tile, 2):
                raise ValueError(f'{beside} does not go beside a line of {cores} cores with {each} tiles of {tile} rows each')
            more, cores = dict(added=cores), cores+beside.own//each
        cuts = [cut(cores, 32*value*each*n, self.cards.grid.x, self.packet) for n in (range(1, 9) if tile == 8 else (16, 32))]
        seats = max(-(-share//together) for _, together, _, share in cuts)
        where = p.all if alone else range(cores)
        p.buffer(0, where, 'bf16' if value == 2 else 'fp32', 1, tile=(8, 16) if tile == 8 else (32, 32))
        p.buffer(1, where, 'bf16', 1, tile=(16, 16) if tile == 8 else (32, 32))
        p.buffer(2, where, 'uint32', seats, page=self.shape['header']+self.packet)
        common = [x.buffer_address(), self.area.buffer_address(), rows.table.buffer_address() if rows else 0, y.buffer_address(),
                  *(sum(v << 8*i for i, v in enumerate(c)) for c in cuts)]
        if beside:
            more['beside'] = len(common)
            common.append(beside.memory.buffer_address())
        return common, dict(self.shape, line=cores, each=each, tile=tile, value=value, seats=seats, steps=1, **more)

    def sum(self, x, rows=None, expect=None):
        """x becomes the sum. If it has FP32, the sum in BF16 is another line. expect: ask for weights on NoC 0 of the last core if it is outside the line."""
        tt, cards, tile, value = self.cards.tt, self.cards, x.memory_config().shard_spec.shape[0], self._value(x)
        y = x if value == 2 else tt.allocate_tensor_on_device(tt.TensorSpec(x.shape, tt.bfloat16, tt.TILE_LAYOUT, x.memory_config(), tt.Tile((tile, 32))), cards.mesh)
        p = Launch(cards)
        common, what = self._layout(p, x, y, rows, alone=True)
        if what['line'] == len(p.all):
            expect = None
        p.move('nn_sum_line', p.all[:-1] if expect else p.all, 0, common=common, **what)
        p.move('nn_sum_send', p.all, 1, common=common, **what)
        if expect:
            what['letter'] = p.all[-1]
        p.compute('nn_sum_compute', p.all, common=common, full=tile == 8 and cards.n == 4, exact=(0,) if value == 4 else (), **what)
        with together(cards) if expect else nullcontext():
            p.run(x, self.area, *([rows.table] if rows else ()), y)
            if expect:
                expect()
        return y
