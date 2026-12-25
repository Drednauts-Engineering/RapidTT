"""Chunks from card to card: tiles of GDDR, over the L1 of the others into their GDDR (kernels/nn_wire.hpp).

Several cards compute a chunk of n R rows together: card i of n the i-th R of them, with whole matrices. That is a fraction of the work, and nothing has
to be added up. Only what belongs to some of the columns in all rows, as the attention of a head does, is on one card, and there the rows
come together. And where the matrices are divided, every card has a part of a sum. Tensors are [1, 1, rows, columns] in tiles in GDDR, in any
format, and what comes back is in the same one.

    y = wire.share(p)                   # every card has a part of a sum, all rows of it: now each has its rows of the sum
    z = wire.gather(y)                  # every card has its rows: now all have all of them
    x = wire.columns(y, ranges, width)  # every card has its rows: now each has all rows of its columns
    y = wire.rows(x)                    # and back

They are cards.share(p), cards.gather(y, 2), cards.columns(...) and cards.rows(x).
"""
import secrets

import numpy as np

from .cards import FORMATS, BANKS
from .exchange import LANES, SENDERS, STAMP
from .launch import Launch
from .rows import everywhere

COLUMNS, ROWS, EVERYWHERE, PARTS = range(4)                 # kernels/nn_wire.hpp
WORDS, WAYS = 240, 16                                       # of the area there
FRONT, AHEAD = 128, 112 << 10                               # bytes of L1 for the header before a packet, and for the packets of a lane that wait
OWN = 8                                                     # packets that a core has room for of what stays on its card
WINDOWS = 8                                                 # flags for what a lane passes on


class Wire:
    def __init__(self, cards, high=0):
        """high: it takes the cores in so many rows of the grid, 0: all. At the same time something else can have the others (launch.together). They
        count its transfers: so a Wire has the same cores in all of them."""
        self.cards, self.cores = cards, range(cards.grid.x*(high or cards.grid.y))
        tt, (down, across), tables = cards.tt, cards.shape, []
        self.links = (across > 1)+(down > 1)
        self.area = everywhere(cards, WORDS)
        for i in range(cards.first, cards.first+cards.per_host):
            w, (y, x) = np.zeros(WORDS, '<u4'), divmod(i, across)
            w[:2] = i, secrets.randbits(32) | 1             # 0: a card that has not said its number yet
            # Over a link go the packets for the card at its other end, and over that to the other row of cards also those for the one beside it
            ways = [[(y, 1-x)]]*(across > 1)+[[(1-y, k) for k in dict.fromkeys((x, 1-x)) if k < across]]*(down > 1)
            for k, to in enumerate(ways):
                here, *there = (cards.mesh.get_fabric_node_id(tt.MeshCoordinate(*c)) for c in ((y, x), *to))
                way = w[WAYS+16*k:]
                way[0] = len(to)
                way[1:1+LANES] = [tt.setup_fabric_connection(cards.mesh, here, there[0], lane, tt.ProgramDescriptor(), tt.CoreCoord(0, 0))[0]
                                  for lane in range(LANES)]
                for j, (c, node) in enumerate(zip(to, there)):
                    way[4+4*j:][:3] = c[0]*across+c[1], node.chip_id, int(node.mesh_id)
            tables.append(np.broadcast_to(w, (cards.grid.x*cards.grid.y, WORDS)))
        cards.fill(self.area, *tables)
        if self.links:
            tt.synchronize_device(cards.mesh)               # a card that is ahead must not say that it is ready before this
            cards.meet()

    def columns(self, x, ranges, width):
        """ranges: up to four times (the first tile column of x, columns that a card gets, parts, their first column in the result): card i of n gets
        part i*parts//n. width: tile columns of the result."""
        n, rows = self.cards.n, x.shape[2]//32
        return self._send(COLUMNS, x, self._room(x, n*rows, width), rows, ranges)

    def rows(self, x):
        n, rows, columns = self.cards.n, x.shape[2]//32//self.cards.n, x.shape[3]//32
        return self._send(ROWS, x, self._room(x, rows, n*columns), rows, [(0, columns, 1, 0)])

    def gather(self, x):
        rows, columns = x.shape[2]//32, x.shape[3]//32
        return self._send(EVERYWHERE, x, self._room(x, self.cards.n*rows, columns), rows)

    def share(self, x):
        """The parts are added in FP32."""
        rows, columns = x.shape[2]//32//self.cards.n, x.shape[3]//32
        return self._send(PARTS, x, self._room(x, rows, columns), rows)

    def fits(self, x):
        """Whether the cores have room for all that comes from the other cards in gather(x), so that it is one program."""
        n, bytes, pages = self.cards.n, x.buffer_page_size(), x.shape[2]*x.shape[3]//1024
        tiles = (self.cards.exchange.packet-STAMP)//bytes
        packets = pages//(BANKS*tiles)*BANKS+-(-(pages % (BANKS*tiles))//tiles)
        return -(-packets//(len(self.cores)-self.cards.grid.x))*(n-1)*(tiles*bytes+STAMP) <= self.free()

    def free(self):
        """Bytes of L1 on every core for what comes, beside what stays there and the smaller buffers of the programs."""
        tt = self.cards.tt
        return tt.get_memory_view(self.cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank-2*OWN*self.cards.exchange.packet

    def _room(self, x, rows, columns):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, 32*rows, 32*columns)), x.dtype, tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG),
                                            self.cards.mesh)

    def _send(self, kind, x, y, rows, ranges=()):
        """In one program, or in several, each with as many packets as the L1 of the cores that get them has room for."""
        bytes, whole = x.buffer_page_size(), not ranges
        wide = [t.shape[3]//32 for t in (x, y)]
        if whole:                                           # whole rows on both sides: all of them are one
            rows, wide = 1, [rows*w for w in wide]
            ranges = [(0, wide[0], 1, 0)]
        tiles = (self.cards.exchange.packet-STAMP)//bytes
        packet, cores = tiles*bytes+STAMP, len(self.cores)-self.cards.grid.x
        left = [w % (BANKS*tiles) for _, w, _, _ in ranges]
        of_row = (sum(w for _, w, _, _ in ranges)-sum(left))//tiles - (-sum(left)//tiles)
        most = self.free()//((self.cards.n-1)*packet)*cores         # packets from each card
        if most < (BANKS if whole else of_row):
            raise ValueError(f'{self.free()} bytes of L1 are not enough for {of_row} packets from each card')
        step = most*tiles//(BANKS*tiles)*BANKS*tiles if whole else most//of_row
        for start in range(0, wide[0] if whole else rows, step):
            some = min(step, (wide[0] if whole else rows)-start)
            if whole:
                self._program(kind, x, y, wide, 1, 0, 1, [(start, some, 1, start)])
            else:
                self._program(kind, x, y, wide, rows, start, some, ranges)
        return y

    def _program(self, kind, x, y, wide, of_card, start, rows, ranges):
        """kernels/nn_wire.hpp says what these are."""
        p, bytes, n = Launch(self.cards), x.buffer_page_size(), self.cards.n
        tiles, first, rest = (self.cards.exchange.packet-STAMP)//bytes, self.cores[:p.wide], self.cores[p.wide:]
        packet, left = tiles*bytes+STAMP, sum(w % (BANKS*tiles) for _, w, _, _ in ranges)
        seats = min(28, 2*-(-AHEAD//(2*packet)))            # of a sender: two have a transaction id, of which there are 15
        packets = rows*((sum(w for _, w, _, _ in ranges)-left)//tiles - (-left//tiles))
        turns = -(-packets//len(rest))                      # packets that a core gets from each card
        shape = dict(kind=kind, cards=n, links=self.links, lanes=LANES, packet=self.cards.exchange.packet, bytes=bytes, seats=seats, windows=WINDOWS,
                     all=len(self.cores), header=self.cards.exchange.shape['header'], of_card=of_card, start=start, rows=rows, wide_from=wide[0],
                     wide_to=wide[1])
        for i, some in enumerate([*ranges, *[(0, 0, 1, 0)]*(4-len(ranges))]):
            shape.update({f'{name}{i}': v for name, v in zip(('from', 'width', 'parts', 'to'), some)})
        common = [*(t.buffer_address() for t in (x, y, self.area)), self.cards.exchange.area.buffer_address()+4*SENDERS]
        format, = (name for name, theirs in FORMATS.items() if theirs == x.dtype.name.lower())
        p.buffer(0, self.cores, format, -(-max(FRONT+seats*(FRONT+packet), turns*(n-1)*packet)//bytes), page=bytes)
        for _ in range(2+WINDOWS*(kind == EVERYWHERE and self.links == 2)):
            p.semaphore(cores=self.cores)
        p.move('nn_wire_read', first, 0, common=common, **shape)
        p.move('nn_wire_send', first, 1, common=common, **shape)
        p.move('nn_wire_land', rest, 0, common=common, **shape)
        p.move('nn_wire_own', rest, 1, common=common, **shape)
        if kind == PARTS:
            p.buffer(1, rest, format, OWN*tiles, page=bytes)
            p.buffer(2, rest, 'uint32', turns, page=16)
            p.buffer(16, rest, format, 2*tiles, page=bytes)
            p.compute('nn_wire_add', rest, common=common[2:3], full=True, exact=(0, 1) if format == 'fp32' else (), cards=n, bytes=bytes,
                      all=len(self.cores), together=tiles, tiles=ranges[0][1])
        else:
            p.buffer(1, rest, 'uint32', OWN, page=packet)
        p.run(x, self.area, y)
