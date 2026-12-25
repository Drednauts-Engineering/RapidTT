"""Four residual streams that gates mix.

    x = mean over s of sigmoid(silu(n down) up)[s] norm[s] n[s]     what a part reads. n: all streams, each through an RMS norm
    h[s] <- h[s] + 2 sigmoid(n inject)[s] y                         what a part gives, y, goes to every stream by its own gate

The gates for y are computed when the input of the part is read. In a step the streams are in the L1 of the cores of a line (rows.py), in
FP32, and one program writes y and reads the input of the next part. kernels/nn_gated.hpp says how. The streams are the same on all
cards: y is the sum over the cards, or reduce=True adds it up in this program (when the parts fit).

    net = GatedStreams(cards, hidden, rank)
    reads = [net.read(weights, name) for name in ...]
    s, x = net.begin(embeddings, reads[0])
    x = net.pass_on(s, y, reads[1])

The matrices of a read, [inputs, outputs], the streams one behind the other:
    norm                [1, 4 x hidden]: the scales of the norms
    down, inject        4 x hidden to rank, and to the 4 streams. With the scale of the norm and 1/4 in them
    up                  rank to 4 x hidden
The last read of a model has no inject. Behind it 1/rms of the streams stands in the place of the gates for y (entry.py).
"""
import secrets

import numpy as np

from .dense import Run
from .launch import Launch
from .rows import everywhere, line
from .weights import TILE_BYTES, pack

STREAMS = 4
PAGE = 8                            # tiles
STAMP = 64                          # bytes behind a tile that goes to another core
RATE, AHEAD = 360, 900              # bytes that the memory sends in a clock, and clocks before its time when a page is asked for


class Read:
    """The weights of one read on the cards. To an Ahead (ahead.py) it is a matrix like others, whose blocks are the pages of a line core."""
    ring, deep = None, True

    def __init__(self, small, weights, format, parts, pages, injects):
        """small: a page for every line core: the scales of the norms, and inject. weights: its pages of down, and then of up."""
        self.small, self.weights, self.format, self.injects = small, weights, format, injects
        self.runs = [Run(0, parts, (format,), [pages], [weights], (1, PAGE), 0)]


class GatedStreams:
    def __init__(self, cards, hidden, rank, eps=1e-6):
        self.cards, self.hidden, self.parts, self.rank, self.eps = cards, hidden, hidden//32, rank//32, eps
        self.cores = self.parts+1+(1+STREAMS)*self.rank
        if self.cores > cards.grid.x*cards.grid.y or self.parts % (2*self.rank) or self.parts % 16 or self.rank not in (2, 4, PAGE):
            raise ValueError(f'{hidden} columns and a rank of {rank} do not divide over the cores')
        self.pages = STREAMS*self.rank//PAGE                # of down or up on a line core
        self.place, ways = self.plan()
        # The table of kernels/nn_gated.hpp. The reads are counted from a random number on: what is left in L1 of other nets is no stamp.
        table = np.zeros((cards.grid.x*cards.grid.y, 32), '<u4')
        table[:, :4] = secrets.randbits(32)
        table[:self.parts, 4:4+2*self.pages] = self.place | ways << 28
        self.table = everywhere(cards, table.shape[1])
        cards.fill(self.table, table)

    def plan(self):
        """Where the pages of down and then up of every line core are in the memory, and how they come: the virtual channel of the request, and 8
        if it is on NoC 1. [line cores, pages of both]

        A core has all of its pages behind each other in one bank, so that the memory can bring them (ahead.py). On NoC 0 what the memory sends goes to
        the columns of the cores and then down. On NoC 1 it goes up in one of the two columns of the memory first, and there is not room for much. So it
        comes that way for a quarter of the cores, in each row those for whose bank that is best. Then no link needs more than 6.5 us for the weights of
        Qwen4 in BFP8, whichever columns a card lacks (computed: 10 us with every other core), and the memory itself 9."""
        c, p = np.arange(self.parts, dtype='<u4')[:, None], np.arange(2*self.pages, dtype='<u4')
        bank, row = c % 8, c//self.cards.grid.x
        way = 8*(bank % 4 == np.where(row < 3, row+1, 0)).astype('<u4') | np.array([0, 2, 3], '<u4')[c % 3]
        return bank+8*(2*self.pages*(c//8)+p), np.repeat(way, 2*self.pages, 1)

    def times(self, read):
        """When the line cores ask for their pages, in clocks from the start: when the memory has sent the ones before them to all cores."""
        before = np.arange(2*self.pages)*PAGE*TILE_BYTES[read.format]*self.parts
        return np.maximum(before//RATE-AHEAD, 0)

    def read(self, weights, name):
        """Load the matrices of a read."""
        cards, parts, rank, format = self.cards, self.parts, self.rank, weights.format(name+'.down')
        if weights.format(name+'.up') != format:
            raise ValueError(f'{name}: down and up have to be in the same format')
        # Each of four neighbours does down for one stream of all four. Up stays on the core of the columns it gives.
        down = weights.tiles(name+'.down').reshape(STREAMS, parts//STREAMS, STREAMS, rank, -1).swapaxes(0, 1)
        up = weights.tiles(name+'.up').reshape(rank, STREAMS, parts, -1).transpose(2, 0, 1, 3)
        # Each page is a row of the tiles of its core, the cores beside each other
        both = np.concatenate([a.reshape(parts, self.pages, PAGE, -1) for a in (down, up)], 1).swapaxes(0, 1)
        shape, piece = (32*2*self.pages, 32*PAGE*parts), (2*self.pages, PAGE)
        # What counts of two tiles: four rows with the scales of the streams, with 1/4 for the mean and 1/2 because the gates come as twice a sigmoid, and
        # the left half of one with inject of stream s in the columns 4s..4s+3.
        scale = np.asarray(weights.values(name+'.norm'), '<f4').reshape(STREAMS, parts, 2, 16).transpose(1, 2, 0, 3)/(2*STREAMS)
        inject, injects = np.zeros((parts, 32, 32), 'f'), name+'.inject' in weights.tensors
        if injects:
            every = weights.values(name+'.inject').reshape(STREAMS, parts, 32, STREAMS)
            inject[:, :, :STREAMS*STREAMS] = every.transpose(1, 2, 0, 3).reshape(parts, 32, -1)
        faces = pack(inject.reshape(-1, 32), 'bf16').reshape(parts, 4, -1)
        small = np.concatenate([np.ascontiguousarray(a).reshape(parts, -1).view('<u4') for a in (scale, faces[:, ::2])], 1)
        return Read(cards.put(small, cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT), cards.tiles([both]*cards.per_host, shape, format, piece), format,
                    parts, 2*self.pages, injects)

    def begin(self, y, read, rows=None):
        """All streams are y, a line. Returns the streams, and the input of the first part, a line."""
        tt, cards, height = self.cards.tt, self.cards, y.shape[-2]
        flat = line(cards, self.hidden, height)
        tall = tt.ShardSpec(flat.shard_spec.grid, ((STREAMS+1)*height, 32), tt.ShardOrientation.ROW_MAJOR)
        memory = tt.MemoryConfig(flat.memory_layout, tt.BufferType.L1, tall)
        s = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, (STREAMS+1)*height, self.hidden)), tt.float32, tt.TILE_LAYOUT, memory,
                                                       tt.Tile((height, 32))), cards.mesh)
        return s, self._run(s, y, read, 'set', rows)

    def pass_on(self, s, y, read, rows=None, reduce=False):
        """The streams take y, a line, in place. Returns the input of the next part, a line. y None: they only are read, read None: only
        written."""
        if reduce and y is not None and self.cards.n > 1:
            if read and y.dtype == self.cards.tt.bfloat16 and self.cards.exchange.fits(y):
                return self._run(s, y, read, 'add', rows, self.cards.exchange)
            y = self.cards.sum(y, rows)
        return self._run(s, y, read, 'add' if y is not None else 'keep', rows)

    def _run(self, s, y, read, update, batch, exchange=None):
        tt, parts, rank, height = self.cards.tt, self.parts, self.rank, s.shape[-2]//(STREAMS+1)
        rows = 16 if height == 32 and batch and batch.most == 16 else height
        groups = 1 if rows == 8 and batch and batch.most == 1 else rows//4   # four rows of the SFPU, even in a tile of eight
        p, tile = Launch(self.cards), (rows, 32)

        def shard(index, tensor):
            # A step of at most 16 uses the upper halves of the tiles of its line and streams, at their usual distance.
            p.shard(index, tensor)
            if rows < height:
                p.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(index, tensor.dtype, tensor.buffer_page_size(), tt.TileDescriptor(*tile))]

        size = dict(rows=rows, parts=parts, rank=rank, update=('keep', 'add', 'set').index(update), read=read is not None,
                    injects=read is not None and read.injects)
        last, x = -(-(parts+1+rank)//p.wide)*p.wide-1, None      # 1/rms is for the line and column cores
        ring = read.ring.turn(read) if read and read.ring else None
        size.update(ring=0)
        if ring:
            size.update(ring=ring.size, block=PAGE*TILE_BYTES[read.format], more=ring.more)
        # A sender of the sum can run on NoC 1 while NoC 0 looks after both the sum and the ring.
        common = []
        if exchange:
            common, more = exchange.inside(p, y, batch)
            size.update(more)
        size.update(prefix=len(common))
        shard(27, s), shard(16, s)
        if rows == 8:
            p.buffer(15, range(parts), 'fp32', 1)       # all four streams in one tile
        if y is not None:
            shard(30, y)
        if read:
            x = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, height, self.hidden)), tt.bfloat16, tt.TILE_LAYOUT,
                                                           line(self.cards, self.hidden, height), tt.Tile((height, 32))), self.cards.mesh)
            shard(21, x)
            cores, messages = range(max(last+1, self.cores)), parts*(2 if rows > 16 else 1)//16
            held = PAGE if ring else STREAMS*rank           # the kernels put the buffers over the ring
            for index, format, tiles in ((29, 'bf16', 1), (4, read.format, held), (5, read.format, held),
                                         (13, 'fp32', messages), (14, 'fp32', messages)):
                p.buffer(index, cores, format, tiles)
            p.buffer(28, cores, 'fp32', 1, tile=(16, 32))
            for index, tiles in (17, 1), (18, STREAMS), (24, 1):
                p.buffer(index, cores, 'fp32', tiles, tile=tile)
            for index, format, tiles in ((8, 'fp32', 1), (9, 'bf16', rank), (10, 'fp32', 1), (11, 'bf16', parts//STREAMS), (12, 'fp32', STREAMS),
                                         (6, 'fp32', STREAMS), (7, 'fp32', STREAMS),
                                         (20, 'bf16', rank), (22, 'fp32', 1), (23, 'bf16', 1), (25, 'fp32', 1), (26, 'fp32', 1)):
                p.buffer(index, cores, format, tiles, page=TILE_BYTES[format]*rows//32+STAMP, tile=tile)
            p.semaphore(), p.semaphore()
        weights = (read.small, read.weights) if read else ()
        small, matrix = [t.buffer_address() for t in weights] or [0]*2
        table = self.table.buffer_address()
        first = [*common, table, matrix, *(self.times(read) if read else [0]*2*self.pages)]
        blocks, facts = (ring.args, [ring.start, ring.first]) if ring else ([], [])
        for role, those in enumerate((range(parts), range(parts, parts+1), range(parts+1, parts+1+rank), range(parts+1+rank, self.cores)) if read else (range(parts),)):
            p.move('nn_gated_io', those, int(role >= 2), common=[*first, s.buffer_address(), last, *blocks], role=role, **size)
            p.compute('nn_gated_compute', those, common=[*common, table, 1/self.hidden, self.eps, *facts], fidelity='HiFi2', full=True,
                      exact=(8, 15, 16, 27, 28), role=role, groups=groups, **size)
        if exchange and self.cores < len(p.all):
            p.move('nn_gated_io', range(self.cores, len(p.all)), common=common, role=4, **size)
        if read:
            p.move('nn_gated_weights', range(parts), 1, common=[*first, small], **size)
        p.run(*([y] if y is not None else []), *([exchange.area] if exchange else []), *([batch.table] if exchange and batch else []), *weights, *([x] if read else []), self.table, s)
        return x
