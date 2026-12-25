"""The gated streams of gated.py for a chunk, in kernels of our own (kernels/nn_gated_chunk.hpp): one program writes y and reads the input of the next part.

    chunk = GatedChunk(cards, hidden)
    reads = [chunk.read(weights, name) for name in ...]
    s = chunk.room(rows)                    # when the engine is made: what a chunk keeps over a yield
    chunk.begin(s, embeddings, reads[0])    # s.x is the input of the first part
    chunk.pass_on(s, y, reads[1])           # and now that of the next one
    chunk.peek(s, y, reads[2])              # the same, but the streams are not written ...
    chunk.pass_on(s, z, reads[3], before=y) # ... before they take the next one, too

The streams are [1, 4, rows, hidden] in BF16 in GDDR, as those of the official code. y and x: [1, 1, rows, hidden]. x is in BFP8, for it goes to all
cards: that is half of the bytes, and the answers are as good."""
from dataclasses import dataclass, replace

import numpy as np

from .cards import FORMATS
from .launch import Launch
from .weights import pack

STREAMS = 4
PAGE = 8                            # tiles
KEEP, ADD, SET = range(3)           # what happens to the streams before they are read


@dataclass(frozen=True)
class Read:
    """The weights of one read in GDDR, the tiles for 32 columns of all streams one behind the other."""
    down: object                    # 4 x hidden to rank, with the scale of the norm and 1/4 in it
    inject: object                  # 4 x hidden to the 4 streams, or None
    up: object                      # rank to 4 x hidden
    scale: object                   # of the norms
    rank: int                       # tiles
    formats: tuple                  # of down and up


@dataclass(frozen=True)
class Room:
    streams: object                 # [1, 4, rows, hidden]
    take: object                    # a tile for 32 rows: what every stream takes of the next y
    later: object                   # and of the one behind it, if a part has only had a peek()
    x: object                       # [1, 1, rows, hidden] in GatedChunk.gives


class GatedChunk:
    gives = 'bfp8'
    elements = 3
    window = 6, 2, 8                                        # pages of a group, groups, pages to write
    channel = 3                                             # the virtual one of what is written
    late = 2                                                # rows of tiles for which a core has room between what it computes and GDDR

    def __init__(self, cards, hidden, eps=1e-6, early=3):
        """early: the same on the way from GDDR. Two take as long as three, and 69 KB less of L1."""
        self.cards, self.parts, self.eps, self.early = cards, hidden//32, eps, early
        if self.parts < cards.grid.x:
            raise ValueError(f'{hidden} columns are too few for {cards.grid.x} cores')

    def read(self, weights, name):
        cards, parts = self.cards, self.parts

        def pages(tiles, each):
            return cards.put(np.ascontiguousarray(tiles).reshape(-1, each*tiles.shape[-1]).view('<u4'), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)
        down, up = (weights.tiles(f'{name}.{m}') for m in ('down', 'up'))
        rank = len(up)
        if STREAMS*rank % PAGE or rank+2 > cards.grid.x:
            raise ValueError(f'a rank of {32*rank} does not fit a line of cores')
        # The gates are twice a sigmoid. A tile has the scales of stream s in row s.
        scale = np.zeros((parts, 32, 32), 'f')
        scale[:, :STREAMS] = weights.values(name+'.norm').reshape(STREAMS, parts, 32).swapaxes(0, 1)/(2*STREAMS)
        inject = None
        if name+'.inject' in weights.tensors:               # the gate of stream s has to come to column 4s (kernels/nn_gated_chunk.hpp)
            inject = pack(np.repeat(weights.values(name+'.inject'), 4, 1), 'bf16')
            inject = pages(inject.reshape(STREAMS, parts, -1).swapaxes(0, 1), STREAMS)
        return Read(pages(down.reshape(STREAMS, parts, rank, -1).swapaxes(0, 1), PAGE), inject,
                    pages(up.reshape(rank, STREAMS, parts, -1).transpose(2, 0, 1, 3), PAGE), pages(pack(scale.reshape(-1, 32), 'fp32'), 1),
                    rank, tuple(weights.format(f'{name}.{m}') for m in ('down', 'up')))

    def _tensor(self, format, *shape):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape(shape), format, tt.TILE_LAYOUT, buffer_type=tt.BufferType.DRAM), self.cards.mesh)

    def _x(self, rows):
        return self._tensor(getattr(self.cards.tt, FORMATS[self.gives]), 1, 1, rows, 32*self.parts)

    def room(self, rows):
        tt = self.cards.tt
        return Room(self._tensor(tt.bfloat16, 1, STREAMS, rows, 32*self.parts), *(self._tensor(tt.float32, 1, 1, rows, 32) for _ in range(2)), self._x(rows))

    def begin(self, room, y, read):
        """All streams are y."""
        self._run(room, [(y, None)], read, SET)

    def pass_on(self, room, y, read, before=None):
        """The streams take y. y None: they only are read, read None: only written. before: the y that a peek() has had: they take that, too."""
        added = [] if y is None else [(y, room.take)] if before is None else [(before, room.take), (y, room.later)]
        self._run(room, added, read, ADD if added else KEEP)

    def peek(self, room, y, read):
        """What a part reads of the streams with y. They themselves take it only with the next one, in pass_on(before=y), and are written once for both."""
        self._run(replace(room, take=room.later), [(y, room.take)], read, ADD, stores=False)

    def look(self, streams, read):
        """What a part reads of the streams, and what they take of its result, or None."""
        tt, rows = self.cards.tt, streams.shape[2]
        x, take = self._x(rows), self._tensor(tt.float32, 1, 1, rows, 32) if read.inject else None
        self._run(Room(streams, take, None, x), [], read, KEEP)
        return x, take

    def _run(self, room, added, read, update, stores=True):
        """added: (y, what the streams take of it). What they take of the next one goes to room.take."""
        p, parts, rows = Launch(self.cards), self.parts, -(-room.streams.shape[2]//32)
        high, rank, takes = min(self.cards.grid.y, rows), read.rank if read else 0, bool(read and read.inject)
        cores, sums = range(p.wide*high), rank+takes
        ys, stores = len(added), stores and update != KEEP
        form = {next(name for name, theirs in FORMATS.items() if y.dtype == getattr(self.cards.tt, theirs)) for y, _ in added}
        if len(form) > 1:
            raise ValueError(f'{form}: what the streams take at once has to have one format')
        # First the buffers that all cores have. TT-Metal puts those behind the end of the first ones that it finds on some of the cores, and others
        # can be longer. So all are at one address: the cores of a line look into them.
        for index, format, tiles, size, there in (
                (2, 'fp32', self.early*ys*256, 16, update == ADD), (7, 'fp32', 2*p.wide, 0, read), (8, 'fp32', 2*256, 16, read),
                (9, 'bf16', 2*rank, 0, read), (10, 'uint32', self.late, 64, read), (18, 'fp32', 2, 0, read), (19, 'fp32', 2*sums, 0, read), (20, 'fp32', 2, 0, read),
                (21, 'bf16', 2, 0, read), (23, 'fp32', 2, 0, takes), (24, 'uint32', self.late, 64, read)):
            if there:
                p.buffer(index, cores, format, tiles, size)
        # And those for the columns that a core has: a buffer has to end behind a whole row of them.
        columns = [(c+1)*parts//p.wide-c*parts//p.wide for c in range(p.wide)]
        for n in sorted(set(columns)):
            those = [i for i in cores if columns[i % p.wide] == n]
            for index, format, tiles, there in (
                    (0, 'bf16', self.early*STREAMS*n, update != SET), (1, *(form or {None}), self.early*ys*n, ys), (13, 'bf16', 2*n, read), (16, 'bf16', self.late*STREAMS*n, True),
                    (3, read and read.formats[0], STREAMS*rank*n, read), (4, 'bf16', STREAMS*n, takes), (5, read and read.formats[1], STREAMS*rank*n, read),
                    (6, 'fp32', n, read), (17, 'bf16', 2*STREAMS*n, read), (22, self.gives, 2*n, read)):
                if there:
                    p.buffer(index, those, format, tiles)
        for _ in range(10):
            p.semaphore()
        size = dict(parts=parts, rank=rank, tall=rows, high=high, update=update, ys=ys, stores=stores, read=read is not None, takes=takes,
                    group=self.window[0], groups=self.window[1], writes=self.window[2], early=self.early, late=self.late)
        lines = high//2                                     # those that read on NoC 1 and write on NoC 0
        weights = (read.down, read.inject, read.up, read.scale) if read else (None,)*4
        inputs = [t for t in (*(t for pair in added for t in pair), None if stores else room.streams, *weights) if t is not None]
        outputs = [t for t in (room.take, room.x if read else None, room.streams if stores else None) if t is not None]
        first, second = (*added, (None, None), (None, None))[:2]

        def address(t):
            return 0 if t is None else t.buffer_address()
        for some, noc in (range(p.wide*lines, p.wide*high), 0), (range(p.wide*lines), 1):
            if some:
                p.move('nn_gated_chunk_gather', some, noc, args=lambda i: divmod(i, p.wide), common=[address(t) for t in (room.streams, *first, *weights, *second)], **size)
                p.move('nn_gated_chunk_save', some, 1-noc, args=lambda i: divmod(i, p.wide), common=[address(t) for t in (room.streams, room.take, room.x)],
                       channel=self.channel, **size)
        p.compute('nn_gated_chunk', cores, args=lambda i: divmod(i, p.wide), fidelity='HiFi2', precise=self.gives == 'bfp8', elements=self.elements, eps=np.float32(self.eps).view('<u4'), **size)
        p.run(*inputs, *outputs)
