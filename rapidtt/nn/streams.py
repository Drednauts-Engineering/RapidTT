"""Several residual streams, each of which forgets a little of itself and takes its share of what a part of the model gives.

    s <- stay s + put y         for every stream s: `stay` and `put` are a number for each
    x = norm(sum of share s)    what a part reads: a mix of the streams with a number for each, and its RMS norm

One program does both: it writes, and it reads for up to two parts. The streams are the same on all cards, so y has to be the sum over the
cards. In a step they are in the L1 of the cores of a line (rows.py), in FP32: kernels/nn_streams.hpp says how. In a chunk they are
in GDDR, in BF16: kernels/nn_streams_chunk.cpp.
"""
from collections import namedtuple
from contextlib import nullcontext

import numpy as np

from .cards import FORMATS
from .launch import Launch, together
from .rows import line
from .weights import TILE_BYTES

FACE = 1024                         # bytes of 16 x 16 values in FP32
COLUMNS, TOGETHER = 8, 3            # tiles of a row in a chunk that are read together; that are normed together (kernels/nn_streams.hpp)
TEAM = 8                            # cores at most that take a row of tiles in a chunk together (kernels/nn_streams_chunk.hpp)
AHEAD, GROUPS = 3, 6                # such parts of a row that are on the way from the GDDR at a time; room for so many times TOGETHER tiles of a line
Scale = namedtuple('Scale', 'step chunk')
Read = namedtuple('Read', 'shares scale format', defaults=('bf16',))        # What a part reads. format: of a chunk of it, bf16 or bfp8


def teams(tall, eights, cores):
    """For a chunk of `tall` rows of tiles, with 8 x eights columns: how many cores take a row together, and how many such teams there are. So the core
    with the most to do has as little as possible."""
    def most(split):
        return -(-tall//min(tall, cores//split))*-(-eights//split)
    split = min(range(1, min(eights, cores, TEAM)+1), key=most)
    return split, min(tall, cores//split)


class Streams:
    def __init__(self, cards, width, count=3, eps=1e-5):
        self.cards, self.width, self.count, self.eps = cards, width, count, eps
        self.each = line(cards, width).shard_spec.shape[1]//32
        self.cores = width//32//self.each               # of the line. The next one is the root
        if self.cores >= cards.grid.x*cards.grid.y:
            raise ValueError(f'{width} columns leave no core for the norm')

    def scale(self, values):
        """The scale of a norm [width], as the kernels read it: a face for 32 columns, eight times each row of 16."""
        tt = self.cards.tt
        faces = np.repeat(np.asarray(values, 'f').reshape(-1, 2, 1, 16), 8, 2).reshape(-1, 256)
        return Scale(*(self.cards.put(faces, kind, layout=tt.ROW_MAJOR_LAYOUT) for kind in (tt.float32, tt.bfloat16)))

    def _tensor(self, rows, count=1, format='bfloat16', memory=None, tile=32):
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, count, rows, self.width)), getattr(tt, format), tt.TILE_LAYOUT,
                             memory or tt.DRAM_MEMORY_CONFIG, tt.Tile((tile, 32)))
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    def room(self, rows, count=None, format='bf16'):
        """Memory for the streams of a chunk, or for `count` things of so many rows."""
        return self._tensor(rows, count or self.count, FORMATS[format])

    def begin(self, y, reads, s=None, out=None):
        """All streams are y. reads: up to two Reads. Returns the streams, and what every read gives: lines in a step. In a chunk (y in GDDR)
        everything stands as y, and can go to memory that is there: s of room(), and `out`, one for every read."""
        if not y.is_sharded():                          # 32 rows can be a chunk, too: those that one of several cards has
            s = s or self.room(y.shape[-2])
            return s, self._chunk(s, y, None, None, reads, out)
        return self._step(None, y, None, None, reads)

    def norm(self, y, read, rows=None, reduce=False):
        """What `read` gives if all streams are y. Nobody keeps them. rows, reduce: of pass_on()"""
        return (self._chunk(None, y, None, None, [read], None) if not y.is_sharded() else self._step(None, y, None, None, [read], rows, reduce)[1])[0]

    def pass_on(self, s, y, stay, put, reads, out=None, rows=None, reduce=False, expect=None, beside=None):
        """The streams take y, in place. Returns what every read gives. reduce: y, a line, is only this card's part of a sum, and becomes the sum. That is one
        program for a line in BF16 that fits the exchange. rows: those of the step. expect: ask for weights on NoC 0 of the last core, if it is free. beside: moe.Parts, of which every card
        gets all with the sum."""
        return self._step(s, y, stay, put, reads, rows, reduce, expect, beside)[1] if y.is_sharded() else self._chunk(s, y, stay, put, reads, out)

    def _numbers(self, stay, put, reads):
        """The arguments of the kernels that compute: nn_streams_math.hpp."""
        both = (stay, put) if stay is not None else ([0]*self.count, [1]*self.count)
        return [float(v) for v in (*both[0], *both[1], *(v for r in reads for v in r.shares), 1/self.width, self.eps)]

    def _step(self, s, y, stay, put, reads, batch=None, reduce=False, expect=None, beside=None):
        exchange = self.cards.exchange if reduce and self.cards.n > 1 else None         # if the program adds up y first
        if exchange and not (y.dtype == self.cards.tt.bfloat16 and exchange.fits(y)):
            y, exchange = self.cards.sum(y, batch), None
        if beside and not exchange:
            raise ValueError('nothing goes from card to card here')
        tt, p, n, each, rows, parts = self.cards.tt, Launch(self.cards), self.count, self.each, y.shape[-2], self.width//32
        big, start, wide = rows == 32, s is None, self.cards.grid.x
        halves, blocks, pairs = 1+big, 2*len(reads) if big else 1, -(-parts//32)
        memory = line(self.cards, self.width, rows)
        if start:
            tall = tt.ShardSpec(memory.shard_spec.grid, (n*rows, 32*each), tt.ShardOrientation.ROW_MAJOR)
            s = self._tensor(n*rows, 1, 'float32', tt.MemoryConfig(memory.memory_layout, tt.BufferType.L1, tall), rows)
        out = [self._tensor(rows, 1, 'bfloat16', memory, rows) for _ in reads]

        root = self.cores
        last = root//wide*wide+min(root, wide-1)            # the last core of the rectangle that has them all
        everywhere = range(last+1)
        for index, tensor in (20, s), (21, y), (16, s), *enumerate(out, 17):
            p.shard(index, tensor)
            if not big:                                     # a tile of 8 rows as one face
                size = FACE if tensor.dtype == tt.float32 else FACE//2
                p.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(index, tensor.dtype, size, tt.TileDescriptor(16, 16))]
        for index, pages in (22, len(reads)*each), (24, halves*each), (27, blocks):
            p.buffer(index, everywhere, 'fp32', pages, tile=(16, 16))
        p.buffer(26, everywhere, 'fp32', blocks*pairs, tile=(16, 32))
        p.buffer(23, everywhere, 'fp32', len(reads)*each, tile=(32, 32) if big else (16, 16))
        p.semaphore()
        first, more = exchange.inside(p, y, batch, beside) if exchange else ([], {})
        numbers, scales = self._numbers(stay, put, reads), [r.scale.step for r in reads]
        sizes = dict(more, streams=n, rows=rows, each=each, reads=len(reads), parts=parts, start=start, prefix=len(first))
        # Send all the kernels just once. The root and the cores behind it know their roles by their number.
        cores = p.all if exchange else everywhere
        if last == p.all[-1]:
            expect = None
        if exchange and expect:                             # its unpacker counts the sum for the absent mover, too
            sizes['letter'] = p.all[-1]
        p.move('nn_streams_io', cores[:-1] if exchange and expect else cores, common=[*first, *(t.buffer_address() for t in scales)], **sizes)
        p.compute('nn_streams_compute', cores, common=[*first, *numbers], full=True, exact=set(range(64))-{0, 1, 21}, **sizes)
        if exchange:
            p.move('nn_sum_send', p.all, 1, common=first, **more)
        with together(self.cards) if expect else nullcontext():
            p.run(y, *([exchange.area, *([batch.table] if batch else [])] if exchange else []), *([beside.memory] if beside else []), *scales, s, *out)
            if expect:
                expect()
        return s, out

    def _chunk(self, s, y, stay, put, reads, out):
        p, n, tall, parts = Launch(self.cards), self.count, y.shape[-2]//32, self.width//32
        if parts % COLUMNS:
            raise ValueError(f'a chunk has a multiple of {32*COLUMNS} columns, not {self.width}')
        out, kept = out or [self.room(y.shape[-2], 1, r.format) for r in reads], [] if s is None else [s]
        split, many = teams(tall, parts//COLUMNS, len(p.all))
        cores, most = range(split*many), -(-parts//COLUMNS//split)*COLUMNS      # most: columns that a core has room for
        p.buffer(0, cores, 'bf16', AHEAD*COLUMNS*(1 if stay is None else n+1))
        if kept:
            p.buffer(16, cores, 'bf16', 2*COLUMNS*n)
        for index in 3, 4:
            p.buffer(index, cores, 'fp32', 1)
        if split > 1:
            p.buffer(5, cores, 'fp32', 2*split)
            p.semaphore(), p.semaphore()
        if reads:
            p.buffer(1, cores, 'bf16', len(reads)*most, tile=(16, 16))
            p.buffer(2, cores, 'bf16', len(reads)*most)
        for index, read in enumerate(reads, 17):
            p.buffer(index, cores, read.format, GROUPS*TOGETHER)
        scales, place = [r.scale.chunk for r in reads], s.buffer_address() if kept else 0
        sizes = dict(streams=n, rows=32, each=1, reads=len(reads), parts=parts, start=stay is None, tall=tall, split=split, teams=many, kept=len(kept),
                     columns=COLUMNS, ahead=AHEAD, groups=GROUPS, **{f'line{i}': TILE_BYTES[reads[i].format] if i < len(reads) else 0 for i in range(2)})
        p.move('nn_streams_chunk_io', cores, noc=0, common=[place, *(t.buffer_address() for t in (y, *scales))], writer=0, **sizes)
        p.move('nn_streams_chunk_io', cores, noc=1, common=[place, *(t.buffer_address() for t in out)], writer=1, **sizes)
        p.compute('nn_streams_chunk', cores, common=self._numbers(stay, put, reads), full=True, exact={3, 4, 5}, precise=True, **sizes)
        p.run(y, *scales, *kept, *out)
        return out
