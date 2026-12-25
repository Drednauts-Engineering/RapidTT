"""The residual x of a step, and the RMS norms around what a part of the model adds to it, in one program for every part.

    net = Residual(cards, scales, eps)                  # scales: [norms, width]. eps: before a part, behind a part
    z = net.begin(e, 0)                                 # x = norm(e), z = norm(x) times scale 0
    z = net.add(part(z), 1, 2)                          # x += norm(y) times scale 1, z = norm(x) times scale 2
    z, t = net.add(part(z), 3, 4, tap=True)             # t: a line with x

e, y, z and t are lines (rows.py). x stays in the L1 of the cores of a line, in FP32. y has to be the sum over the cards. Without an eps
for behind a part (None) there is no norm there: x += y, and x = e, or with net.begin(e, 0, rows, times=True) every row of e times the number, in
FP32, that the table of the rows has as the first of its `more`.

Both norms need sums over all columns, the second one of the new x. But with u = y scale and c = 1/rms(y)

    sum (x + c u)^2 = sum x^2 + 2 c sum x u + c^2 sum u^2,

so every core sends four sums of each row to a root, the first core behind the line, and gets both factors back at once.
"""
import numpy as np

from .launch import FORMATS, Launch
from .rows import everywhere, line


def halves(a):
    """The words of [n, 2 m] numbers in BF16, two in each: [n, m]"""
    bits = np.ascontiguousarray(a, '<f4').view('<u4')
    return ((bits+0x7fff+(bits >> 16 & 1)) >> 16).astype('<u2').view('<u4')


class Residual:
    def __init__(self, cards, scales, eps, other=None, out='bf16'):
        """other: a Residual that no program needs as long as this one is in use, and the other way round. Both have their x in the same place.
        out: the format of z. BFP8 takes half of the way to the cores of the next product."""
        self.cards, self.eps, self.out = cards, eps, getattr(cards.tt, FORMATS[out])
        norms, self.width = scales.shape
        self.each = line(cards, self.width).shard_spec.shape[1]//32
        self.cores = self.width//32//self.each
        if self.cores >= cards.grid.x*cards.grid.y:
            raise ValueError(f'{self.width} columns leave no core for the norms')
        # On the core of a column, all scales for it: [cores, norms, tiles, 32]
        tt, words = cards.tt, np.ascontiguousarray(halves(scales).reshape(norms, self.cores, -1).transpose(1, 0, 2)).reshape(self.cores, -1)
        spread = tt.ShardSpec(line(cards, self.width).shard_spec.grid, (1, words.shape[1]), tt.ShardOrientation.ROW_MAJOR)
        self.scales = cards.put(words, tt.uint32, layout=tt.ROW_MAJOR_LAYOUT,
                                memory=tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spread))
        # Rows of a tile -> x. It is there from the beginning, or it would take the room from programs that have found theirs before the first step: those
        # of the encoder of images.
        self.x = other.x if other else {rows: self._line(tt.float32, rows) for rows in (8, 32)}
        self.rows = None

    def begin(self, e, before, rows=None, times=False, go_on=False):
        """x = norm(e), or x = e with go_on. Returns norm(x) times the scale `before`. rows: rows.Rows. Only the rows of its table are computed, here and
        in what is added until the next begin(). The others are 0, whatever e and the parts have there. Without it: all."""
        self.rows = rows
        return self._run(e, None, before, start=True, times=times, plain=go_on)

    def add(self, y, behind, before, tap=False):
        """x += norm(y) times the scale `behind`. Returns norm(x) times the scale `before`, and with tap also x."""
        return self._run(y, behind, before, tap=tap)

    def _line(self, format, rows):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows, self.width)), format, tt.TILE_LAYOUT, line(self.cards, self.width, rows),
                                                          tt.Tile((rows, 32))), self.cards.mesh)

    def _run(self, y, behind, before, start=False, tap=False, times=False, plain=False):
        tt, cards, each, rows, some = self.cards.tt, self.cards, self.each, y.shape[-2], self.rows
        if rows not in self.x:
            self.x[rows] = self._line(tt.float32, rows)
        x, *out = self.x[rows], self._line(self.out, rows), *(self._line(tt.bfloat16, rows) for _ in range(tap))
        p = Launch(cards)
        for index, tensor in (0, x), (1, y), (16, x), *enumerate(out, 17):
            p.shard(index, tensor)
            if rows == 8:                                   # two faces of 8 rows as one of 16: what is done to each number is the same
                p.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(index, tensor.dtype, tensor.buffer_page_size(), tt.TileDescriptor(16, 16))]
        tile = (32, 32) if rows == 32 else (16, 16)
        blocks = 1+(rows == 32)                             # of 16 rows, or of 8
        for index, format, pages in ((2, 'bf16', 1), (3, 'fp32', 1), (4, 'fp32', 2//blocks)):
            p.buffer(index, p.all, format, pages, tile=tile)
        p.buffer(5, p.all, 'fp32', -(-self.cores*blocks//16) | 1)
        for index in (6, 7) if times else (6,):
            p.buffer(index, p.all, 'fp32', 1)
        arrived, ready = p.semaphore(), p.semaphore()
        root = self.cores
        shape = dict(rows=rows, each=each, parts=self.cores, root=root, start=start, plain=plain or self.eps[1] is None, tap=tap,
                     times=times, counted=some is not None, last=cards.grid.x*cards.grid.y-1)
        lines, table = range(self.cores), some.table.buffer_address() if some else 0
        for noc in 0, 1:
            p.move('nn_residual_io', [*lines, root], noc, common=[table, table+4*some.at['more'] if times else 0], arrived=arrived, ready=ready, **shape)
        # The scale behind the part, if there is one, and then that before the next
        if behind not in (None, before-1):
            raise ValueError(f'the scales {behind} and {before} do not stand together')
        p.compute('nn_residual_compute', [*lines, root], common=[1/self.width, *(e or 0. for e in self.eps),
                                                                 self.scales.buffer_address()+(before-1)*each*64, table], full=True, exact=(0, 7),
                  precise=self.out == tt.bfloat8_b, **shape)
        p.run(y, self.scales, *([some.table] if some else []), x, *out)
        return tuple(out) if tap else out[0]


def pieces(rows, pairs, cores):
    """Into how many parts, each for a core, to cut a row of so many pairs of tiles, so that `cores` are done with all rows soonest: 8 at most."""
    return min(range(1, min(8, cores, pairs)+1), key=lambda n: (-(-rows//(cores//n))*-(-pairs//n), n))


class LongResidual:
    """The same for a chunk. e, y and z are [1, 1, rows, width] in GDDR, z in BFP8, the others in BF16 or BFP8. z has a place of its own, where it is
    until the next one comes. The rows of tiles are for groups of cores. Each core has some columns, and sends the sums over them to its group. x stays
    in the L1 of these cores, in BF16: with FP32 the answers of Glimmer are not better."""
    def __init__(self, cards, scales, eps, rows, keep=True):
        """scales: as for Residual, or another LongResidual, for at least as many rows. This one has its scales then, and x in the same place: of two
        chunks at the same time only one can have it. keep: False: there is only begin(), and no x."""
        tt, self.cards, self.eps = cards.tt, cards, eps
        if isinstance(scales, LongResidual):
            self.scales, self.width = scales.scales, scales.width
        else:                                               # 1,024 of them in a page, and a norm begins with one
            self.width, words = scales.shape[1], halves(scales)
            words = np.pad(words, ((0, 0), (0, -words.shape[1] % 512))).reshape(-1, 512)
            self.scales = cards.put(words, tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
        self.z = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows, self.width)), tt.bfloat8_b, tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG),
                                              cards.mesh)
        self.x, (parts, groups, turns, most) = None, self._share(rows//32)
        if keep and isinstance(scales, LongResidual):
            self.x = scales.x
        elif keep:
            self.x = everywhere(cards, turns*most*512)

    def _share(self, tall):
        """Of so many rows of tiles: cores of a group, groups, and the rows of a group and the tiles of a core in each, at most."""
        cores, pairs = self.cards.grid.x*self.cards.grid.y, self.width//64
        parts = pieces(tall, pairs, cores)
        groups = min(tall, cores//parts)
        return parts, groups, -(-tall//groups), 2*-(-pairs//parts)

    def begin(self, e, before):
        """e: also a list of tensors in the same format, whose sum it is."""
        return self._run(e if isinstance(e, list) else [e], 0, before, start=True)

    def add(self, y, behind, before, tap=None):
        """tap: a tensor in BFP8 in GDDR that gets x, too."""
        return self._run([y], behind or 0, before, tap=tap)

    def last(self, chunk, tile):
        """The last row of x as a line in BF16 for a step with so many rows in a tile: this row, then zeros. chunk: the rows.Rows of the chunk."""
        tt, cards, p, (_, _, rows, width) = self.cards.tt, self.cards, Launch(self.cards), self.z.shape
        memory = line(cards, width, tile)
        spec = tt.TensorSpec(tt.Shape((1, 1, tile, width)), tt.bfloat16, tt.TILE_LAYOUT, memory, tt.Tile((tile, 32)))
        y, cores = tt.allocate_tensor_on_device(spec, cards.mesh), range(memory.shard_spec.grid.num_cores())
        p.shard(16, y)
        p.move('nn_residual_chunk_last', cores, common=[t.buffer_address() for t in (cards.number, chunk.table, self.x)],
               each=memory.shard_spec.shape[1]//32, height=tile, divided=rows < chunk.most, **self._shape(rows//32))
        p.run(cards.number, chunk.table, self.x, y)
        return cards.sum(y) if rows < chunk.most else y

    def _shape(self, tall, bytes_y=0, terms=1):
        parts, groups, _, _ = self._share(tall)
        return dict(rows=32, parts=parts, groups=groups, tall=tall, columns=self.width//32, bytes_y=bytes_y, terms=terms)

    def _run(self, terms, behind, before, start=False, tap=None):
        tt, y, keep = self.cards.tt, terms[0], self.x is not None
        p, tall = Launch(self.cards), y.shape[2]//32
        parts, groups, turns, most = self._share(tall)
        cores, pages = range(parts*groups), -(-self.width//1024)
        given = 'bfp8' if y.dtype == tt.bfloat8_b else 'bf16'
        for index, format, n in ((1, given, turns*most*len(terms)), (2, 'bf16', 2*-(-most//32)), (3, 'fp32', turns), (4, 'fp32', parts*turns),
                                 (5, 'fp32', turns), (17, 'bfp8', 8), (18, 'bfp8', 8*(tap is not None))):
            if n:
                p.buffer(index, cores, format, n)
        for index in (0, 16) if keep else ():
            p.shard(index, self.x)
            p.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(index, tt.bfloat16, 2048, tt.TileDescriptor(32, 32))]
        p.semaphore()
        shape = dict(self._shape(tall, y.buffer_page_size(), len(terms)), start=start, plain=self.eps[1] is None, keep=keep, tap=tap is not None)
        p.move('nn_residual_chunk_read', cores, 0, common=[t.buffer_address() for t in terms], **shape)
        p.move('nn_residual_chunk_write', cores, 1, common=[self.z.buffer_address(), self.scales.buffer_address(), behind*pages, before*pages,
                                                            tap.buffer_address() if tap else 0], **shape)
        p.compute('nn_residual_chunk_compute', cores, common=[1/self.width, *(e or 0. for e in self.eps)], full=True, exact=(4, 5), precise=True, **shape)
        p.run(*terms, self.scales, *([self.x] if keep else []), *([tap] if tap else []), self.z)
        return self.z
