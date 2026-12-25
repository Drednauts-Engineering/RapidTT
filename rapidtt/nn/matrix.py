"""Products of activations with matrices of the weights: the same code for any number of cards.

    down = Matrix(cards, weights, Block('layers.0.ffn.down', 'inputs'))
    y = cards.sum(down.step(x))                                 # x and y are lines (rows.py)
    mix = Matrix(cards, weights, ['layers.0.mixer.q', Block('layers.0.mixer.k', parts=2)])
    y = mix.step(x)                                             # side by side, with the same x. In y each begins with tile mix.at[name]
    both = Matrix(cards, weights, [[Block('a.down', 'inputs')], [Block('b.down', 'inputs')]])
    y = both.step(x1, x2)                                       # below each other: every row has its x, and y is the sum of the products

A core multiplies in one format. So where the format changes, the next matrix begins on another core, and there are columns of zeros
before it. All of that is known from the list of the weights, and it is the same on all cards.
"""
from collections import namedtuple
from dataclasses import dataclass
from itertools import cycle, groupby, takewhile
from math import prod

import numpy as np

from . import chunk
from .cards import FORMATS
from .dense import FIDELITY, GIVEN, Run, below, operands, piece, product
from .launch import Apart, Launch, together as one_program
from .moe import empty_table, free
from .push import CHUNK, ask
from .weights import TILE_BYTES

ROOM = 1080 << 10                   # bytes of L1 for the buffers of a product of many rows


# What the memory puts into the L1 of the cores of a product: a tensor for it, the address where each of them counts, how many of its blocks and their bytes, and if these are all
Pushed = namedtuple('Pushed', 'area flag blocks bytes all')


@dataclass(frozen=True)
class Block:
    """A matrix, and what of it card i of n has. split: 'outputs': the i-th part of them. 'inputs': that of the inputs, for the same part of
    x; then cards.sum() makes the product of the parts. None: all. parts: so many, not n: cards beside each other have the same one."""
    name: str
    split: str | None = 'outputs'
    parts: int = 0


def places(blocks, cores, own=0):
    """blocks: (tiles, formats) side by side. The tile where each begins, those of the line, and those of a core: as few as it takes, or `own`, if that
    is enough. Both are whole cores, so there can be zeros behind the end."""
    each = max(own, -(-sum(tiles for tiles, _ in blocks)//cores))
    while True:
        starts, end, last = [], 0, None
        for tiles, formats in blocks:
            if formats != last:
                end = -(-end//each)*each
            starts.append(end)
            end, last = end+tiles, formats
        # Wide enough for rows.line() to come to the same number for a core, if that is not what somebody wanted
        end = -(-max(end, 0 if each == own else (each-1)*cores+1)//each)*each
        if end <= each*cores:
            return starts, end, each
        each += 1


def spread(pairs, cores):
    """For so many cores in eights every one has the same odd number of columns of so many pairs, 1 or 3: one more comes into DST from the core
    beside it (dense.py), and copy_tile() to the tiles 4 to 7 of DST spoils others. 0 if there is no such number."""
    return next((n for n in range(cores//8*8, 0, -8) if 2*pairs % n == 0 and 2*pairs//n in (1, 3)), 0)


def together(rows, columns, cores, padding=1/8):
    """How a step takes a matrix with so many cores: the columns of each, how many have the same ones, as few as it takes, and the columns of zeros
    behind the last one, at most `padding` times the columns. (0, 1, 0) if it cannot. The sums of all that have a column together have to fit
    into DST."""
    ways = [(each*(cores//n)-columns, n, each) for n in range(1, 9) if cores % n == rows % n == 0 for each in [-(-columns//(cores//n))] if n*each <= 8]
    zeros, n, each = min(ways, default=(columns, 1, 0))
    return (each, n, zeros) if zeros <= columns*padding else (0, 1, 0)


class Matrix:
    ring = None                                                     # an Ahead (ahead.py) that brings the weights
    pushed = None                                                   # what the memory brings for the next step(), if somebody has asked for it: expect()

    def __init__(self, cards, weights, blocks, act=None, deep=0, whole=False, loose=False, chunks='bf16', steps='bf16', cores=0, padding=1/8):
        """blocks: one, a list of them side by side, or a list of such lists, one below the other. A name stands for Block(name).
        act: 'silu', 'relu2' or 'swiglu'. What it gives is rounded, and nothing before. deep: all rows of the columns of a core stand
        behind each other in one bank, and the cores are eights, as ahead.py needs them. It is the number of blocks (dense.piece) that a core gets at
        least: there are zeros behind the rows. whole: every card has all of them, whatever the blocks say, and only for chunk(): the rows of every
        column of tiles stand behind each other in one bank, for that is the fastest way to read them there.
        loose: what chunk() gives may be .3 % too small, all of it alike, as if x did not have its lowest bit. That is nothing if an RMS norm comes
        next, and with weights in BFP4 the FPU has a third of the work. chunks: the format of what chunk() gives, bf16 or bfp8. BFP8 is better for
        the next product: it takes less power, and that holds the clock down when many chunks follow each other. steps:
        that of the line that step() gives. As the input of the next product BFP8 takes half of the way to all cores.
        cores: a step has so many for the blocks of the first format, if it can, and not as many as there are. Then several can have a column together,
        and each multiplies its part of the inputs. So matrices of all kinds can be in the same Ahead. The other blocks have a core for each column, or two or
        three if there are so many: a core reads a column in BF16 for longer than all else in the product takes.
        padding: the fraction of extra columns that the first format may take to do so."""
        blocks = blocks if isinstance(blocks, list) else [blocks]
        rows = [[Block(b) if isinstance(b, str) else b for b in row] for row in (blocks if isinstance(blocks[0], list) else [blocks])]
        self.cards, self.n, self.act, self.deep, self.loose = cards, 1 if whole else cards.n, act, deep or whole, loose
        self.chunks, self.steps = chunks, steps
        wide = [[self._tiles_of(weights, b) for b in row] for row in rows]
        if any(w != wide[0] for w in wide) or act == 'swiglu' and (len(wide[0]) != 2 or len({*wide[0]}) != 1):
            raise ValueError(f'the matrices do not fit together: {rows} have {wide} tiles of outputs')
        if any(len({b.split == 'inputs' and self._parts_of(b) for b in row}) > 1 for row in rows):
            raise ValueError(f'matrices side by side take the same inputs, not {rows}')
        formats = list(zip(*([weights.format(b.name) for b in row] for row in rows)))
        if act == 'swiglu':                                         # two matrices for one place in the line
            if formats[0] != formats[1]:
                raise ValueError(f'the gate and the other operand have the formats {formats}')
            wide, formats = [w[:1] for w in wide], formats[:1]
        grid = 1 << 20 if whole else cards.grid.x*cards.grid.y      # so many columns as there are
        blocks, each, self.folds = list(zip(wide[0], formats)), 0, 1
        if cores and len(rows) == 1 and act != 'swiglu':
            first = [n for n, _ in takewhile(lambda x: x[1] == formats[0], blocks)]         # the columns in the first format
            each, self.folds, zeros = together(self._rows_of(weights, rows[0][0]), sum(first), cores, padding)
            blocks[len(first)-1] = first[-1]+zeros, formats[0]
        self.starts, tiles, self.each = places(blocks, grid, each)
        if each and each != self.each:
            raise ValueError(f'{rows} do not fit on the cores of a card beside {cores}')
        halves = spread(tiles, grid) if deep and act == 'swiglu' and tiles//self.each % 8 and tiles == wide[0][0] else 0
        self.columns = 2*tiles//halves if halves else self.each*operands(act)       # of weights, for a core
        self.piece = (1, 1) if whole else piece(self.columns, deep)
        self.at = {b.name: at for row in rows for b, at in zip(row, cycle(self.starts))}
        self.width = 32*tiles
        self.parts = [self._parts_of(row[0]) if row[0].split == 'inputs' else 1 for row in rows]
        self.runs, stacked = [], all(len(key) == 2 and key[0] == key[1] for key in formats)
        for key, members in groupby(range(len(formats)), lambda i: formats[i]):
            members = list(members)
            start, end = self.starts[members[0]], self.starts[members[-1]]+wide[0][members[-1]]
            own, stand, core = halves or -(-(end-start)//self.each), self.piece, start//self.each
            if each and not self.runs:
                own = cores//self.folds                             # with those that have only zeros
            places_ = [[(b, at-start) for b, at in zip(row, cycle(self.starts)) if at in {self.starts[i] for i in members}] for row in rows]
            loaded = [self._tiles(weights, row, f, own) for row, f in zip(places_, key)]
            rows_, folds = [len(tiles[0]) for tiles, _ in loaded], 1 if self.runs else self.folds
            if each and self.runs:                                  # its cores begin behind those of the run before, without the columns of zeros
                own, stand, core = end-start, piece(1, deep), sum(r.cores for r in self.runs)
                loaded = [([t[:, :own] for t in tiles], inputs) for tiles, inputs in loaded]
                # Leave a core for the root of the input, the last one for a letter to the memory (push.py), and one for each column behind these
                left = grid-2-core-sum(tiles for tiles, _ in blocks[members[-1]+1:])
                folds = next((n for n in (3, 2) if rows_[0] % (n*stand[0]) == 0 and n*own <= left), 1)
            if folds > 1:                                           # the parts of the inputs stand side by side
                own, loaded = own*folds, [([np.concatenate(np.split(t, folds), 1) for t in tiles], inputs//folds) for tiles, inputs in loaded]
            if stacked and rows_[0] % self.piece[0] == 0:
                (upper, _), (lower, inputs) = loaded                # one matrix, and one product in chunk(): faster, and rounded once
                loaded = [([np.concatenate(both) for both in zip(upper, lower)], 32*rows_[0]+inputs)]
            if deep:                                                # whole blocks for the memory, with zeros behind the rows
                high = stand[0]
                counts = [max(-(-len(tiles[0])//high), deep)*high for tiles, _ in loaded]
                loaded = [([np.pad(t, ((0, n-len(t)), (0, 0), (0, 0))) for t in tiles], 32*n) for n, (tiles, _) in zip(counts, loaded)]
            self.runs.append(Run(core, own, key, rows_, [self._put(*tiles, f, stand) for tiles, f in zip(loaded, key)], stand, start, folds))
        if (end := self.runs[-1].first+self.runs[-1].cores) > grid:
            raise ValueError(f'{rows} would take {end} cores')

    def _tiles(self, weights, row, format, cores):
        """What stands side by side in one format, for every card of this host: [rows, columns, bytes] in tiles. And how many inputs it has.
        row: (block, the tile where it begins)."""
        cards, two, mine = self.cards, operands(self.act), []
        for card in range(cards.first, cards.first+cards.per_host):
            whole = None
            for k, (b, at) in enumerate(row):
                n = self._parts_of(b)
                part = weights.part(b.name, b.split, card*n//cards.n, n)
                tiles = part.tiles.reshape(-(-part.shape[0]//32), -(-part.shape[1]//32), TILE_BYTES[format])
                if whole is None:
                    whole, inputs = np.zeros((len(tiles), cores*self.columns, tiles.shape[2]), np.uint8), part.shape[0]
                whole[:, k*(two-1)::two][:, at:at+tiles.shape[1]] = tiles
            mine.append(whole)
        return mine, inputs

    def _put(self, tiles, inputs, format, piece):
        rows, columns, _ = tiles[0].shape
        high, wide = piece
        return self.cards.tiles(tiles, (inputs, 32*columns), format, (rows if self.deep else high, wide))

    def _parts_of(self, block):
        """Into how many parts a block is cut."""
        return block.parts if block.parts and self.n > 1 else self.n

    def _rows_of(self, weights, block):
        """The inputs of a block on a card, in tiles."""
        tiles = -(-weights.shape(block.name)[0]//32)
        return -(-tiles//self._parts_of(block)) if block.split == 'inputs' else tiles

    def _tiles_of(self, weights, block):
        """The outputs that a card has of a block, in tiles."""
        tiles = -(-weights.shape(block.name)[1]//32)
        return -(-tiles//self._parts_of(block)) if block.split == 'outputs' else tiles

    def spare(self, count):
        """So many cores that step(narrow=True) leaves alone, in whole columns below its own. None if there are too few."""
        grid = self.cards.grid
        first = below(self.runs, self.each, self.width//32, grid.x)
        share = -(-count//(grid.y-first//grid.x)) if first < grid.x*grid.y else grid.x+1
        return Apart(grid.x, share, grid.x*grid.y, first) if share <= grid.x else None

    @property
    def reading(self):
        """Clocks that the memory needs for the weights of a step."""
        return sum(prod(t.shape)//1024*TILE_BYTES[f] for r in self.runs for t, f in zip(r.matrices, r.formats))//GIVEN

    def expect(self, blocks=None, later=0, beside=0):
        """The memory brings the weights of the next step() into the L1 of its cores before that, or the first `blocks` of every core, or as many as have room, while other programs have hardly
        anything to read. This is a kernel on the last core, beside a program that leaves it alone (push.ask): after so many clocks it asks for them. beside: bytes of L1 that the programs until then need. Returns
        whether it does: not if there is no room, or nobody who brings them, or two others wait for theirs. Cores behind those with the weights in the first format read theirs as always."""
        if self.pushed is not None:             # step() must consume the first request and clear its flags
            return False
        cards, run, mail, grid = self.cards, self.runs[0], self.cards.ahead and self.cards.ahead.mail, self.cards.grid
        high, columns = run.piece
        counts, sizes = [-(-r//high) for r in run.rows], [high*columns*TILE_BYTES[f] for f in run.formats]
        if not mail or self.ring or self.folds > 1 or run.first or run.cores < 16 or run.cores % 8 or columns > 8 or max(sizes) > CHUNK:
            return False
        some, left, room = [], sum(counts) if blocks is None else blocks, free(cards)-beside
        for n, size in zip(counts, sizes):
            some.append(max(0, min(n, left, room//size)))
            left, room = left-n, room-n*size
        bytes = sum(n*size for n, size in zip(some, sizes))
        if not bytes:
            return False
        # Two can wait at the same time, each with two words of the flags of its own (push.Mail)
        waiting = [m for m in cards.expected if m.pushed]
        flags = {mail.flag.buffer_address()+4*word for word in (2, 8)}-{m.pushed.flag for m in waiting}
        if not flags:
            return False
        area, flag, cards.expected = empty_table(cards, bytes//4), min(flags), (*waiting, self)
        # Those of two inputs in the same format are one tensor, those of the second one below the others. Deep ones have all blocks of a core behind each other
        of, tensors = [(t.buffer_address(), size | n << 16, prod(t.shape)//1024*TILE_BYTES[f]//run.cores if self.deep else size)
                       for t, f, size, n in zip(run.matrices, run.formats, sizes, some if len(run.matrices) > 1 else [sum(some)]) if n], run.matrices
        wide, tall = grid.x, grid.y
        across, down = next(n for n in range(0, wide*tall, tall) if n % wide == 1), next(n for n in range(0, wide*tall, wide) if n % tall == 1)
        ask(cards, [3, len(of) | wide << 4 | run.cores << 8 | across << 16 | down << 24, area.buffer_address(), flag, *(word for one in of for word in one)],
            *tensors, area, later=later, after=waiting[0].pushed.flag if waiting else 0)
        self.pushed = Pushed(area, flag, sum(some), bytes, sum(some) == sum(counts))
        return True

    def step(self, *x, ahead=True, narrow=False):
        """A line for each row of matrices. Returns a line of self.width columns. ahead: False: this is no part of a step, for which the memory brings the
        weights if there is a ring, so the cores read them themselves. narrow: spare() has something else in this program."""
        pushed, self.pushed = self.pushed, None
        return product(self.cards, x, self.parts, self.runs, self.each, self.width//32, self.act, deep=self.deep,
                       ring=self.ring.turn(self) if self.ring and ahead else None, out=self.steps, narrow=narrow, pushed=pushed)

    def beside(self, x, launch):
        """step(x), and in the same program what launch() launches, on cores that it leaves alone. None: just that"""
        if not launch:
            return self.step(x)
        with one_program(self.cards):
            y = self.step(x)
            launch()
        return y

    def chunk(self, *x):
        """The same for many rows: [1, 1, rows, inputs] in 32 x 32 tiles, interleaved in GDDR, in BF16 or BFP8, and so is what it returns."""
        tt = self.cards.tt
        free = tt.get_memory_view(self.cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank         # beside what stays there
        # Three of the four phases of the FPU are exact but for the lowest bits of BFP8 and BF16. The third one is for the lowest bit of x, which is
        # not there in BFP8, and the second one for bits that weights in BFP4 do not have.
        loose = self.loose or all(a.dtype == tt.bfloat8_b for a in x)
        phases = dict(bfp4='LoFi' if loose else FIDELITY, **{f: 'HiFi2' if loose else FIDELITY for f in ('bfp8', 'bf16')})

        if all(len(r.matrices) == 1 for r in self.runs):
            return chunk.product(self, x, phases, self.chunks, min(ROOM, free))
        # Two inputs whose matrices have different formats: two products, and one rounding behind their sum
        if self.act:
            raise ValueError(f'a chunk has no {self.act} of a sum of products in {[r.formats for r in self.runs]}')
        return tt.add(*(chunk.product(self, [x[i]], phases, 'fp32', min(ROOM, free), only=i) for i in range(2)), dtype=getattr(tt, FORMATS[self.chunks]))

    def _from_line(self, x):
        """A line as the operations of TT-NN take it: tiles of 32 x 32, interleaved in DRAM."""
        tt, p = self.cards.tt, Launch(self.cards)
        y = tt.allocate_tensor_on_device(tt.TensorSpec(x.shape, tt.bfloat16, tt.TILE_LAYOUT), self.cards.mesh)
        each, tiles = x.memory_config().shard_spec.shape[1]//32, -(-x.shape[-1]//32)
        cores = range(-(-tiles//each))
        p.buffer(0, cores, 'bf16', 1)
        p.move('nn_lines', cores, common=[x.buffer_address(), each, tiles, y.buffer_address()], rows=x.shape[-2])
        p.run(x, y)
        return y
