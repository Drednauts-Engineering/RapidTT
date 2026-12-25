"""Experts: a router chooses a few for every row, and their outputs are added up with its weights.

    router = Router(cards, weights, 'layers.0.moe', shape)
    experts = Experts(cards, weights, 'layers.0.experts', shape, shared='layers.0.shared')
    chosen = router.step(x, rows, experts)      # x: a line [1, 1, tile, hidden]
    y = experts.step(z, chosen, rows)           # z, y: lines [1, 1, tile, width]. z is x, or a projection of it

On n cards every card has 1/n of each expert: a part of the inner values, with all inputs and outputs. So each card reads and computes
the same, whatever the router chooses, and y is its part of the sum: cards.sum(y). z is the same on all cards.

The matrices, [inputs, outputs], the experts one below the other:
    moe.router          hidden to experts, and to one more output if there is a shared expert: its weight, after a sigmoid
    moe.bias            [1, experts], for a router with one
    experts.up          [experts x width, inner], or [experts x width, 2 x inner] with the gate first and then up
    experts.down        [experts x inner, width]
    shared.up, .down    the same for the expert that all rows take, in a format of its own

`chosen`, in uint32, is on all cores at the same address. Every expert that some row takes is there once: first the shared one, then those
that several rows take, then the others, each in the order of their numbers. Those that live in the RAM of a host (nn/tiers.py) are behind all others:
    number of experts, rows of the step, and with a tiers.Homes the number of the table and how many of them live in RAM, otherwise 0, 0
    for each expert: address, number, units, 0, the weight of every row in FP32: 0 for the rows that do not take it, and for empty rows

A card works on an expert in units, each `columns` columns of its inner values with their rows of `up` and of `down`, and a unit is the
work of one core. The address of an expert is its place in every bank of the GDDR, for a unit is the same number of pages in all of them.
The router takes address and units from `places`, uint32 [experts (+ shared), 2] in one page of the GDDR, whenever it runs: whoever moves
experts, or gives a card more of them than others, writes there. Not all experts need as many units (weights.Live). A chunk leaves out those with
0 units. Behind them stands [c, n]: this card computes the shared expert of a chunk for part c of n of the rows.
"""
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import os
from ctypes import c_int64, c_uint32, c_void_p
from dataclasses import dataclass, replace
from math import gcd, lcm
from weakref import WeakKeyDictionary

import numpy as np

from ..ops import backend
from .cards import FORMATS
from .dense import GIVEN
from .launch import Apart, Launch, together
from .push import CHUNK, LETTER, facts
from .rows import line
from .weights import TILE_BYTES, tiles_of, unpack
from .wire import Wire

TILE = 32
PAGE = 8                            # tiles
BANKS = 8
AHEAD = 3                           # units that a core has room for: the one that it works on, and those that are read meanwhile
LEAST = 5                           # rows of a step for which a router looks ahead: one person with drafts has hardly an expert to wait for
SLOW = 280                          # bytes of a router and what is beside it in a clock: a few cores read them (early.py)
# What the buffers of a program can have of the L1 of a core, in bytes: they begin at 112,576, behind the kernels, and leave the last 192 KB
# to the tables and lines that stay there between the programs.
ROOM = 1572864-192*1024-112576
UNIT = 192*576                      # bytes of a unit of an expert with two matrices in mxfp4
# format -> how the compute kernel multiplies with it (Kind in kernels/nn_experts_compute.cpp), and as what the FPU reads its tiles
KINDS = dict(bfp4=(2, 'bfloat4_b'), bfp8=(0, 'bfloat8_b'), mxfp4=(1, 'bfloat4_b'))
# relu makes nearly nine of ten inner values of an expert of Mistral 5 zero, for every row other ones, and their rows of `down` add nothing. So a step reads only the others:
# rows_apart() says how the experts stand then. False: whole tiles of `down`, as everywhere else
SPARSE = True
# By the format of `up`: of the inner values of a unit those that are not 0 most often, if a card has only their rows and the others stay in the RAM of the host (tools/convert/often.py). Half of them
# are seven of ten that a step needs. In 4 bits steps of eight people take 1 to 4 % longer with 3/8 or 5/8 (computed, Mistral 5 Flash). In 2 bits hardly anybody has to come, and what the cores wait
# for are the rows in the RAM: with 3/4 they take 4 % less, and with two rows each 8 % (computed from a measurement)
KEPT = dict(mxfp4=(1, 2), bfp2_t=(3, 4))
DEPTH, SLOTS = 3, 2                 # in a chunk: the blocks of a router's matrix, and the experts' weights, that a core has room for
# What a core has room for while it adds up (kernels/nn_experts_sum.hpp), and how many reads one of its movers has under way: with more of them all wait
# for each other, and it takes longer
PAGES_IN, PAGES_OUT, RUNS, RUN_TILES, READS = 2, 3, 8, 24, 2
WORKERS = 109                       # cores for the rows of a chunk at most: the last one sends the matrix of the router, and lists the experts
# Of all cards together: so many cores choose the experts of a chunk while the cards exchange x. That takes them as long, whatever the number of
# rows: 50 us where 1,024 rows go over a link, which takes 52
FEW = 64
TABLES = WeakKeyDictionary()        # cards -> what a chunk has between its programs: all layers use the same
MEMORY = WeakKeyDictionary()        # cards -> {(what, bytes of a page): the pages for that}
WIRES = WeakKeyDictionary()         # cards -> {rows of the grid: the Wire that takes only these}


class Parts(namedtuple('Parts', 'memory first own each tile')):
    """The input of the experts of a step, of which each card has made `own` tiles, the c-th card the c-th of them. They are not on the cores of a line, but behind the line of the streams: on
    those from `first` on, `each` on a core, as there. Tile i of card c is on core first+i//each, c x each+i % each tiles behind the address of `memory`. With the next sum over the
    cards every card gets those of the others (Streams.pass_on: beside). tile: its rows."""
    @staticmethod
    def fit(cards, tiles, streams):
        """Whether so many tiles can be divided like this, behind the line of these Streams"""
        own, more = divmod(tiles, cards.n)
        return cards.n > 1 and not more and own % streams.each == 0 and streams.cores+own//streams.each <= cards.grid.x*cards.grid.y

    @staticmethod
    def of(cards, tiles, streams, tile):
        """The memory for them"""
        return Parts(empty_table(cards, cards.n*streams.each*tile*16), streams.cores, tiles//cards.n, streams.each, tile)

    def constants(self):
        """Of the kernels that write or read it"""
        return dict(parts_first=self.first, parts_own=self.own, parts_each=self.each)


class Tables:
    """The pairs of a row and an expert in a chunk (kernels/nn_experts_table.hpp), and memory for what the experts give for them. Only one chunk computes
    at a time. So chunks of all sizes have the same memory, of which a smaller one needs the first pages: the tables of the largest are made first."""
    part = None                     # rows of a part of the chunk that is being computed: pairs() knows
    room = None                     # and the Room of the program for them: compute() knows

    def __init__(self, cards, rows, shape):
        self.cards, self.count, self.kept = cards, rows*(shape.chosen+shape.shared), {}
        self.pages = self.count//TILE+shape.experts                             # of pairs at most
        self.blocks = blocks(cards)
        self.pairs, self.lines = self._memory('pairs', self.pages, 8*TILE, near=True), self._memory('lines', rows, 64, near=True)
        self.entries = entries(shape, self.blocks)
        self.list = self._memory('list', self.blocks, -(-32*(self.entries+1)//64)*64, near=True)
        self.counts = self._memory('counts', 1, -(-(shape.experts+shape.shared)//4)*64)
        # Cores for the router beside the exchange of x
        tiles = rows//cards.n//TILE
        self.few = next(n for n in range(min(tiles, FEW//cards.n), 0, -1) if tiles % n == 0)
        self.top, self.wire = narrow(cards, self.few) if cards.wired and tiles <= 8*self.few else (0, None)

    def far(self, count, bytes):
        """So many pages in the GDDR. All layers use the same."""
        if (count, bytes) not in self.kept:             # a recorded program writes there: it stays, also if somebody needs more later
            self.kept[count, bytes] = self._memory('far', count, bytes)
        return self.kept[count, bytes]

    def _memory(self, what, count, bytes, near=False):
        have = MEMORY.setdefault(self.cards, {})
        if (what, bytes) not in have or have[what, bytes].buffer_num_pages() < count:
            have[what, bytes] = pages(self.cards, count, bytes, near)
        return have[what, bytes]


def narrow(cards, count):
    """A Wire that leaves the last rows of the grid to `count` cores and one more, spread() over them. (Its rows, itself), or (0, None)"""
    wide, high = cards.grid.x, cards.grid.y
    top = next((top for top in range(high-2, 1, -1) if wide*(high-top) > count and gcd(high-top, wide) == 1), 0)
    have = WIRES.setdefault(cards, {})
    if top not in have:
        have[top] = Wire(cards, top) if top else None
    return top, have[top]


def tables(cards, rows, shape):
    """For chunks with so many rows in all of their parts. A graph calls it before it records anything, for this takes memory."""
    have, key = TABLES.setdefault(cards, {}), (rows, shape.experts, shape.chosen, shape.shared, shape.io)
    if key not in have:
        have[key] = Tables(cards, rows, shape)
    return have[key]


@dataclass(frozen=True)
class Shape:
    hidden: int                     # what the router reads
    experts: int
    chosen: int                     # per row
    inner: int
    width: int = 0                  # of the input and output of an expert; 0: hidden
    gated: bool = True              # three matrices, silu(gate) * up, or two
    activation: str = 'silu'        # or 'relu2': relu(16 tanh(x/16))^2
    score: str = 'softmax'          # of the router, or 'sigmoid'. The weights of the chosen experts add up to `scale`
    bias: str | None = None         # is added to the 'score' or to the 'logit', only for the choice
    scale: float = 1.0
    shared: bool = False            # one more expert that all rows take, with the sigmoid of the router's last output as its weight
    grid: int = 18                  # A step adds up multiples of 2**-grid, exactly below 2**(24-grid): a row does not see who else is there

    @property
    def io(self):
        return self.width or self.hidden

    @property
    def choice(self):
        """Bytes of what a router's chunk says of a row: weights, numbers, and the weight of the shared expert (kernels/nn_route_chunk.hpp)."""
        return -(-(4*self.chosen+(self.chosen+1)//2*4+4*self.shared)//64)*64

    @property
    def columns(self):
        """Of the inner values in a unit: so few that the weights of a unit are the same number of pages in all banks."""
        width, matrices = self.io//TILE, 2+self.gated
        return next(c for c in range(1, PAGE*BANKS+1) if width*c*matrices % (PAGE*BANKS) == 0)


class Router:
    """Chooses the experts of each row and their weights: kernels/nn_route.hpp says how the cores share the work."""
    def __init__(self, cards, weights, name, shape):
        if (shape.score, shape.bias) not in (('softmax', None), ('sigmoid', 'score'), ('sigmoid', 'logit')):
            raise ValueError(f'no kernel chooses by {shape.score} with a bias to {shape.bias}')
        matrix, inputs, outs = weights.tiles(f'{name}.router'), shape.hidden//TILE, shape.experts//TILE+shape.shared
        if weights.shape(f'{name}.router') != (shape.hidden, shape.experts+shape.shared) or inputs % PAGE or shape.experts % TILE:
            raise ValueError(f'{name}.router: not a router of {shape}')
        self.cards, self.shape, self.format = cards, shape, weights.format(f'{name}.router')
        self.matrix, self.bias = by_columns(cards, matrix), None
        if shape.bias:
            format = weights.format(f'{name}.bias')
            values = unpack(weights.tiles(f'{name}.bias').reshape(-1, TILE_BYTES[format]), format, (1, shape.experts))
            # Every row of a tile has the bias of its experts.
            tiles = tiles_of(np.broadcast_to(values, (TILE, shape.experts))).astype('<f4')
            self.bias = store(cards, [tiles.reshape(len(tiles), -1).view(np.uint8)]*cards.per_host)

    def cores(self, rows):
        """How many it needs in a step."""
        return self.shape.experts//TILE+self.shape.shared+rows.most+1

    @staticmethod
    def busy(used, rows):
        """Those of its cores that have kernels: a single row has no core for itself."""
        return [*used[:-2], *used[-2+(rows.most == 1):]]

    def step(self, x, rows, experts, apart=None, before=0, told=None, soon=False, area=None, input=None, outputs=0):
        """x: a line. experts: what has the `places`. apart: cores for this, behind the first ones, which something else has. told: Ahead.wake() of the program
        that this is a part of. Returns `chosen`. soon: this is another step(), before the real one, and x is not complete yet. Nobody computes with what it
        chooses, but of the experts that live in RAM some come (kernels/nn_route_soon.cpp). area: where the memory has brought the matrix (early.py).
        input: the line for the experts, if the cores before these make it with the same kernels, from a matrix that is there, too. outputs: of its tiles, one for each core. More
        of the cores before have nothing to do."""
        tt, cards, shape, most = self.cards.tt, self.cards, self.shape, rows.most
        inputs, columns, size = shape.hidden//TILE, shape.experts//TILE, TILE_BYTES[self.format]
        each = x.memory_config().shard_spec.shape[1]//TILE
        tile = (16 if most == 16 and not self.bias and each == 1 else rows.tile, TILE)
        words = 4+(min(most*shape.chosen, shape.experts)+shape.shared)*(4+most)
        chosen = None if soon else empty_table(cards, -(-words//16)*16)
        last = columns+shape.shared
        p = Launch(cards)
        count, places = self.cores(rows), (shape.experts+shape.shared)*8
        apart = apart or Apart.of(count, len(p.all))
        used = apart.cores[before:][:count]
        offer, choice = (-(-n*shape.chosen//4)*16 for n in (3, 2))              # bytes, as in kernels/nn_route.hpp
        letter = experts.expect(rows) if isinstance(experts, Experts) and not soon else []

        def raw(index, bytes):
            p.buffer(index, used, 'uint32', 1, page=-(-bytes//64)*64)
        # With Into, the whole rectangle including the spare sender in the corner must agree on CB0 (x).
        cast = bool(before) and not soon
        rectangle = apart.cores if cast else used
        p.buffer(0, rectangle, 'bf16', inputs, tile=tile)
        # The two movers hand over the halves of the same pages. So each has a buffer of its own, in the same memory.
        first = apart.cores[:before] if input is not None else []
        p.buffers.append(tt.CBDescriptor(inputs*size, p.cores([*first, *used]), [tt.CBFormatDescriptor(i, getattr(tt, FORMATS[self.format]), size)
                                                                                 for i in (1, 4)]))
        if area:
            p.buffers[-1].set_buffer_from_cb(tt.cb_descriptor_from_sharded_tensor(1, area))
        if first:
            p.buffer(18, first, 'bf16', 1, tile=tile)
        if self.bias:
            p.buffer(2, used, 'fp32', 1)
        raw(3, max(columns, most, 2)*offer)
        raw(5, most*(choice+4))
        p.buffer(6, used, 'fp32', 1)
        raw(7, places)
        raw(8, shape.experts*2)
        homes = getattr(experts, 'homes', None)
        if homes or letter:
            raw(9, homes.post_bytes+64 if homes else LETTER)
        p.buffer(16, used, 'fp32', 1+(shape.score == 'sigmoid'), tile=tile)
        p.buffer(17, used, 'fp32', 1)
        p.semaphore(cores=used)
        if told is None:                                # the plan of the memory does not know of a step that only looks ahead
            told = cards.ahead.wake(p, rows, self.busy(used, rows), 0, once=last*inputs*size//SLOW) if cards.ahead and not soon else []
        if cast:
            assert apart.period == cards.grid.x and tile[0] == rows.tile and rectangle[-1] not in used
            for _ in range(3):                          # 1, 2: pieces of x received on each NoC. 3: all answered on NoC 0
                p.semaphore(cores=rectangle)
            for noc, sender in enumerate((rectangle[-1], used[-1])):
                p.move('nn_column_cast', [sender], noc, common=[x.buffer_address(), *told], told=len(told)//3, side=noc, inputs=inputs,
                       each=each, bytes=64*tile[0], last=rectangle[-1], dests=len(rectangle)-1, root=used[-1], **apart.constants())
        what = dict(most=most, inputs=inputs, experts=shape.experts, chosen=shape.chosen, shared=shape.shared, all=len(p.all), told=len(told)//3,
                    page=PAGE*size, x_each=each, tall=tile[0], places=places, sigmoid=shape.score == 'sigmoid',
                    bias=bool(shape.bias), bias_logit=shape.bias == 'logit', before=before, carry=bool(homes), least=LEAST*soon,
                    **(dict(post=homes.most, aside_x=homes.x, aside_y=homes.y) if homes else {}), **apart.constants())
        tensors = [x, rows.table, area or self.matrix, self.bias, experts.places, chosen]
        common = [t.buffer_address() if t else 0 for t in tensors]+[float(shape.scale)]
        if area:                                        # the pages that have come are counted there
            common[2] = cards.ahead.mail.flag.buffer_address()+4
        makes = {}
        if first:
            makes = dict(input=len(common)+3*bool(homes), outputs=outputs, **(input.constants() if isinstance(input, Parts) else dict(input_each=input.memory_config().shard_spec.shape[1]//TILE)))
        if homes:
            common += [homes.box, experts.layer, homes.slow(experts.layer)]
        if isinstance(input, Parts):                    # the second one says which card this is
            common += [input.memory.buffer_address(), cards.exchange.area.buffer_address()]
            input = input.memory
        elif first:
            common += [input.buffer_address()]
        said, common = [*common, *letter, *told], common+told
        for noc in range(2):
            p.move('nn_route_column', [*first, *used[:last]], noc, common=common, side=noc, cast=cast, brought=bool(area), **what, **makes)
        p.compute('nn_route_compute', [*first, *used[:last]], exact=(2,) if self.bias else (), common=common, **what, **makes)
        if most > 1:
            p.move('nn_route_row', used[last:-1], common=common, **what)
        p.move('nn_route_soon' if soon else 'nn_route_root', used[-1:], common=said, **what, **(dict(push=len(said)-len(told)-len(letter)) if letter else {}))
        if not soon:
            p.compute('nn_route_share_compute', used[-1:], exact=(6,), common=common, cast=cast, **what)
        p.run(*([input] if first else []), *(t for t in tensors if t))
        return chosen

    def chunk(self, x, rows, whole=False, beside=None):
        """x: [1, 1, rows, hidden] in the GDDR, in BF16 or BFP8, or on each of n cards only its own 1/n of the rows. Returns what is chosen for
        all rows (kernels/nn_route_chunk.hpp), the pages of the cards behind each other. whole: x of all rows, and that. While the cards exchange x, for
        which they have little to compute, a few cores choose. beside: other numbers of the own rows that all cards need whole: then they exchange these,
        and return them in the place of x."""
        cards, own, there = self.cards, x.shape[2], x if beside is None else beside
        if own == rows.most:
            choices = self._choose(x)
            return (there, choices) if whole or beside is not None else choices
        if own % (TILE_BYTES['fp32']//self.shape.choice):
            raise ValueError(f'{own} rows of a card do not fill pages of {TILE_BYTES["fp32"]//self.shape.choice}')
        if not whole and beside is None:
            return cards.gather(self._choose(x), 2)
        t = tables(cards, rows.most, self.shape)
        if not t.top or not t.wire.fits(there):
            return cards.gather(there, 2), cards.gather(self._choose(x), 2)
        with together(cards):
            z, choices = t.wire.gather(there), self._choose(x, t.few, t.top)
        return z, cards.gather(choices, 2)

    def _choose(self, x, count=0, top=0):
        """For the rows of a card: by so many cores in the rows of the grid from `top` on, or by as many as it can use."""
        cards, shape, size, own = self.cards, self.shape, TILE_BYTES[self.format], x.shape[2]
        together = TILE_BYTES['fp32']//shape.choice             # rows of a page
        inputs, columns, p = shape.hidden//TILE, shape.experts//TILE, Launch(cards)
        count = count or division(own, len(p.all))
        workers, source, mine = spread(p, count, top), p.all[-1:], own//count
        there = p.all[p.wide*top:]
        laps = mine//TILE                                       # rows of tiles of a core
        format, tt = 'bfp8' if x.dtype == cards.tt.bfloat8_b else 'bf16', cards.tt
        choices = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, -(-own//together)*TILE, TILE)), tt.float32, tt.TILE_LAYOUT), cards.mesh)
        p.buffer(0, workers, format, laps*inputs)
        p.buffer(1, there, self.format, DEPTH*PAGE*PAGE)
        if self.bias:
            p.buffer(2, workers, 'fp32', columns)
        for index, bytes in (6, mine*shape.choice), (8, 64):
            p.buffer(index, workers, 'uint32', 1, page=bytes)
        logits = PAGE//laps if shape.bias else columns+shape.shared
        for index, tiles in (16, logits), (17, columns*(1+bool(shape.bias))), (18, 1), (19, 1), (20, 1):
            p.buffer(index, workers, 'fp32', laps*tiles)
        for _ in range(DEPTH+2):
            p.semaphore(cores=there)
        what = dict(rows=own, workers=count, inputs=inputs, experts=shape.experts, chosen=shape.chosen, shared=shape.shared, all=len(p.all),
                    page=PAGE*size, depth=DEPTH, sigmoid=shape.score == 'sigmoid', bias=bool(shape.bias), bias_logit=shape.bias == 'logit',
                    choice=shape.choice, tile=TILE_BYTES[format], top=top)
        tensors = [x, self.matrix, self.bias, choices]
        common = [t.buffer_address() if t else 0 for t in tensors]
        for noc in range(2):
            p.move('nn_route_chunk_io', workers, noc, common=common, side=noc, **what)
            p.move('nn_route_chunk_cast', source, noc, common=common, **what)
        p.compute('nn_route_chunk_compute', workers, exact=(2, 16, 18), full=True, fidelity='HiFi2' if format == 'bfp8' else 'HiFi3',
                  common=[float(shape.scale)], **what)
        p.run(*(t for t in tensors if t))
        return choices


def division(rows, all):
    """How many cores have the rows of a chunk, all of them equally many: 32, or as few times 32 as it takes."""
    tiles, most = rows//TILE, min(WORKERS, all-1)
    return tiles//next(n for n in range(1, tiles+1) if tiles % n == 0 and tiles//n <= most)


def spread(p, count, top=0):
    """The first cores of a work that takes only some of them, in all columns of the grid and in all rows from `top` on: kernels/nn_experts_spread.hpp."""
    high = len(p.all)//p.wide-top
    return [p.wide*(top+i % high)+i % p.wide for i in range(count)]


def units(up, down, shape, part=0, parts=1):
    """The tiles of the experts in the order in which the cores multiply with them, [experts, units, tiles, bytes]: of a unit the rows of
    up, gate and up in turn for each column, then the rows of down, for one eighth of the outputs after the other: in a chunk a core computes one of
    these. The eight pages of a round go to the banks in turns: page p of unit u to bank (p+u)%8. up, down: [rows, columns, bytes] of tiles, as they
    are stored. part: of the inner values, one of `parts`."""
    inner, width, columns, size = shape.inner//TILE, shape.io//TILE, shape.columns, down.shape[-1]
    if up.shape[-1] < size:            # only this temporary, so rows_apart can take the same tiles with or without slots
        up = np.pad(up, ((0, 0), (0, 0), (0, size-up.shape[-1])))
    each = inner//parts
    if inner % parts or each % columns:
        raise ValueError(f'{inner} columns of inner values do not divide into {parts} parts of units of {columns}')
    mine = slice(part*each, (part+1)*each)
    up = up.reshape(-1, width, 1+shape.gated, inner, size)[:, :, :, mine]
    n, count = len(up), each//columns
    up = up.reshape(n, width, -1, count, columns, size).transpose(0, 3, 1, 4, 2, 5).reshape(n, count, -1, size)
    down = down.reshape(n, inner, width, size)[:, mine].reshape(n, count, columns, 8, -1, size).transpose(0, 1, 3, 2, 4, 5).reshape(n, count, -1, size)
    pages = np.concatenate([up, down], 2).reshape(n, count, -1, BANKS, PAGE*size)
    for u in range(count):
        pages[:, u] = np.roll(pages[:, u], u, 2)
    return pages.reshape(n, count, -1, size)


def fewer_units(up, down, shape, slots, rounded=None):
    """units() of an expert in mxfp4 without the inner values that do nothing: [units, tiles, bytes]. up, down: its tiles, [width, inner, bytes] and [inner, width,
    bytes]. slots: which inner value stands where, 0xffff: nobody (weights.Live). Some values of `down` have another exponent then (native/live.cpp). rounded: np.zeros(2),
    or None. It gets how many of them are not what they were, and the error, both as a part of all."""
    up, down, slots = map(np.ascontiguousarray, (up, down, slots))
    width, columns = down.shape[1], shape.columns
    out = np.empty((len(slots)//(columns*TILE), 2*columns*width, TILE_BYTES['mxfp4']), np.uint8)
    f = backend().rapid_nn_units
    f.argtypes = c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p, c_int64, c_void_p, c_void_p, c_uint32
    if (up.shape[:2] != (width, len(down)) or down.shape[2] != out.shape[2] or slots.dtype != np.uint16 or
            f(up.ctypes.data, down.ctypes.data, width, len(down)*TILE, columns, slots.ctypes.data, len(out), out.ctypes.data,
              None if rounded is None else rounded.ctypes.data, up.shape[2])):
        raise ValueError(f'an expert of {up.shape} and {down.shape} has no units with {len(slots)} inner values')
    return out


def sparse(shape, formats):
    """Whether a step reads only the rows of `down` that it needs, of experts in these formats"""
    return SPARSE and shape.activation == 'relu2' and set(formats) == {'mxfp4'} and shape.io in (768, 1536)


def rows_apart(pages, shape, often=None, up_bytes=576):
    """An expert with `down` in mxfp4, so that a step can read single rows of it, one for each inner value. Page p is in bank p%8 as before.
    In every bank stand first, for each of his units, 12 tiles of `up` of `up_bytes` each and 768 bytes of the exponents of `down`, and then for each unit 6,144 bytes of rows. A row has 4 bits for each
    output. Which ones stand together kernels/nn_experts.hpp says, and native/live.cpp does it. often: of weights.Often, for every unit the bits of the inner values that are not 0 most often,
    as many of each: their rows come first, for all units, and then those of the others: a card can have the first part of an expert alone."""
    tiles, width = np.ascontiguousarray(pages).reshape(-1), shape.io//TILE
    f, count = backend().rapid_nn_rows_apart, tiles.nbytes//UNIT
    out = np.empty((count*24, PAGE*(up_bytes+576)//2), np.uint8)
    f.argtypes = c_void_p, c_int64, c_int64, c_void_p, c_int64, c_void_p, c_uint32
    marks = None if often is None else np.ascontiguousarray(often, np.uint8)
    if (tiles.nbytes % UNIT or marks is not None and marks.shape != (count, shape.columns*TILE//8) or
            f(tiles.ctypes.data, width, count, None if marks is None else marks.ctypes.data, 0 if marks is None else int(np.unpackbits(marks[0]).sum()), out.ctypes.data, up_bytes)):
        raise ValueError(f'{tiles.nbytes} bytes are not an expert of {shape} in mxfp4')
    return out if up_bytes != 576 else out.reshape(pages.shape)


def kept(shape, up='mxfp4'):
    """Rows of a unit that come first if `up` has this format: for whoever makes a weights.Often, which says itself how many it has"""
    some, of = KEPT[up]
    return shape.columns*TILE*some//of


def near(shape, up_bytes, rows):
    """Bytes of a unit in a bank with so many rows, without those behind these"""
    return 12*up_bytes+768+rows//BANKS*shape.io//2


class Load:
    """The weights of the experts of a layer, or of the one that all rows take, for whoever keeps them on the cards."""
    def __init__(self, weights, name, count, shape):
        self.weights, self.name, self.count, self.shape = weights, name, count, shape
        up, self.format = (weights.format(f'{name}.{m}') for m in ('up', 'down'))
        self.sparse = sparse(shape, [self.format])
        if self.format not in KINDS or up != self.format and not (up == 'bfp2_t' and self.sparse and not (shape.gated or shape.shared)):
            raise ValueError(f'{name}: up and down in {up} and {self.format}')
        self.up = TILE_BYTES[up]
        self.pages = shape.io//TILE*shape.columns*(2+shape.gated)//PAGE     # of a unit
        self.bytes = PAGE*(self.up+TILE_BYTES[self.format])//2             # of a page

    def units(self, parts):
        """Of an expert on a card that has one of so many parts of its inner values."""
        return self.shape.inner//TILE//self.shape.columns//parts

    def __call__(self, which, part, parts, plain=False):
        """That part of the experts `which`, one page of 8 tiles after the other: [experts, pages, bytes]. plain: as each() says."""
        tiles = np.empty((len(which), self.units(parts)*self.pages, self.bytes), np.uint8)
        self.each(which, part, parts, tiles.__setitem__, plain=plain)
        return tiles

    def each(self, which, part, parts, give, live=None, often=None, plain=False):
        """give(i, its pages [pages, bytes]) for the i-th of them, from several threads. live: weights.Live: without the inner values that do nothing. Then some have
        fewer units. often: weights.Often, if rows_apart() shall put the rows that are needed most often first. plain: whole tiles of `down`, for no step reads these."""
        weights, count = self.weights, self.count
        within, of = weights.inner(part, parts)         # of the inner values in this set: it can be made for some of the cards only
        shape = replace(self.shape, inner=self.shape.inner*of//parts)
        shapes = (count*shape.io, shape.inner*(1+shape.gated)), (count*shape.inner, shape.io)
        if (weights.shape(f'{self.name}.up'), weights.shape(f'{self.name}.down')) != shapes:
            raise ValueError(f'{self.name}: not the experts of {self.shape}')
        up, down = (x.reshape(count, -1, *x.shape[1:]) for x in (weights.tiles(f'{self.name}.{m}') for m in ('up', 'down')))
        slots, mine = live.slots(self.name, part) if live else {}, shape.inner//TILE//of
        marks = often.marks(self.name, part) if often else {}
        mine = slice(within*mine, (within+1)*mine)

        def one(i):
            e = which[i]
            pages = fewer_units(up[e][:, mine], down[e][mine], shape, slots[e]) if e in slots else units(up[e], down[e], shape, within, of)
            if self.sparse and (not plain or self.up == 320):
                pages = rows_apart(pages, self.shape, marks.get(e), self.up)
            give(i, pages.reshape(-1, self.bytes))
        with ThreadPoolExecutor() as pool:              # NumPy, the library and the disk work without the lock of Python
            list(pool.map(one, range(len(which))))


@dataclass(frozen=True)
class Held:
    """The weights of the experts of a layer on the cards"""
    places: object                  # a tensor: where they are, see above
    stores: list                    # the tensors that have them
    units: int                      # of an expert that is on a card. Some can have fewer (tiers.py)
    cards: int = 1                  # of a Whole, which divides the experts among so many, and how many of them are on two cards
    twice: int = 0


class Experts:
    behind = None                   # the last product before a step of these, a Matrix: expect()

    def __init__(self, cards, weights, name, shape, shared=None, homes=None, whole=None):
        """homes: for experts that do not all fit on the cards, a tiers.Homes. whole: a Whole, for chunks on several cards that have room for the
        experts twice."""
        if (shape.gated, shape.activation) not in ((True, 'silu'), (False, 'relu2')):
            raise ValueError(f'no kernel computes {"three" if shape.gated else "two"} matrices with {shape.activation}')
        if bool(shared) != shape.shared:
            raise ValueError('a shared expert has weights, and its weight is an output of the router')
        self.cards, self.shape, self.area = cards, shape, None      # area: where the weights of the step come to, from expect() to step()
        some = [(name, shape.experts), *([(shared, 1)] if shared else [])]
        loads = [Load(weights, key, count, shape) for key, count in some]
        # In L1 down uses the space of up. Reserve for it even if up is smaller in the GDDR.
        self.formats, self.up = [load.format for load in loads], loads[0].up
        self.sparse = sparse(shape, self.formats)

        def hold(which, of_shared, part):
            """Weights in the GDDR as `which` wants to have them. part: [cards, 2], for the end of `places`."""
            held, places = zip(*(keeper.keep(load) for keeper, load in zip((which, of_shared), loads)))
            table = np.concatenate([*places, np.asarray(part)[:, None]], 1).astype('<u4')
            return Held(cards.put(table.reshape(cards.n, 1, 1, -1), cards.tt.uint32, split=0, layout=cards.tt.ROW_MAJOR_LAYOUT),
                        [t for t in held if t is not None], loads[0].units(which.parts))
        held = hold(homes or Everywhere(cards), Everywhere(cards), [[0, 1]]*cards.n)
        self.places, self.stores, self.units = held.places, held.stores, held.units
        self.of_chunk, self.hold, self.homes = held, hold, homes
        if whole:
            self.divide(whole)
        self.layer = len(homes.away)-1 if homes else None       # its number there
        if homes:
            homes.places.append(self.places)
            weights.forget(name+'.up')                          # it takes most of the RAM

    @property
    def halves(self):
        """Whether a chunk multiplies with up in one program and with down in a second one: chunk()"""
        return self.of_chunk.units*self.shape.columns <= self.shape.io//TILE and 'mxfp4' not in self.formats

    def divide(self, whole):
        """From now on chunks take the experts as a Whole has them, which gets its memory here."""
        self.of_chunk = replace(self.hold(whole, whole, [[whole.card+c, whole.n] for c in range(self.cards.n)]), cards=whole.n, twice=whole.twice)

    @property
    def kind(self):
        return self.shape, self.formats, self.up, self.units, bool(self.homes)

    def facts(self):
        """What the senders in the memory have to know, to bring the first weights of a step (push.py). Nothing, if they cannot. Without homes the router asks for them, with homes
        post(), and only for those that have come."""
        cards, shape, unit = self.cards, self.shape, self._unit()
        if shape.shared or (not self.homes and 16*self.units < 110) or cards.grid.x*cards.grid.y != 110 or unit//BANKS > CHUNK:       # 16 of them fit into a letter
            return ()
        cores = spread(Launch(cards), 110)
        if self.sparse:
            # Read each bank's part of up with the exponents behind it, in one piece. Write those separately in L1.
            sizes = facts(cards, cores, 12*self.up, 1)
            sizes[1] |= 768 << 16                       # 64 bytes per tile of down
            return sizes
        page = PAGE*TILE_BYTES[self.formats[0]]
        return facts(cards, cores, page, unit//(BANKS*page))

    @property
    def brought(self):
        """The us that the memory takes to bring a unit to every core, or 0 if it cannot"""
        if not self.cards.push or not (what := self.facts()):
            return 0.
        page, deep = what[:2]
        return self.cards.grid.x*self.cards.grid.y*BANKS*((deep & 0xffff)*page+(deep >> 16))/(GIVEN*1350)

    def _unit(self):
        """Bytes of a unit"""
        return self.shape.io//TILE*self.shape.columns*(2+self.shape.gated)*TILE_BYTES[self.formats[0]]

    def asks(self, rows):
        """Whether it pays that the memory brings weights for a step of so many rows before their programs. Not if one row takes a second unit on just some of the cores: these
        read it alone, later than all cores together would have (a card of two, a layer of Nano: 126 us, and 119 without. With eight rows 378, and 394 without)."""
        return rows > 1 or self.shape.chosen*self.units <= self.cards.grid.x*self.cards.grid.y

    def _to(self):
        # Align the end of up, so the exponents behind it always land at the same address.
        return self.area.buffer_address()+(96*(576-self.up) if self.sparse else 0)

    def expect(self, rows):
        """The memory brings the first unit of every core as soon as the router of this step has chosen, while the programs before step() run, if it can. Takes the room for
        the weights of the step, and returns what the root of the router tells the memory, or nothing."""
        if self.homes or not self.asks(rows.most) or not (mail := self._reserve(rows)):
            return []
        return [self._to(), mail.flag.buffer_address(), 1+16*self.cards.ahead.needed(self.behind), mail.address, *mail.senders]

    def post(self, chosen, rows):
        """With homes: the last core asks after the first product of the mixer, when more weights may be there (nn_push_post.cpp)."""
        if not (mail := self._reserve(rows)):
            return
        p, late = Launch(self.cards), self.homes.late
        p.buffer(31, p.all[-1:], 'uint32', 1, page=-(-LETTER//64)*64)
        common = [chosen.buffer_address(), late.buffer_address(), self._to(), mail.flag.buffer_address()]
        p.move('nn_push_post', p.all[-1:], common=[*common, mail.address, *mail.senders], all=len(p.all), most=rows.most)
        p.run(chosen, late, mail.flag, self.area)

    def _reserve(self, rows):
        cards, mail = self.cards, self.cards.ahead and self.cards.ahead.mail
        if not mail or mail.kind != self.kind:
            return None
        each = line(cards, self.shape.io, rows.tile).shard_spec.shape[1]//TILE
        try:
            bytes = room(self.shape, self.formats, rows.most, each, cards.grid.x*cards.grid.y, free(cards), up=self.up)[-1][0]
        except ValueError:                              # not yet, between lines that will be gone: then the cores read all
            return None
        # With the draft head in L1, three units overlap the router beside `up` on Flash or the recurrence on two cards of Nano: that needs 265 KB, and three leave 216 (without images all experts
        # are in GDDR there: such an engine did not start). Keep two: the one coming and the one the core reads. Larger steps have no head beside them, and the heap of sums needs the whole buffer.
        if rows.most <= 8 and (self.homes or cards.n == 2):
            bytes = 2*self._unit()
        self.area = empty_table(cards, bytes//4)
        return mail

    def others(self, rows):
        """Bytes of L1 that a step needs beside the first weights, for who wants to have something there until then. 32 KB are for the lines that it leaves there."""
        cards = self.cards
        each = line(cards, self.shape.io, rows.tile).shard_spec.shape[1]//TILE
        buffers = room(self.shape, self.formats, rows.most, each, cards.grid.x*cards.grid.y, up=self.up)
        # On one card nobody has asked for the first weights: the last buffer still needs its room.
        return sum(bytes for bytes, _ in (buffers[:-1] if self.area else buffers))+(32 << 10)

    def route(self, x, router, rows):
        """A step whose router and experts read the same line. Returns this card's part of the sum."""
        # Only with Everywhere (no variable units or late addresses) can both movers derive the addresses from the expert numbers.
        # The two inputs must be the same line, one tile on each core. See nn_experts_choose.hpp for the 16 + 9 + 64 cores and root.
        s = self.shape
        if (not self.homes and s.shared and router.bias is None and s.score == 'softmax' and router.format == 'bf16' and s.hidden == s.io == 2048 and
                s.experts == 256 and s.chosen == 8 and s.gated and 'mxfp4' not in self.formats and self.units <= 16 and rows.most in (1, 8, 16, 32) and
                self.cards.grid.x*self.cards.grid.y > 89 and x.memory_config().shard_spec.shape[1] == TILE):
            words = 4+(1+rows.most*s.chosen)*(4+rows.most)
            chosen = empty_table(self.cards, -(-words//16)*16)
            return self.step(x, chosen, rows, router)
        return self.step(x, router.step(x, rows, self), rows)

    def step(self, z, chosen, rows, router=None):
        """z: a line, or Parts that have come from all cards. Returns a line, this card's part of the sum. If experts go from card to card it has FP32, for rounding must not depend on who is where."""
        tt, cards, shape = self.cards.tt, self.cards, self.shape
        width, columns = shape.io//TILE, shape.columns
        y = empty_line(cards, shape.io, rows.tile, 'fp32' if self.homes and self.homes.seats else 'bf16')
        each = y.memory_config().shard_spec.shape[1]//TILE
        p, area, self.area = Launch(cards), self.area, None
        there = area.memory_config().shard_spec.shape[1]*4 if area else 0       # bytes for the weights, where the memory has brought the first: the last buffer
        marks = self.homes.marks[self.layer] if self.sparse and self.homes and self.homes.often else None      # which rows of `down` come first: the others can be in the RAM
        size = 2*AHEAD*64 if marks else 0
        buffers = room(shape, self.formats, rows.most, each, len(p.all), free(cards)+there-size, router is not None, self.up)
        if area:
            buffers[-1] = there, buffers[-1][1]
        if self.sparse:
            # Each mover needs one more counter to say when the rows of down are there. They have no data of their own.
            hidden = next(views for _, views in buffers if views[0][0] == 3)
            hidden.extend((i, 'uint32', 64, TILE) for i in (2, 5))
        for bytes, views in buffers:
            p.buffers.append(tt.CBDescriptor(bytes, p.cores(p.all), [
                tt.CBFormatDescriptor(i, getattr(tt, FORMATS.get(format, format)), size, tt.TileDescriptor(tile, TILE))
                for i, format, size, tile in views]))
        if area:
            p.buffers[-1].set_buffer_from_cb(tt.cb_descriptor_from_sharded_tensor(1, area))
        if marks:
            p.buffer(20, p.all, 'uint32', 1, page=size)
        p.shard(17, y)
        ways = adders(shape, rows.most, each, len(p.all))
        for _ in range(8 if router else 4+(ways > 1)):
            p.semaphore()
        if ways > 1:
            p.buffer(21, p.all, 'uint32', 1, page=64)
        size, told = {views[0][0]: bytes for bytes, views in buffers}, cards.ahead.give() if cards.ahead else []
        pages, kinds = [PAGE*TILE_BYTES[f] for f in self.formats], [KINDS[f][0] for f in self.formats]
        what = dict(most=rows.most, all=len(p.all), width=width, columns=columns, gated=shape.gated, experts=shape.experts, each=each,
                    page=pages[0], shared_page=pages[-1], ring=size[1]//(BANKS*pages[0]), shared_ring=size.get(2, 0)//(BANKS*pages[-1]),
                    kind=kinds[0], shared_kind=kinds[-1], tall=size[0]//(width*TILE*2), overlay=6 not in size and 15 not in size,
                    carry=bool(self.homes), grid=shape.grid, told=len(told)//3, ways=ways)
        if self.sparse:
            what.update(sparse=True, up_tile=self.up, kept=self.homes.often.kept if marks else 32*columns, often=marks.buffer_aligned_page_size() if marks else 0, area=bool(area),
                        simulated='RAPIDTT_SIMULATED' in os.environ)
        late = [self.homes.late] if self.homes else []
        if area:                                        # and the reads on NoC 0 take a part of the others: the memory has less time for those on NoC 1
            late.append(cards.ahead.mail.flag)
            what.update(pushed=True, split=128)
        if marks:
            late.append(marks)
        if router:
            # Bytes of each page that NoC 0 takes over from NoC 1: let both halves of the last weights come at the same time.
            what.update(fused=True, units=self.units, split=256 if rows.most == 1 else 128, inputs=width, chosen=shape.chosen,
                        shared=True, sigmoid=False, bias_logit=False)
            late = [router.matrix, rows.table]
        if isinstance(z, Parts):
            what.update(z.constants())
            z = z.memory
        common = [t.buffer_address() for t in (chosen, z, *late)]
        if router:
            common.extend([float(shape.scale), *(t.buffer_address() for t in self.stores)])
        common.extend(told)
        for noc in range(2):
            p.move('nn_experts_io', p.all, noc, common=common, side=noc, **what)
        p.compute('nn_experts_compute', p.all, common=common, full=True, exact=(6, 12) if router else (6,), **what)
        p.run(z, chosen, *late, *self.stores, *([area] if area else []), y)
        return y

    def pairs(self, choices, rows):
        """The first part of a chunk: the pairs of the rows with the experts that this card has. It can run as soon as the router has chosen, for
        whoever wants to know what the experts will have to do, and those that live in RAM begin to come. choices, rows: what the router has chosen for
        each part of the chunk, and its Rows. Returns the Tables, for compute()."""
        cards, shape, whole, p = self.cards, self.shape, len(rows)*rows[0].most, Launch(self.cards)
        t, count, homes = tables(cards, whole, shape), division(whole, len(p.all)), getattr(self, 'homes', None)
        t.part = rows[0].most
        workers, planner, mine = spread(p, count), p.all[-1:], whole//count
        out = max(mine*(16*shape.chosen+64+8), 32*(t.entries+2)+16*(shape.experts+shape.shared)+3*64)
        for index, bytes in ((0, mine*shape.choice), (1, (count+2)*shape.experts+80), (2, 8*(shape.experts+shape.shared+1)+64),
                             (3, 16*shape.experts), (4, out)):
            p.buffer(index, [*workers, *planner], 'uint32', 1, page=-(-bytes//64)*64)
        for _ in range(4):
            p.semaphore(cores=[*workers, *planner])
        # The rows of a part that a card has chosen for: cards.gather() of the router has put the pages of each of them behind the others
        own = t.part if choices[0].buffer_num_pages() == -(-t.part//(TILE_BYTES['fp32']//shape.choice)) else t.part//cards.n
        what = dict(rows=whole, part=t.part, own=own, workers=count, experts=shape.experts, chosen=shape.chosen, shared=shape.shared, all=len(p.all),
                    choice=shape.choice, cards=self.of_chunk.cards, twice=self.of_chunk.twice)
        tensors = [rows[-1].table, self.of_chunk.places, t.pairs, t.lines, t.list, t.counts]
        common = [*(a.buffer_address() for a in tensors), *((homes.box, self.layer, homes.late.buffer_address(), homes.stage.buffer_address()) if homes else [0]*4),
                  *(a.buffer_address() for a in choices)]
        tensors = [*choices, *((homes.late, homes.stage) if homes else ()), *tensors]
        carry = dict(carry=1, post=homes.most, aside_x=homes.x, aside_y=homes.y) if homes else dict(carry=0)
        for noc in range(2):
            p.move('nn_experts_table_io', workers, noc, common=common, side=noc, **what)
            p.move('nn_experts_table_plan', planner, noc, common=common, side=noc, **what, **carry)
        p.compute('nn_experts_table_compute', workers, plans=False, **what)
        p.compute('nn_experts_table_compute', planner, plans=True, **what)
        p.run(*tensors)
        return t

    def chunk(self, z, choices, rows, out='bf16'):
        """For a chunk of one part. z: [1, 1, rows, width] in the GDDR, in BF16 or BFP8. choices: what the router's chunk() returns, or what pairs() has made
        of that. Returns this card's part of the sum, in `out`: bf16 or bfp8.

        What the experts give for the pairs is far more than y. Where the inner values h are no more than y they stay in L1 between two
        programs, up and down, and the second one adds up there as well: the GDDR has only the weights, x and y. Otherwise one program does
        both, its results go through the GDDR, and another one adds them up."""
        t = tables(self.cards, rows.most, self.shape)
        if not self.halves:
            self.compute([z], choices if isinstance(choices, Tables) else self.pairs([choices], [rows]))
            return self.gather(t, 0, out)
        # Before x: L1 is given from its end, and x goes first
        h, near = self._between(t, rows, out)
        x = self._begin(z, choices, rows)
        self._give([x], t, h, near)
        del x
        return self._sum(h, near, t, rows, out)

    def compute(self, z, t):
        """What the experts give for the pairs of a chunk, for gather(). z: for each of its parts [1, 1, rows, width] in the GDDR. All parts together take
        little longer than one, for the weights are read once. t: what pairs() has made."""
        tt = self.cards.tt
        x = [tt.to_layout(a, tt.ROW_MAJOR_LAYOUT, memory_config=tt.L1_MEMORY_CONFIG) for a in z]
        t.room = self._chunk(t, free(self.cards))        # beside x of all parts
        self._give(x, t, [self._results(t)])
        for a in x:                                             # Python would keep them for a while, and the L1 is full
            tt.deallocate(a)

    def make_room(self, rows):
        """The tables for chunks of so many rows, and memory for what compute() makes, before something else takes all that is left. First for the largest."""
        t = tables(self.cards, rows, self.shape)
        if not self.halves:
            results = t.far(t.count*self._chunk(t, ROOM).slices, 2*self.shape.io)
            if self.homes and not self.homes.results:
                self.homes.results = results

    def _marks(self):
        """Which rows of each unit come first. A Whole keeps tiles of down, even if a step reads only some rows."""
        if self.sparse and self.of_chunk.places is self.places and self.homes and self.homes.often:
            return self.homes.marks[self.layer]

    def _chunk(self, t, limit):
        """When steps and chunks read the same weights, the cores make tiles of down from its rows (nn_experts_chunk_tiles.hpp)."""
        apart = self.sparse and (self.up == 320 or self.of_chunk.places is self.places)
        extra = UNIT//2+2*(8*576+64) if apart else 0     # rows and exponents, eight tiles and flags for each mover
        if (marks := self._marks()) is not None:
            extra += 2*(64+marks.buffer_aligned_page_size())    # RAM address and marks of this expert, for each mover
        room = chunk_room(self.shape, self.formats, self.of_chunk.units, t.blocks, limit=limit-extra)
        if extra:
            raw = extra-2*8*576
            room.buffers.append((raw, [(13, 'uint32', raw)]))
            room.buffers.extend((8*576, [(cb, 'uint32', 8*576)]) for cb in (14, 15))
        return room

    def _results(self, t):
        """Memory for a row for each pair and slice of its expert."""
        return t.far(t.count*self._room(t).slices, 2*self.shape.io)

    def _room(self, t, down=True):
        return t.room if down else chunk_room(self.shape, self.formats, self.of_chunk.units, t.blocks, False)

    def _begin(self, z, choices, rows):
        """The tables, if pairs() has not made them yet, and z in rows of BF16 in the L1 of all cores. The cores that the tables leave over make
        the rows meanwhile."""
        cards, tt, shape, p = self.cards, self.cards.tt, self.shape, Launch(self.cards)
        first, made = division(rows.most, len(p.all)), isinstance(choices, Tables)
        cores = spread(p, len(p.all)-1)[first:]
        if made or len(cores) < 24:
            if not made:
                self.pairs([choices], [rows])
            return tt.to_layout(z, tt.ROW_MAJOR_LAYOUT, memory_config=tt.L1_MEMORY_CONFIG)
        x, width, format = pages(cards, rows.most, 2*shape.io, near=True), shape.io//TILE, 'bfp8' if z.dtype == tt.bfloat8_b else 'bf16'
        with together(cards):
            self.pairs([choices], [rows])
            p.buffer(0, cores, format, SLOTS*width)
            p.buffer(16, cores, 'bf16', SLOTS*width)
            what = dict(rows=rows.most, width=width, all=len(p.all), first=first, many=len(cores), tile=TILE_BYTES[format], ahead=SLOTS)
            for noc in range(2):
                p.move('nn_experts_rows_io', cores, noc, common=[z.buffer_address(), x.buffer_address()], **what)
            p.compute('nn_experts_rows_compute', cores, fp32=False, **what)
            p.run(z, x)
        return x

    def _between(self, t, rows, out='bf16'):
        """Memory for h of all pages of pairs, `near` of them in the L1 of all cores, as far as both programs leave room there, and the others in
        the GDDR: [those, others], near"""
        cards, shape, units = self.cards, self.shape, self.of_chunk.units
        bytes, all = units*shape.columns*2048, cards.grid.x*cards.grid.y
        up, down = self._room(t, False).buffers, sum_room(shape, self.formats, units, rows.most, t.blocks, out)[0]
        taken = max(sum(b for b, _ in up)+-(-rows.most//all)*2*shape.io, sum(b for b, _ in down))
        near = min(-(-t.pages//all), (free(cards)-taken)//bytes)*all
        if near <= 0:
            raise ValueError(f'a chunk of {rows.most} rows of {shape} in {self.formats} needs {taken+bytes} bytes of L1 on every core, {taken+bytes-free(cards)} more than are free')
        return [pages(cards, near, bytes, near=True), t.far(max(t.pages-near, 1), bytes)], near

    def _sizes(self, t, slot, near, slots=SLOTS, slices=1, window=4):
        shape = self.shape
        pages, kinds = [PAGE*TILE_BYTES[f] for f in self.formats], [KINDS[f][0] for f in self.formats]
        return dict(rows=t.part, all=self.cards.grid.x*self.cards.grid.y, width=shape.io//TILE, columns=shape.columns, gated=shape.gated,
                    units=-(-self.of_chunk.units//slices), slices=slices, count=t.count, experts=shape.experts, shared=shape.shared, page=pages[0],
                    shared_page=pages[-1], kind=kinds[0], shared_kind=kinds[-1], slots=slots, slot=slot, window=window, near=near)

    def _give(self, x, t, to, near=0):
        """The second part of a chunk: what the experts give for the pairs. x: of _begin(), for each part of the chunk. to: a tensor for that, or the two of
        _between()."""
        tt, p, down, homes = self.cards.tt, Launch(self.cards), len(to) == 1, self.homes
        buffers, depth, slot, slots, slices = self._room(t, down)
        for bytes, views in buffers:
            p.buffers.append(tt.CBDescriptor(bytes, p.cores(p.all), [
                tt.CBFormatDescriptor(i, getattr(tt, FORMATS.get(format, format)), size, tt.TileDescriptor(TILE, TILE))
                for i, format, size in views]))
        for _ in range(PAGE+2):
            p.semaphore()
        what = dict(depth=depth, rooms=SLOTS, down=down, sparse=self.sparse and (self.up == 320 or self.of_chunk.places is self.places),
                    carry=bool(homes), **(dict(post=homes.most) if homes else {}),
                    **self._sizes(t, slot, near, slots, slices))
        common = [homes.late.buffer_address() if homes else 0, *(a.buffer_address() for a in (t.pairs, t.list, *to)), *[0]*down,
                  *(a.buffer_address() for a in x)]
        extra = []
        if what['sparse']:
            what.update(up_tile=self.up, kept=TILE*self.shape.columns, simulated='RAPIDTT_SIMULATED' in os.environ, mark_bytes=0)
            if (marks := self._marks()) is not None:
                what.update(kept=homes.often.kept, mark_bytes=marks.buffer_aligned_page_size())
                extra = [marks, homes.table]
                common.extend([marks.buffer_address(), homes.table.buffer_address()+self.layer//BANKS*homes.table.buffer_aligned_page_size(), self.layer % BANKS])
        for noc in range(2):
            p.move('nn_experts_chunk_io', p.all, noc, common=common, side=noc, **what)
        p.compute('nn_experts_chunk_compute', p.all, **what)
        p.run(*x, t.pairs, t.list, *([homes.late] if homes else []), *self.of_chunk.stores, *extra, *to[::-1])

    def _empty(self, rows, format):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows, self.shape.io)), getattr(tt, FORMATS[format]), tt.TILE_LAYOUT),
                                            self.cards.mesh)

    def _sum(self, h, near, t, rows, out='bf16'):
        """The last part of a chunk whose inner values are in L1: every row of y is the sum of what they give for its pairs."""
        tt, shape, p, y = self.cards.tt, self.shape, Launch(self.cards), self._empty(rows.most, out)
        buffers, slot, pages_in = sum_room(shape, self.formats, self.of_chunk.units, rows.most, t.blocks, out)
        for bytes, views in buffers:
            p.buffers.append(tt.CBDescriptor(bytes, p.cores(p.all), [
                tt.CBFormatDescriptor(i, getattr(tt, FORMATS.get(format, format)), size, tt.TileDescriptor(*tile)) for i, format, size, tile in views]))
        for _ in range(PAGE+2+PAGES_OUT):
            p.semaphore()
        what = dict(pages_in=pages_in, pages_out=PAGES_OUT, runs=RUNS, run_tiles=RUN_TILES, grid=shape.grid, tile=TILE_BYTES[out], carry=0,
                    bits=4 if self.formats[0] == 'bfp4' else 8, shared_bits=4 if self.formats[-1] == 'bfp4' else 8, **self._sizes(t, slot, near, window=READS))
        common = [a.buffer_address() for a in (y, t.pairs, t.list, *h)]
        for noc in range(2):
            p.move('nn_experts_sum_io', p.all, noc, common=common, side=noc, **what)
        p.compute('nn_experts_sum_compute', p.all, exact=(18,), precise=True, **what)
        p.run(*h, t.pairs, t.list, *self.of_chunk.stores, y)
        return y

    def gather(self, t, part=0, out='bf16'):
        """The last part of a chunk whose results are in GDDR: every row of y is the sum of what the experts gave for its pairs. For the rows of a part of the
        chunk: this card's part of it, [1, 1, rows, width], in `out`."""
        tt, cards, shape, slices, results = self.cards.tt, self.cards, self.shape, self._room(t).slices, self._results(t)
        width, many, p = shape.io//TILE, shape.chosen*slices+shape.shared, Launch(cards)
        count = division(t.part, len(p.all))
        workers, mine = spread(p, count), t.part//count
        y = self._empty(t.part, out)
        p.buffer(0, workers, 'bf16', SLOTS*many*width//PAGE, tile=(8, TILE))
        p.buffer(2, workers, 'uint32', 1, page=64*mine)
        p.buffer(3, workers, 'uint32', 1, page=-(-4*mine//64)*64)
        p.buffers.append(tt.CBDescriptor(width*2048, p.cores(workers), [        # the sums, and the same memory for the tilizer
            tt.CBFormatDescriptor(i, tt.bfloat16, tile*TILE*2, tt.TileDescriptor(tile, TILE)) for i, tile in ((16, 8), (1, TILE))]))
        p.buffer(17, workers, out, width)
        common = [*(a.buffer_address() for a in (t.lines, results, y)), part*t.part]
        what = dict(rows=t.part, workers=count, many=many, slices=slices, count=t.count, width=width, ahead=SLOTS, all=len(p.all), tile=TILE_BYTES[out])
        for noc in range(2):
            p.move('nn_experts_gather_io', workers, noc, common=common, **what)
        p.compute('nn_experts_gather_compute', workers, full=True, precise=True, **what)
        p.run(t.lines, results, y)
        return y


class Everywhere:
    """All experts are in the GDDR, 1/n of each on every card."""
    def __init__(self, cards):
        self.cards, self.parts = cards, cards.n

    def keep(self, load):
        """load: a Load. Returns the tensor that has them, and [cards, experts, 2]: address and units of each."""
        cards = self.cards
        pages = [load(range(load.count), i, cards.n) for i in range(cards.first, cards.first+cards.per_host)]
        held = store(cards, [p.reshape(-1, p.shape[-1]) for p in pages])
        one = pages[0].shape[1]//BANKS*pages[0].shape[2]             # bytes of an expert in a bank
        where = np.stack([held.buffer_address()+np.arange(load.count)*one, np.full(load.count, load.units(cards.n))], 1)
        return held, np.broadcast_to(where, (cards.n, *where.shape))


class Whole:
    """For chunks on several cards: an expert is on one of them, number e on card e % n, with all of its inner values. So each card also has only
    1/n of the pairs of a chunk, and of what is read and written for them. The shared expert is on all cards, and each computes it for 1/n
    of the rows. Steps read what Everywhere has kept: this takes the same memory again.

    The rows of a text choose few experts most of the time, and those of another text other ones. So one card has more to do than the others. The last
    `twice` experts are on a second card, too: in each chunk the one of the two that has less to do takes them (kernels/nn_experts_table.hpp)."""
    def __init__(self, cards, n=0, twice=0, card=0):
        """n, card: if a card shall have what it would have as number `card` of more cards than there are."""
        self.cards, self.n, self.twice, self.card, self.parts = cards, n or cards.n, twice, card, 1

    def homes(self, experts):
        """The first and the second card of each expert [experts, 2]. The same one, if it has no other"""
        e = np.arange(experts)
        return np.stack([e, np.where(e < experts-self.twice, e, e+1+e//self.n % max(self.n-1, 1))], 1) % self.n

    def keep(self, load):
        cards, experts = self.cards, load.count
        which = [np.flatnonzero((self.homes(experts) == self.card+c).any(1)) if experts > 1 else np.arange(1) for c in range(cards.n)]
        pages = [load(mine, 0, 1, plain=True) for mine in which[cards.first:][:cards.per_host]]
        held = store(cards, [p.reshape(-1, p.shape[-1]) for p in pages])
        one, where = pages[0].shape[1]//BANKS*pages[0].shape[2], np.zeros((cards.n, experts, 2), np.int64)
        for of_card, mine in zip(where, which):
            of_card[mine] = np.stack([held.buffer_address()+np.arange(len(mine))*one, np.full(len(mine), load.units(1))], 1)
        return held, where


def free(cards):
    """What the buffers of a program can have: ROOM, or less where more stays in L1, such as the weights that the memory brings (ahead.py) and the
    tables for chunks of many sizes."""
    return min(ROOM, cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.L1).largest_contiguous_bytes_free_per_bank)


def adders(shape, most, each, cores):
    """How many cores add up the parts of a tile of the output line: `ways` in kernels/nn_experts.hpp. One if a part has a single row, for then there are few tiles of them, or if the heaps
    take the place of a shared expert."""
    return 1 if most == 1 or shape.shared or each > 1 else max(1, min(4, cores//(shape.io//TILE)))


def room(shape, formats, most, each, cores, limit=ROOM, route=False, up=TILE_BYTES['mxfp4']):
    """The circular buffers of a core in a step of the experts: [(bytes, [(index, format, bytes of a page, rows of its tiles)])]. Those that
    are views of the same bytes stand together. formats: of the experts, and of the shared one. each: tiles of the output line on a core. up: bytes of a tile of `up` of an expert whose `down` is in mxfp4."""
    tile, page = 8 if most <= 8 else TILE, TILE_BYTES['fp32']
    few = sparse(shape, formats)
    if most == 16 and ('mxfp4' not in formats or few and up == 320):          # the kernels of mxfp4 know no such tiles
        tile = 16                                       # the first two faces of a 32-row tile
    part = 1 if most == 1 else tile                     # rows of what the cores add up
    width, columns = shape.io//TILE, shape.columns
    some, ways = page*part//TILE, adders(shape, most, each, cores)
    whole = each*-(-cores*part//TILE)*page              # the parts of all cores, and what each of `ways` cores has of them, with the sums of the others
    heap = (each*-(-cores//ways*part//TILE)-(-(ways-1)*part//TILE))*page
    unit = [width*columns*(2+shape.gated)*TILE_BYTES[f] for f in formats]
    # The two movers hand over the halves of the same pages. So each has a buffer of its own, in the same memory.
    weights = [[(i, KINDS[f][1], TILE_BYTES[f], TILE) for i in ids] for ids, f in zip(((1, 4), (2, 5)), formats)]
    hidden = columns*some*(1+few)                       # one up ahead of down while the rows come
    buffers = [(width*tile*TILE*2, [(0, 'bf16', tile*TILE*2, tile)]), (hidden, [(3, 'fp32', some, part)]),
               (width*some, [(16, 'fp32', some, part)])]
    # The heaps of 32 rows are as large as the weights, and take their place when they are used up: that of the shared expert, if it can be cut into their
    # pages, and that of the others, which is behind it. So do those of 16 rows where the units are large. Those that several cores have are smaller, and often there is room for them beside
    # the weights: then a core need not wait with its parts until nobody uses the weights any more.
    heaps, over = (6, 'fp32', page, TILE), part == TILE and shape.shared and 'mxfp4' not in formats and unit[1] % page == 0
    beside = unit[1] if over else 0
    if route:
        # One shared column, and one per 32 candidates. They use the space of weights that cannot come until the choices have gone out.
        weights[0].extend((i, 'bf16', TILE_BYTES['bf16'], TILE) for i in (8, 11))
        if tile == 8:                                  # The columns fetch their own x and never a unit of the shared expert.
            weights[1].append((20, 'bf16', tile*TILE*2, tile))
        for i, h in ((18, tile), (12, TILE), (19, TILE)):
            buffers.append((h*TILE*4, [(i, 'fp32', h*TILE*4, h)]))
        for i, size in ((9, 12*96), (10, most*68), (14, shape.experts*2)):
            size = -(-size//64)*64
            buffers.append((size, [(i, 'uint32', size, TILE)]))
    if shape.shared:
        buffers.append((unit[1], [*weights[1], *[heaps][:over]]))
    if 'mxfp4' in formats:                              # the second tiles of up, and then of down: kernels/nn_mxfp4.hpp
        size = TILE_BYTES['mxfp4']
        buffers.append((width*columns*(1+shape.gated)*size, [(7, KINDS['mxfp4'][1], size, TILE)]))
    least, wish, views = 2, AHEAD, weights[0]
    if route and over and cores == 110 and heap > beside and limit-sum(n for n, _ in buffers) >= heap-beside+2*unit[0]:
        # Cores with shared weights do not receive a heap (experts::swap). Let the rest of each heap have its own space, too, so a
        # core that finishes early can already send. Even the two movers of one core may be far apart at that time.
        buffers.append((heap-beside, [(15, 'fp32', page, TILE)]))
    elif (large := part == TILE or few and part == 16) and (ways == 1 or limit-sum(n for n, _ in buffers)-heap < AHEAD*unit[0]):
        least, wish = max(least, -(-(heap-beside)//unit[0])), max(wish, -(-whole//unit[0]))
        views = [*views, *[heaps][over:]]
    else:
        buffers.append((heap, [heaps]))
        if large:
            wish = max(wish, -(-whole//unit[0])-1)
        else:
            limit -= whole-heap                         # no more weights than with one heap: programs that run while the memory brings them need the rest (_reserve())
    left = limit-sum(bytes for bytes, _ in buffers)
    count = min(wish, left//unit[0])
    if count < least:
        raise ValueError(f'{most} rows of {shape}: {left} bytes are left for {least} units of weights')
    return [*buffers, (count*unit[0], views)]


def by_columns(cards, matrix, parts=1):
    """The tiles of a matrix [inputs, outputs, bytes] as kernels/nn_column.hpp reads them: those of every column one behind the other. An odd
    number of pages lets the columns begin in different banks. parts: each card has only its own of so many parts of the outputs."""
    (inputs, outs, size), pages = matrix.shape, len(matrix)//PAGE

    def stored(columns):
        some = np.zeros((columns.shape[1], pages | 1, PAGE*size), np.uint8)
        some[:, :pages] = columns.swapaxes(0, 1).reshape(columns.shape[1], pages, -1)
        return some.reshape(-1, PAGE*size)
    if parts == 1:
        return store(cards, [stored(matrix)]*cards.per_host)
    return store(cards, [stored(matrix[:, i*outs//parts:(i+1)*outs//parts]) for i in range(cards.first, cards.first+cards.per_host)])


def blocks(cards):
    """How many blocks of 8 cores a card has: kernels/nn_experts_blocks.hpp"""
    wide, high = cards.grid.x, cards.grid.y
    return high//PAGE*wide+high % PAGE*(wide//PAGE)


def entries(shape, blocks):
    """How long the list of what the experts have to do can be: kernels/nn_experts_blocks.hpp"""
    return shape.experts+shape.shared*min(blocks, 3)+2*blocks


def weights_room(shape, formats, tiles, blocks, slots=SLOTS, slices=1):
    """What all programs of a chunk have for the weights of the experts, `tiles` of each, and for their list: the buffers, and how many tiles there
    are for an expert. All others make room for the shared one."""
    sizes, some = [TILE_BYTES[f] for f in formats], entries(shape, blocks)
    # The same memory has to be a number of tiles in both formats, and kernels/nn_mxfp4.hpp makes whole pages ready
    whole = lcm(sizes[-1]//gcd(*sizes), PAGE if 'mxfp4' in formats else 1)
    slot = -(-tiles//whole)*whole
    if sizes[-1] > slots*sizes[0]:
        raise ValueError(f'the shared expert in {formats[-1]} needs more room than {slots} others')
    weights = [(i, KINDS[f][1], TILE_BYTES[f]) for ids, f in zip(((1, 4), (10, 11)), formats) for i in ids]
    plan = 64*(-(-(some+1)//2)+-(-(some*slices+1)//16))         # the list, and which are taken
    return [(slots*slot*sizes[0], weights), (plan, [(7, 'uint32', plan)])], slot


# Of the program of a chunk that multiplies with up: the circular buffers of a core, [(bytes, [(index, format, page)])], how many pages of pairs x and h have
# room for, the tiles for the weights of a slice of an expert, how many of these there is room for, and in how many slices an expert is computed
Room = namedtuple('Room', 'buffers depth slot slots slices')


def chunk_room(shape, formats, count, blocks, down=True, limit=None):
    """The Room of the program of a chunk that multiplies with up (kernels/nn_experts_chunk.hpp), and with down if that is wanted. As few slices as
    possible. count: the units that a card has of an expert. limit: bytes of L1 that it can have. None: ROOM"""
    ways = (1,) if shape.shared or not down else (1, 2, 4, 8)
    for slices in ways:
        try:
            return _chunk_room(shape, formats, -(-count//slices), blocks, down, slices, limit or ROOM)
        except ValueError:                              # no name for it here: it would keep this call and those before it, with all of their tensors on the
            if slices == ways[-1]:                      # cards, until the collector of Python comes by
                raise


def _chunk_room(shape, formats, count, blocks, down, slices, limit):
    width, columns, wide = shape.io//TILE, shape.columns, 1+shape.gated
    inner, piece, mine = count*columns, width//PAGE, -(-count//PAGE)*columns
    # Weights in mxfp4 are made BFP8 at once (Mxfp4Whole in kernels/nn_mxfp4.hpp), and the next ones can take their place. Others stay while the FPU needs
    # them.
    for depth, slots in ((2, 2), (2, 1), (1, 1)) if {*formats} == {'mxfp4'} else ((2, SLOTS), (1, SLOTS)):
        weights, slot = weights_room(shape, formats, mine*width*wide+(inner*piece if down else 0), blocks, slots, slices)
        made = [(slot*size, [(12, KINDS['bfp8'][1], size)]) for size in (TILE_BYTES['bfp8'],) if 'mxfp4' in formats]
        buffers = [*weights, *made, (SLOTS*piece*2048, [(0, 'bf16', 2048)]), (depth*width*2048, [(i, 'bf16', 2048) for i in (2, 3)]),
                   ((depth+3)*384, [(9, 'uint32', 384)]), (SLOTS*256, [(8, 'uint32', SLOTS*256)])]
        if down:
            buffers += [(depth*inner*2048, [(i, 'bf16', 2048) for i in (5, 6)]), (SLOTS*piece*2048, [(16, 'bf16', 2048)])]
        else:
            buffers.append((SLOTS*mine*2048, [(6, 'bf16', 2048)]))
        if sum(bytes for bytes, _ in buffers) <= limit:
            return Room(buffers, depth, slot, slots, slices)
    raise ValueError(f'a chunk of {shape} needs {sum(bytes for bytes, _ in buffers)} bytes of L1, there are {limit}')


def sum_room(shape, formats, count, rows, blocks, out='bf16'):
    """The same for the program that multiplies with down and adds up (kernels/nn_experts_sum.hpp): [(bytes, [(index, format, page, tile)])], the
    tiles for the weights of an expert, and how many pages of h there is room for. out: the format of y."""
    inner, piece = count*shape.columns, shape.io//TILE//PAGE
    weights, slot = weights_room(shape, formats, inner*piece, blocks)
    pages_in = next(n for n in range(PAGES_IN, 99) if n*inner % piece == 0) # in the end the tiles of y take the place of h
    whole, across, high = (TILE, TILE), min(piece, 4), -(-rows//TILE//blocks)
    notes = 64*(1+min(blocks, TILE))
    words = [(2, pages_in*16, 16), (9, (pages_in+PAGES_OUT)*notes, notes), (5, RUNS*128, 128), (6, blocks*(PAGES_OUT+1)*64, 0),
             (8, pages_in*256, 0), (21, RUNS*16, 16)]
    same = out == 'bf16'
    buffers = [(pages_in*inner*2048, [(i, 'bf16', 2048, whole) for i in ((0, 20) if same else (0,))]),
               *([] if same else [(2*piece*TILE_BYTES[out], [(20, out, TILE_BYTES[out], whole)])]),
               (RUN_TILES*2048, [(3, 'bf16', 2048, whole), (19, 'bf16', 2048, whole)]),
               (PAGES_OUT*piece*2048, [(16, 'bf16', 2048, whole)]),
               (high*piece*4096, [(17, 'fp32', 128*piece, (2*piece, 16)), (18, 'fp32', 4096, whole)]),
               (2048, [(12, 'bf16', 2048, whole)]),
               *((2*across*TILE_BYTES[f], [(i, KINDS[f][1], TILE_BYTES[f], whole)]) for i, f in zip((13, 14), formats)),
               *((bytes, [(i, 'uint32', page or bytes, whole)]) for i, bytes, page in words),
               *((bytes, [(*view, whole) for view in views]) for bytes, views in weights)]
    if sum(bytes for bytes, _ in buffers) > ROOM:
        raise ValueError(f'the sums of {rows} rows of {shape} need {sum(bytes for bytes, _ in buffers)} bytes of L1')
    return buffers, slot, pages_in


def store(cards, parts):
    """Pages in the GDDR, page i in bank i % 8. parts: for every card of this host [pages, bytes]."""
    tt = cards.tt
    spec = tt.TensorSpec(tt.Shape((len(parts[0]), parts[0].shape[1]//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT)
    mine = [tt.host_tensor_from_bytes(np.ascontiguousarray(part).reshape(-1), spec) for part in parts]
    # Each rank sends the parts of its own cards. In the places of the others any tensor of this shape will do.
    return tt.from_host_shards([mine[(i-cards.first) % cards.per_host] for i in range(cards.n)],
                               tt.MeshShape(*cards.shape)).to(cards.mesh, tt.DRAM_MEMORY_CONFIG)


def pages(cards, count, bytes, near=False):
    """Pages in the GDDR, page i in bank i % 8, whose words are what stood there before. near: in the L1 of all cores (nn_experts_pages.hpp)."""
    tt = cards.tt
    return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, count, bytes//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT,
                                                      buffer_type=tt.BufferType.L1 if near else tt.BufferType.DRAM), cards.mesh)


def empty_table(cards, words):
    """Like rows.everywhere: the same words will be in the L1 of all cores. Now it has the values of what stood there before."""
    tt, x, y = cards.tt, cards.grid.x, cards.grid.y
    memory = tt.create_sharded_memory_config((x*y, words), tt.CoreGrid(y=y, x=x), tt.ShardStrategy.HEIGHT,
                                             orientation=tt.ShardOrientation.ROW_MAJOR)
    return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((x*y, words)), tt.uint32, tt.ROW_MAJOR_LAYOUT, memory), cards.mesh)


def empty_line(cards, width, tile, format='bf16'):
    """A line whose values are what stood there before."""
    tt = cards.tt
    return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, tile, width)), getattr(tt, FORMATS[format]), tt.TILE_LAYOUT, line(cards, width, tile),
                                                      tt.Tile((tile, TILE))), cards.mesh)
