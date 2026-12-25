"""Plain attention: a few heads next to each other share a key and a value, and a row sees all positions before it or the last ones.

    attention = Attention(cards, state, 3, layer.mixer, eps, at)        # spec/model.py: GroupedAttention
    angles = Angles(cards, rope, slots, context)            # what turns queries and keys, for all layers. angles.find(rows) begins a step
    y = attention.step(x, rows, angles)

x is the line that the projections give: queries, keys, values and gates of all rows, from the tile columns `at` on. y is the line for
the next matrix: [1, 1, tile, heads x dim], each result times the sigmoid of its gate. On n cards every card has 1/n of the heads, and
the KV head that they read.

Keys and values are on the cards of their heads in BFP8, [pages or slots, KV heads, 4096, dim]: with a window as a ring for every slot, else
in the pages that State.table lists. The keys are normed and turned. A row writes its own, and rows that were taken back are written over.

In a draft model (factors) the rows of a run are a block: they all see each other and the text before them, and write nothing.

One program does it all, on all cores: kernels/nn_attn.hpp.

A chunk is one long run:

    place = Place(cards, rope, rows.most)                   # for all layers. place.send(run) before every chunk, and
    place.find()                                            # as its first programs
    y = attention.chunk(x, rows, place)                     # x, y: [1, 1, rows, columns] in GDDR. y is there until the next one comes
    attention.keep(x, at, rows, place)                      # in a draft model, of the text: only its keys and values, from the tile columns `at` on

Keys and values go into the cache first, kernels/nn_attn_keep.hpp. Then one program does all the rest, nn_attn_long.hpp.
"""
from math import e, log2, sqrt

import numpy as np

from .launch import Launch
from .rows import line
from .weights import TILE_BYTES

PAGE = 4096
PACE = 3.75e-6                      # ms that a unit of a chunk takes for a position of the text before it
SHORT = .9868                       # of a product with a number in BFP8, if the FPU sees only five of its bits: so much is left on average


class Angles:
    """cos and sin of the angles by which the rows of every run turn, [runs, 1, 32, dim] in FP32 in L1: first all cos, then all sin. A run has them
    again and again, as its queries stand there."""
    def __init__(self, cards, rope, runs, context):
        """context: so many positions there are."""
        tt = cards.tt
        self.cards, self.runs, speed = cards, runs, float(rope.theta)**-(np.arange(0, rope.dims, 2)/rope.dims)

        def turn(positions):
            angle = np.outer(positions, speed)
            return np.concatenate([np.cos(angle), np.sin(angle)], 1).astype('f')
        # Of the positions 0..63, a page for every 16 columns, and of all multiples of 32, a page for each
        self.near = cards.put(turn(np.arange(64)).reshape(64, -1, 16).transpose(1, 0, 2).reshape(-1, 1024), tt.float32, layout=tt.ROW_MAJOR_LAYOUT)
        self.far = cards.put(turn(np.arange(0, context, 32)), tt.float32, layout=tt.ROW_MAJOR_LAYOUT)
        self.tensor = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((runs, 1, 32, rope.dims)), tt.float32, tt.TILE_LAYOUT,
                                                                 buffer_type=tt.BufferType.L1), cards.mesh)

    def find(self, rows):
        """The first program of a step: kernels/nn_angles.hpp"""
        p, cores, table = Launch(self.cards), range(self.runs), rows.table.buffer_address()
        for index in 0, 1, 16:
            p.buffer(index, cores, 'fp32', 4)
        p.move('nn_angles_read', cores, 0, common=[table, self.near.buffer_address(), self.far.buffer_address()], most=rows.most)
        p.move('nn_angles_write', cores, 1, common=[table, self.tensor.buffer_address()], most=rows.most)
        p.compute('nn_angles_compute', cores, common=[table], full=True, exact=(0, 1), rows=32, most=rows.most)
        p.run(rows.table, self.near, self.far, self.tensor)


class Place:
    """What the rows of a chunk turn by, and what their attention gives: until the next layer comes, whose results take its place. It has places of its
    own, as a chunk is not one program."""
    def __init__(self, cards, rope, most):
        tt = cards.tt
        self.cards, self.most, self.found, self.speed = cards, most, None, float(rope.theta)**-(np.arange(0, rope.dims, 2)/rope.dims)
        # Of all rows first all cos, then all sin, somewhere in the L1 of the cores: as many read them as there are heads, but each some other rows
        self.turn = cards.put(np.zeros((1, 1, most, rope.dims), 'f'), tt.float32, memory=tt.L1_MEMORY_CONFIG)
        cos, sin = (f(np.outer(np.arange(most), self.speed)).astype('f') for f in (np.cos, np.sin))
        self.within = [cards.put(np.concatenate(pair, 1)[None, None], tt.float32) for pair in ((cos, sin), (-sin, cos))]
        self.first = [cards.put(a, tt.float32, layout=tt.ROW_MAJOR_LAYOUT) for a in self._first(0)]

    def results(self, width):
        tt = self.cards.tt
        if self.found is None:
            self.found = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, self.most, width)), tt.bfloat8_b, tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG),
                                                      self.cards.mesh)
        return self.found

    def _first(self, position):
        """cos and sin of the first row, each twice"""
        angle = np.tile(position*self.speed, 2)[None, None, None]
        return np.cos(angle).astype('f'), np.sin(angle).astype('f')

    def send(self, run):
        for tensor, a in zip(self.first, self._first(run.start)):
            self.cards.fill(tensor, a)

    def find(self):
        """cos(a+b) = cos a cos b - sin a sin b, and sin(a+b) = sin a cos b + cos a sin b"""
        tt = self.cards.tt
        a, b = (tt.multiply(x, tt.to_layout(y, tt.TILE_LAYOUT)) for x, y in zip(self.within, self.first))
        tt.add(a, b, output_tensor=self.turn)


class Attention:
    def __init__(self, cards, state, layer, shape, eps, at, factors=None, loose=True):
        """shape: GroupedAttention. eps: of the norm of queries and keys. at: the first tile column of queries, keys, values and gates in the
        line. factors: in layer `layer` of a draft model, behind the norm, [2, dim]: those of the queries, those of the keys.
        loose: in a chunk the FPU leaves the lower bits of the keys out, as it always does with the values. Far behind the beginning of a text such a
        chunk takes three quarters of the time. With queries that come from weights in BFP4 nobody can measure the difference in the answers, and with
        BFP8 it is a fifth of all that they differ from the official ones."""
        tt, n, block = cards.tt, cards.n, factors is not None
        if shape.index or shape.norm is None or shape.norm.scaled != block or shape.head_dim != 128 or block and not shape.window:
            raise ValueError(f'nn/attention.py has no attention of the form {shape}')
        self.cards, self.state, self.shape, self.at, self.eps = cards, state, shape, at, eps
        self.heads, self.kv, self.loose = shape.heads//n, max(1, shape.kv_heads//n), (loose, True)
        room = [state.slots if shape.window else state.pages, self.kv, PAGE, shape.head_dim]
        self.keys, self.values = (state.keep(f'{"draft."*block}{what}.{layer}', tt.zeros(
            tt.Shape(room), tt.bfloat8_b, tt.TILE_LAYOUT, cards.mesh, tt.DRAM_MEMORY_CONFIG)) for what in ('keys', 'values'))
        self.factors = [cards.put(np.repeat(factors, 32, 0)[None, None], tt.bfloat16)] if block else []         # for the kernels in all rows of a tile
        # A score is query x key / root(dim), and the weight 2^(score x log2 e). Queries and keys have the mean square 1 and that factor.
        self.scale = shape.norm.queries*log2(e)/sqrt(shape.head_dim)

    def _buffers(self, most):
        """Those of a step with so many rows, on every core: (index, format, tiles). kernels/nn_attn.hpp"""
        kv, gated, block, tall = self.kv, self.shape.gated, bool(self.factors), self._stacked(most)
        home, numbers = -(-kv*tall//(self.cards.grid.y-1)), self._numbers()
        return [(i, format, tiles) for i, format, tiles in (
            (0, 'bf16', 4*home), (1, 'bf16', 4*kv), (2, 'bf16', 4*kv), (3, 'bf16', 4*home*gated), (4, 'fp32', 4), (5, 'bf16', 2*4),
            (6, 'bf16', 4*kv*tall), (7, 'bfp8', 8*kv), (8, 'bfp8', 4*32), (9, 'bf16', 2*4), (10, 'fp32', 5*numbers), (11, 'bf16', 2*5),
            (12, 'bf16', 80+1), (14, 'bf16', 4*home*gated), (15, 'bf16', 4*block), (16, 'bf16', 4*home), (17, 'fp32', 4*block),
            (20, 'bf16', 5*numbers+1)) if tiles]

    def _stacked(self, most):
        """Stacked rows of tiles of a KV head, for so many rows."""
        return -(-most*(self.heads//self.kv)//32)

    def _numbers(self):
        """Of them for a group of cores. A block is short. On one card there is no room in L1 for more."""
        return 4 if self.factors else 8

    def _buffers_of_chunk(self, rows, given):
        """Those of a chunk with so many rows. given: the format in which the projections come. kernels/nn_attn_long.hpp"""
        units, turned = self._units(rows)[0], self.shape.rope is not None
        return [(i, format, tiles) for i, format, tiles in (
            (0, 'bfp8', 4*units), (1, 'bfp8', 3*8*16), (2, 'bfp8', 2*16), (3, 'fp32', 5*units), (5, given, 4*8), (6, given, 8),
            (7, 'fp32', 8*turned), (8, 'fp32', 8*turned), (10, 'fp32', 5*3), (16, 'bfp8', 8)) if tiles]

    def room(self, most, chunk=0):
        """Bytes of L1 that the buffers of a step with so many rows take, or those of a chunk: what is more."""
        step, long = (sum(TILE_BYTES[format]*tiles for _, format, tiles in buffers)
                      for buffers in (self._buffers(most), self._buffers_of_chunk(chunk, 'bfp8') if chunk else ()))
        return max(step+64*max(8*self.kv, 16), long+2*64)

    def step(self, x, rows, angles):
        """x, y: lines. angles: what the runs of this step turn by, also if this layer does not turn."""
        tt, cards, heads, kv, most = self.cards.tt, self.cards, self.heads, self.kv, rows.most
        width = 32*4*heads
        memory = line(cards, width, rows.tile)
        y = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows.tile, width)), tt.bfloat16, tt.TILE_LAYOUT, memory,
                                                       tt.Tile((rows.tile, 32))), cards.mesh)
        each_in, each_out = (m.shard_spec.shape[1]//32 for m in (x.memory_config(), memory))
        columns = x.shape[-1]//32
        p = Launch(cards)
        for i, format, tiles in self._buffers(most):
            p.buffer(i, p.all, format, tiles)
        p.buffer(13, p.all, 'uint32', max(8*kv, 16), page=64)
        for _ in range(14):
            p.semaphore()
        shape = dict(heads=heads, kv=kv, most=most, down=cards.grid.y, gated=self.shape.gated, block=bool(self.factors), numbers=self._numbers())
        table, window, turned = rows.table.buffer_address(), self.shape.window or 0, self.shape.rope is not None
        common = [table, window, self.state.table.buffer_address(), self.state.table.shape[-1]//self.state.slots,
                  *(t.buffer_address() for t in (self.keys, self.values, x, y, angles.tensor)), *([t.buffer_address() for t in self.factors] or [0]), turned]
        lines = dict(tile=rows.tile, each_in=each_in, each_out=each_out)
        p.move('nn_attn_move', p.all, 0, common=common, columns=columns, **lines,
               **{f'at_{k}': a for k, a in zip(('q', 'k', 'v', 'gate'), (*self.at, 0))}, **shape)
        p.move('nn_attn_read', p.all, 1, common=common, **lines, **shape)
        p.compute('nn_attn_compute', p.all, common=[table, window, turned, self.scale, self.eps], fidelity='HiFi2', full=True,
                  exact=(4, 10, 17), rows=32, **shape)
        p.run(x, rows.table, self.state.table, self.keys, self.values, angles.tensor, *self.factors, y)
        return y

    def chunk(self, x, rows, place, last=False):
        """x: the projections of a chunk. last: nobody wants the result, only the cache."""
        self.keep(x, self.at[1:3], rows, place)
        return None if last else self._attend(x, rows, place)

    def _units(self, rows):
        """Of a chunk of so many rows: 32 rows of a head are a unit. How many has a core at most, and how many does it compute? Those of the last round
        can have several cores: kernels/nn_attn_long.hpp"""
        grid = self.cards.grid
        cores = grid.x*(grid.y//self.kv)-1
        whole, rest = divmod(self.heads//self.kv*(rows//32), cores)
        return whole+(rest > 0), whole+(1/min(cores//rest, 4) if rest else 0)

    def longer(self, rows, first):
        """How many ms a chunk of so many rows takes longer with a text of `first` positions before it."""
        return 0 if self.shape.window else self._units(rows)[1]*first*PACE

    def _attend(self, x, rows, place):
        """What the rows of a chunk find in the cache, times their gates: [1, 1, rows, heads x dim] in BFP8. kernels/nn_attn_long.hpp"""
        cards, state, p = self.cards, self.state, Launch(self.cards)
        y = place.results(self.heads*self.shape.head_dim)
        for i, format, tiles in self._buffers_of_chunk(rows.most, 'bfp8' if x.dtype == cards.tt.bfloat8_b else 'bf16'):
            p.buffer(i, p.all, format, tiles)
        for i in 4, 9:
            p.buffer(i, p.all, 'uint32', 1, page=64)
        for _ in range(5):
            p.semaphore()
        shape = dict(heads=self.heads, kv=self.kv, tall=rows.most//32, down=cards.grid.y, window=self.shape.window or 0,
                     turned=self.shape.rope is not None, columns=x.shape[3]//32, bytes_x=x.buffer_page_size())
        table = rows.table.buffer_address()
        p.move('nn_attn_long_cast', p.all, 0, common=[table, x.buffer_address(), self.at[0], place.turn.buffer_address()], **shape)
        p.move('nn_attn_long_move', p.all, 1, common=[table, state.table.buffer_address(), state.table.shape[-1]//state.slots,
                                                      *(t.buffer_address() for t in (self.keys, self.values, x)), self.at[3], y.buffer_address()], **shape)
        p.compute('nn_attn_long_compute', p.all, common=[table, self.scale/(SHORT if self.loose[0] else 1), self.eps], fidelity='HiFi2',
                  exact=(3, 7, 8, 10), rows=32, loose_keys=self.loose[0], loose_values=self.loose[1], **shape)
        p.run(x, rows.table, state.table, place.turn, self.keys, self.values, y)
        return y

    def keep(self, x, at, rows, place):
        """The keys and values among the projections of a chunk, from the tile columns `at` on, go into the cache. kernels/nn_attn_keep.hpp"""
        p, state, block, turned = Launch(self.cards), self.state, bool(self.factors), self.shape.rope is not None
        given = 'bfp8' if x.dtype == self.cards.tt.bfloat8_b else 'bf16'
        for i, format, tiles in (0, given, 8), (1, 'fp32', 8*turned), (2, 'bf16', 4*block), (3, 'fp32', 4*block), (4, 'bfp8', 4), (16, 'bfp8', 8):
            if tiles:
                p.buffer(i, p.all, format, tiles)
        shape, table = dict(kv=self.kv, among=len(p.all), turned=turned, block=block), rows.table.buffer_address()
        p.move('nn_attn_keep_read', p.all, 0, common=[table, x.buffer_address(), *at, *(t.buffer_address() for t in (place.turn, *self.factors))],
               columns=x.shape[3]//32, bytes_x=x.buffer_page_size(), **shape)
        p.move('nn_attn_keep_write', p.all, 1, common=[t.buffer_address() for t in (rows.table, state.table, self.keys, self.values)],
               height=PAGE//32, reach=0 if self.shape.window else state.table.shape[-1]//state.slots, **shape)
        p.compute('nn_attn_keep_compute', p.all, common=[table, self.eps], full=True, exact=(1, 3), rows=32, **shape)
        p.run(x, rows.table, state.table, place.turn, *self.factors, self.keys, self.values)
