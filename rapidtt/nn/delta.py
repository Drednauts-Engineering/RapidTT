"""Linear attention: a gated delta net, with one or more updates of its state per token.

Every value head has a state S [key, value]. A token decays it, S *= exp(g), then writes its values v under its keys k, one update after
the other, S += k (beta (v - S^T k))^T, and at last reads it: S^T q / sqrt(key). q, k and v come from a projection, a causal
convolution over the last `taps` tokens and SiLU; q and k have length 1. What was read passes an RMS norm and a gate.

The state cannot be taken back. So a slot keeps S before some row, and for the rows since then what they write, k and beta (v - S^T k), and
their decays. The next step forgets those that were not accepted. S takes up to 32 of them at a time, when there is no room for more. The last
projections of the convolution stand in a ring, by position. rows.py says how a step and a chunk are described, kernels/nn_delta.hpp what a
value head keeps, and kernels/nn_delta_step.hpp how a core computes a step of it.

    net = Delta(cards, weights, 'layers.0.mixer', shape, state)     # state: engine.State
    y = net.step(x, rows)       # x, y: lines [1, 1, tile, hidden]
    y = net.chunk(x, rows)      # x, y: [1, 1, rows, hidden]

On n cards each has 1/n of the heads, and y is its part of the sum: cards.sum(y). x is the same on all. Behind net.widen() a chunk gives each card
the whole sum for its own rows.

The matrices of `name`, [inputs, outputs], heads one behind the other:
    q, k, v, z, a, b    from hidden: heads x key; heads x updates x key; values x updates x value; values x value, the gate; values, the
                        decay; values x updates, beta
    out                 values x value to hidden
    taps                [taps, channels] of q, k and v behind each other, the oldest token first
    decay               [2, values]: the logarithm of A, and the bias of the time step
    norm                [1, values x value]: the scale of the norm
"""
from dataclasses import dataclass

import numpy as np

from .delta_chunk import Chunks
from .dense import GIVEN
from .launch import Apart, Launch, together
from .matrix import Block, Matrix
from .rows import STEP, line

RING = 36                           # rows of the convolution that a slot keeps: those of a step, and the three before it
NEVER = 50.                         # a decay of e^-50 leaves nothing


@dataclass(frozen=True)
class Shape:
    hidden: int
    heads: int                      # of queries and keys, a multiple of 4
    fans: int = 1                   # value heads that share a query and its keys
    key: int = 128
    value: int = 128
    updates: int = 1                # per token
    taps: int = 4
    gate: str = 'sigmoid'           # or 'silu'
    norm_first: bool = True         # the norm comes before the gate
    floor: float | None = None      # of the decay g
    eps: float = 1e-6               # of the norm

    @property
    def values(self):
        """Value heads."""
        return self.heads*self.fans

    @property
    def q(self):
        return self.heads*self.key

    @property
    def k(self):
        return self.q*self.updates

    @property
    def v(self):
        return self.values*self.updates*self.value

    @property
    def channels(self):
        """Of the convolution."""
        return self.q+self.k+self.v

    @property
    def out(self):
        return self.values*self.value


class Delta:
    def __init__(self, cards, weights, name, shape, state, loose=False, last=False, gives='bf16', brought=False, early_out=False):
        """loose: of the projections of a chunk (matrix.py). The norms of q and k, and that of the output, take away that all are a little too small.
        last: the product with `out` can be so, too, for there is a norm behind it. gives: the format of what a chunk gives, bf16 or bfp8. brought: the
        memory can bring the weights of `mix`, too, to the cores that have those of `out` (ahead.py). 'apart': to others, one for each column.
        early_out: instead, keep out in blocks that the memory can send to their own cores while the recurrence runs."""
        s, tt = shape, cards.tt
        self.cards, self.shape = cards, s
        self.heads = s.values//cards.n                      # value heads of a card: each has a core, or one for every run of a step
        key, value, small = s.key//32, s.value//32, STEP*s.updates      # tiles, and small rows of a step at most
        if s.taps != 4 or s.heads % cards.n or value % 2 or self.heads > cards.grid.x*cards.grid.y:
            raise ValueError(f'no kernels for {s} on {cards.n} cards')
        self.record = 2*key+value
        self.raw = 64*self.record*s.updates                 # bytes of a token before the convolution
        self.page = 64+4*small+small*128*(key+value)+4096*key*value
        layer, _ = name.rsplit('.', 1)
        prefix, layer = layer.rsplit('layers.', 1)

        def room(plane, words):
            shape = tt.Shape((state.slots*self.heads, words))
            return state.keep(f'{prefix}{plane}.{layer}', tt.allocate_tensor_on_device(
                tt.TensorSpec(shape, tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM), cards.mesh))
        self.matrix, self.conv = room('matrix', self.page//4), room('conv', RING*self.raw//4)
        self.weights = self._weights(weights, name)
        self.out = Matrix(cards, weights, Block(name+'.out', 'inputs'), deep=not early_out, loose=last, chunks=gives)
        self.leaves = self.out                              # as in lookup.Lookup
        how = dict(deep=True, **({} if brought == 'apart' else dict(cores=self.out.runs[0].cores))) if brought else {}
        # Qwen4 on one card: keep four columns of qkvz on each of 96 cores, but read a and b (and two columns of padding) on four banks, not one.
        if brought == 'apart' and cards.n == 1 and s.channels+s.out == 384*32 and s.values == 32 and cards.grid.x*cards.grid.y >= 100:
            if [weights.format(f'{name}.{m}') for m in 'qkvzab'] == ['bfp8']*4+['bf16']*2:
                how['cores'] = 96
        self.mix = Matrix(cards, weights, [Block(f'{name}.{m}', None if m in 'ab' else 'outputs') for m in 'qkvzab'], loose=loose, **how)
        self.at = {m: self.mix.at[f'{name}.{m}'] for m in 'qkvzab'}         # where they begin in a line, in tiles
        self.whole, self.widened = None, lambda: Matrix(cards, weights, Block(name+'.out', None), whole=True, loose=last, chunks=gives)
        self.chunks = Chunks(self, weights, name)

    def widen(self):
        """For chunks on several cards, when the net is made: then chunk() gives each card the sum for its own rows. What all heads give for them goes over
        the wires, and that is half as much as the parts of the sums of four cards."""
        if self.cards.n > 1:
            self.whole = self.widened()

    def _weights(self, weights, name):
        """A page for every value head: its number, exp(A) and the bias in the rows 4..7 of a tile, the taps as tiles (kernels/nn_delta_step.hpp),
        where z has 0 0 0 1, and the scale of the norm."""
        s, cards = self.shape, self.cards

        head, (taps, decay, norm) = np.arange(s.values), (weights.values(f'{name}.{m}') for m in ('taps', 'decay', 'norm'))
        q, k, v = np.split(taps.reshape(s.taps, -1), np.cumsum([s.q, s.k]), 1)
        q = q.reshape(s.taps, s.heads, 1, s.key)[:, head//s.fans].repeat(s.updates, 2)
        k = k.reshape(s.taps, s.heads, s.updates, s.key)[:, head//s.fans]
        taps = np.concatenate([q, k, v.reshape(s.taps, s.values, s.updates, s.value)], 3).swapaxes(0, 1).reshape(s.values, -1)
        taps = np.ascontiguousarray(taps).view('<u4')       # the nearest numbers in BF16
        taps = np.ascontiguousarray((taps+0x7fff+(taps >> 16 & 1)) >> 16, '<u2')
        gate = np.zeros((s.values, s.taps, s.value), '<u2')
        gate[:, -1] = 0x3f80
        tiles = np.concatenate([taps.reshape(s.values, s.taps, -1), gate], 2)
        tiles = np.ascontiguousarray(np.tile(tiles, 1024//tiles.shape[2]).reshape(s.values, -1))
        a, bias = decay.reshape(2, s.values, 1)
        rates = np.empty((s.values, 4, 16), 'f')
        rates[:, :, 0::2], rates[:, :, 1::2] = np.exp(a)[:, None], bias[:, None]
        pages = np.concatenate([np.pad(head[:, None], ((0, 0), (0, 15))).astype('<u4'), rates.reshape(s.values, -1).view('<u4'), tiles.view('<u4'),
                                np.ascontiguousarray(norm.reshape(s.values, -1), '<f4').view('<u4')], 1)
        return cards.put(pages, cards.tt.uint32, split=0, layout=cards.tt.ROW_MAJOR_LAYOUT)

    def step(self, x, rows, beside=None):
        """beside: as for lookup.Lookup"""
        p = self.mix.step(x)
        if not self.out.deep and rows.most == 1:
            # One card of Nano: 24 heads use the left four columns. Let them read the state first (about 3 us).
            with together(self.cards):
                y = self.recur(p, rows)
                self.out.expect(later=4050)
        else:
            y = self.recur(p, rows)
        return self.out.beside(y, beside)

    def chunk(self, x, rows, own=None):
        """own: as for lookup.Lookup, and not needed here"""
        y = self.recur(self.mix.chunk(x), rows)
        return self.whole.chunk(self.cards.rows(y)) if self.whole else self.out.chunk(y)

    def of(self, apart, rows):
        """The cores that a step takes of these: as many as it has work for, one for each head of a run, for as many runs side by side as there are. And those that fill
        their rectangle: no run is for them. But not the last core of the grid, from which others write letters meanwhile (push.ask)."""
        count = self.heads*self.lanes(apart, rows)
        full = apart.cores[:apart.filled(count)]
        return full if full[-1] < apart.all-1 else full[:count]

    def lanes(self, apart, rows):
        """Runs that go side by side."""
        return min(len(apart.cores)//self.heads, rows.most)

    def recur(self, p, rows, apart=None, told=None):
        """From the projections to what `out` takes: a line, or the tiles of a chunk. apart: cores that a step may use (launch.Apart), all if it is
        not given. told: Ahead.wake() of the program that this is a part of."""
        if rows.chunk:
            return self.chunks.recur(p, rows)
        s, cards, tt = self.shape, self.cards, self.cards.tt
        key, value, width, most = s.key//32, s.value//32, self.heads*s.value, min(rows.most, STEP)
        spec = tt.TensorSpec(tt.Shape((1, 1, rows.tile, width)), tt.bfloat16, tt.TILE_LAYOUT, line(cards, width, rows.tile), tt.Tile((rows.tile, 32)))
        y = tt.allocate_tensor_on_device(spec, cards.mesh)
        launch = Launch(cards)
        if not apart:
            apart = Apart.block(self.heads*min(len(launch.all)//self.heads, rows.most), len(launch.all), launch.wide)
        cores = self.of(apart, rows)
        lanes = self.lanes(apart, rows)
        wide, ahead = s.updates*self.record+value, 2 if rows.most > lanes else 1        # runs that a core has room for, if it can get several

        def buffer(index, format, pages, page=0):
            launch.buffer(index, cores, format, pages*(ahead if index in (0, 9, 18, 22, 25, 26, 29, 30) else 1), page)
        for index, format, pages, page in ((0, 'bf16', (3+most)*wide, 64), (1, 'bf16', 5, 0), (5, 'fp32', 1, 0), (6, 'fp32', 1, 0), (9, 'fp32', key*value, 0),
                                           (11, 'fp32', 1, 0), (12, 'fp32', value, 0), (13, 'fp32', key, 0), (16, 'bf16', value, 0), (17, 'fp32', 1, 0),
                                           (18, 'fp32', key+value, 0), (19, 'fp32', key, 0), (20, 'fp32', 4, 0), (21, 'fp32', key+1, 0), (24, 'uint32', 8, 64),
                                           (26, 'uint32', 1, 64+4*STEP*s.updates), (29, 'uint32', 1, -(-most*(1+s.updates)//2)*64),
                                           *((sign, 'uint32', 1, 64) for sign in (22, 23, 25, 27, 28, 30))):
            buffer(index, format, pages, page)
            if index == 1:                              # the scale stands behind the taps, in FP32
                launch.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(i, f, 2048, tt.TileDescriptor(32, 32)) for i, f in ((1, tt.bfloat16), (8, tt.float32))]
            if index == 9:                              # the FPU takes 16 bits of S, a copy to DST all of them
                launch.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(i, tt.float32, 4096, tt.TileDescriptor(32, 32)) for i in (9, 10)]
            if index in (19, 21):                       # as the left operand only the first 16 rows, at the same distance
                top = 14 if index == 19 else 15
                launch.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(i, tt.float32, 4096, tt.TileDescriptor(h, 32)) for i, h in ((index, 32), (top, 16))]
        # Spare lanes can fold the window and solve X. With one update only X pays for the trip.
        helper = (s.updates == 3 and 4 <= rows.most <= 8 and lanes >= 2) or (s.updates == 1 and rows.most == 8 and lanes >= 3)
        keys_beside = (helper and lanes >= 3) or (s.updates == 1 and rows.most == 8 and lanes >= 2)
        size = dict(rows=rows.most, updates=s.updates, key=key, value=value, ahead=ahead, keys_beside=keys_beside)
        each, out_each = (t.memory_config().shard_spec.shape[1]//32 for t in (p, y))
        moves = dict(size, **apart.constants(), heads=self.heads, lanes=lanes, heads_of_all=s.values, fans=s.fans, each=each,
                     out_each=out_each, weights=self.weights.shape[-1]*4, helper=helper, **{f'at_{m}': at for m, at in self.at.items()})
        common = [x.buffer_address() for x in (p, y, rows.table, self.conv, self.matrix, self.weights)]
        # The states of eight people take as long to come as all the rest, and longer if the memory brings weights at the same time
        waits = self.heads*4096*(key*value+key+value)//GIVEN                    # clocks for those of one
        if told is None:
            told = cards.ahead.wake(launch, rows, cores, waits) if cards.ahead else []
        if helper:
            launch.semaphore(cores=cores)
        if keys_beside:
            launch.semaphore(cores=cores)
        launch.move('nn_delta_state', cores, 0, common=[*common, *told], told=len(told)//3, reading=waits, **moves)
        launch.move('nn_delta_rows', cores, 1, common=common, **moves)

        def bits(x):
            return np.float32(x).view('<u4')
        launch.compute('nn_delta_step_compute', cores, full=True, exact=(5, 6, 8, 10, 11, 20), **size, silu=s.gate == 'silu', norm_first=s.norm_first,
                       eps=bits(s.eps), floor=bits(NEVER if s.floor is None else -s.floor), root=bits(s.key**-.5))
        launch.run(p, rows.table, self.weights, self.conv, self.matrix, y)
        return y
