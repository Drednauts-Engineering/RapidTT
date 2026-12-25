"""The recurrence of a chunk of linear attention, for delta.py: any number of rows of one sequence. kernels/nn_delta_chunk.hpp has the formulas.

A core for every value head keeps its state, and all others prepare the blocks of 32 rows: what a block does to the state is a few small
matrices, which depend on its rows alone. A block waits only for two products with the state before it. Where there are few heads, several cores
share the state of each, by its columns.

Behind a chunk a sequence can go on at the beginning of the last tile of tokens, or behind any row of it, as behind a step: the state is the one before
this tile, and what its rows add stands beside it.
"""
from weakref import WeakKeyDictionary

import numpy as np

from .cards import FORMATS
from .launch import Launch
from .rows import STEP, everywhere

NEVER = 50.                         # a decay of e^-50 leaves nothing
FLAGS = 512                         # packets of a head that can be under way
WAITING = 4                         # blocks whose outputs a finisher has room for
READY = WeakKeyDictionary()         # of these cards: the flags, one table for all layers. A keeper sets its own to 0 again


class Chunks:
    split = None                    # keepers of a head, if not the best number is to be taken
    # A matrix gets the outputs next: with inputs in BFP8 the cards can go on with 2.5 times as many products as with BF16
    gives = 'bfp8'

    def __init__(self, delta, weights, name):
        """delta: delta.Delta. name: of its matrices"""
        s, cards = delta.shape, delta.cards
        self.delta, self.constants = delta, self._constants(delta, weights, name)
        if cards not in READY:
            READY[cards] = everywhere(cards, FLAGS)
        self.ready = READY[cards]

    def _constants(self, delta, weights, name):
        """A page for every value head, as nn_delta_chunk_io.hpp has it. The taps of a matrix are the upper half of a tile in BF16: the rows 4t..4t+3
        are those of the columns of its tile t, the oldest token first."""
        s, tt = delta.shape, delta.cards.tt
        head, (taps, decay, norm) = np.arange(s.values), (weights.values(f'{name}.{m}') for m in ('taps', 'decay', 'norm'))

        def rows(x):
            """x: [heads, 4, columns] as 16 rows of a tile, four for each 32 columns"""
            y = np.zeros((len(x), 4, 4, 32), 'f')
            y[:, :x.shape[2]//32] = x.reshape(len(x), 4, -1, 32).swapaxes(1, 2)
            return y.reshape(-1, 16, 2, 16).swapaxes(1, 2).reshape(len(x), -1)
        q, k, v = np.split(taps.reshape(s.taps, -1), np.cumsum([s.q, s.k]), 1)
        q = q.reshape(s.taps, s.heads, s.key)[:, head//s.fans].swapaxes(0, 1)
        k = k.reshape(s.taps, s.heads, s.updates, s.key)[:, head//s.fans].swapaxes(0, 1)
        v = v.reshape(s.taps, s.values, s.updates, s.value).swapaxes(0, 1)
        taps = np.concatenate([rows(q), *(rows(x[:, :, u]) for u in range(s.updates) for x in (k, v))], 1)
        taps = np.ascontiguousarray(taps, '<f4').view('<u4')                # the nearest numbers in BF16
        taps = np.ascontiguousarray((taps+0x7fff+(taps >> 16 & 1)) >> 16, '<u2').view('<u4')
        a, bias = decay.reshape(2, s.values, 1)
        rates = np.empty((s.values, 4, 16), 'f')
        rates[:, :, 0::2], rates[:, :, 1::2] = np.exp(a)[:, None], bias[:, None]
        scale = rows(np.broadcast_to(norm.reshape(s.values, 1, s.value), (s.values, 4, s.value)))/(1+s.norm_first)       # the kernels double the gate
        pages = np.concatenate([np.pad(head[:, None], ((0, 0), (0, 15))).astype('<u4'),
                                *(np.ascontiguousarray(x, '<f4').reshape(s.values, -1).view('<u4') for x in (rates, scale)), taps], 1)
        return delta.cards.put(pages, tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT)

    def roles(self):
        """Which cores keep the states, finish the outputs, and make the packets: reader() and find() in nn_delta_chunk_io.hpp."""
        grid, heads = self.delta.cards.grid, self.delta.heads
        split, cores = self._split(grid), range(grid.x*grid.y)
        if split == 1:                                          # one core keeps and finishes
            keepers = finishers = [h*len(cores)//heads for h in range(heads)]
        else:                                                   # some keep, and another one finishes. They stand beside each other
            first = [h % grid.y*grid.x+h//grid.y*self._beside(grid) for h in range(heads)]
            keepers, finishers = [c+split-1-k for c in first for k in range(split)], [c+split for c in first]
        taken = {*keepers, *finishers}
        return keepers, finishers, [c for c in reversed(cores) if c not in taken]

    def _beside(self, grid):
        """The cores of a line that a head can have."""
        return grid.x//-(-self.delta.heads//grid.y)

    def _split(self, grid):
        """How many keepers a head gets: with the number that is the first to be done."""
        s, heads = self.delta.shape, self.delta.heads

        def us(n):
            """Of 32 tokens. The keepers of all heads go on together, and so do the makers. Measured with n = 1, where a keeper finishes its outputs."""
            keep, make = (7.1, 24.6) if s.updates == 1 else (14.4, 45.)
            if n == 1:
                return max(keep, heads*make/(grid.x*grid.y-heads))
            others = grid.x*grid.y-heads*(n+1)
            return max(.15*keep+.6*keep/n, heads*make/others) if others > 0 and n < self._beside(grid) else float('inf')
        return self.split or min((n for n in (1, 2, 4) if s.value//32 % n == 0), key=us)

    def recur(self, p, rows):
        """From the projections to what `out` takes."""
        d = self.delta
        s, cards, tt, heads = d.shape, d.cards, d.cards.tt, d.heads
        key, value = s.key//32, s.value//32
        mixed, packet, groups = key+s.updates*(key+value), 3*(key+value), 1+2*s.updates
        gives = self.gives if s.updates == 1 else 'bf16'                # the rows of several blocks can be put into one tile only in BF16
        y = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows.most, heads*s.value)), getattr(tt, FORMATS[gives]), tt.TILE_LAYOUT), cards.mesh)
        launch = Launch(cards)
        keepers, finishers, makers = self.roles()
        split = len(keepers)//heads
        wide = value//split
        # rates: tiles of a and b
        together = s.fans if s.updates == 1 else 1              # heads with the same q and k, whose packets one core makes
        blocks, packets, rates = *((1, 2*together) if s.updates == 1 else (4, 4)), -(-s.values//32)-(-s.values*s.updates//32)
        mixes = groups+together-1
        # Several names for one buffer: the FPU takes 16 bits of it, a copy to DST all of them.
        for index, where, format, pages, size in (
                ((16, 17), launch.all, 'fp32', packets*packet, 0), (4, launch.all, 'fp32', together*blocks, 0), (22, launch.all, 'fp32', 2*together, 0),
                (29, launch.all, 'uint32', 1, 64+max(3*together*d.raw, 4*32*s.updates)),
                *(((31, launch.all, 'fp32', WAITING*value, 0),) if split > 1 else ()),
                (0, makers, 'bf16', 2*(mixed+value+2*(together-1)*value), 0), (1, makers, 'uint32', 1, 64*together+2048*rates),
                (2, makers, 'fp32', 2*together*blocks, 0),
                (3, makers, 'fp32', together*blocks, 0), (5, makers, 'fp32', 1, 0), ((6, 7), makers, 'fp32', key, 0), ((8, 23), makers, 'fp32', blocks*key, 0),
                (19, makers, 'fp32', blocks*key, 0), (20, makers, 'uint32', 1, 128*s.updates*together),
                (9, makers, 'fp32', blocks*value, 0), (10, makers, 'fp32', 1, 0), (18, makers, 'bf16', 1, 0), (11, makers, 'fp32', 2, 0), (12, makers, 'uint32', 1, 64),
                (13, makers, 'uint32', 1, 64), (14, makers, 'bf16', 2*mixes, 0), (15, makers, 'bf16', 2*mixes, 0),
                *(((26, makers, 'fp32', s.updates*key, 0), (27, makers, 'fp32', s.updates*value, 0), (28, makers, 'fp32', value, 0)) if blocks > 1 else ()),
                ((18, 19), keepers, 'fp32', key*wide, 0), (20, keepers, 'fp32', wide, 0), (21, keepers, 'fp32', key, 0), (24, keepers, 'uint32', 2, 64),
                (26, keepers, 'fp32', key+wide, 0), (27, keepers, 'uint32', 1, 64), (28, keepers, 'uint32', 1, 64),
                (14, keepers, 'fp32', blocks*wide, 0), (15, keepers, 'uint32', 1, 64),
                *(((25, keepers, 'fp32', 2*wide, 0), (13, finishers, 'uint32', 1, 64), (28, finishers, 'fp32', WAITING*value, 0)) if split > 1 else ()),
                (23, finishers, gives, 2*value, 0), (30, finishers, 'uint32', 1, 2304*mixed+(STEP+s.taps-1)*d.raw+2048*value)):
            names = index if isinstance(index, tuple) else (index,)
            launch.buffer(names[0], where, format, pages, size)
            if len(names) > 1:
                launch.buffers[-1].format_descriptors = [tt.CBFormatDescriptor(i, tt.float32, 4096, tt.TileDescriptor(32, 32)) for i in names]
        for _ in range(packets+(split+1 if split > 1 else 0)):
            launch.semaphore()
        size = dict(rows=rows.most, updates=s.updates, key=key, value=value, heads=heads, grid=len(launch.all), fans=s.fans, norm_first=s.norm_first, flags=FLAGS,
                    split=split, together=together)
        moves = dict(size, heads_of_all=s.values, each=d.mix.width//32, constants=4*self.constants.shape[-1], **{f'at_{m}': at for m, at in d.at.items()})
        common = [t.buffer_address() for t in (p, y, rows.table, d.conv, d.matrix, self.constants, self.ready)]

        def bits(x):
            return np.float32(x).view('<u4')
        for part, where, noc in (('make_rows', makers, 0), ('make_decays', makers, 1), ('keep_rows', finishers, 0), ('keep_state', keepers, 1),
                                 *((('send', keepers, 0), ('gate', finishers, 1)) if split > 1 else ())):
            # A keeper gets its head, and which of its keepers it is
            launch.move('nn_delta_chunk_'+part, where, noc, args=lambda i: divmod(where.index(i), split) if where is keepers else [where.index(i)], common=common, **moves)
        launch.compute('nn_delta_chunk_make', makers, args=lambda i: [makers.index(i)], full=True, exact=(2, 4, 5, 7, 22, 23, 26, 27, 28), **size, silu=s.gate == 'silu',
                       floor=bits(NEVER if s.floor is None else -s.floor), root=bits(s.key**-.5))
        eps = bits(s.eps if s.norm_first else 4*s.eps)
        launch.compute('nn_delta_chunk_keep', keepers, args=lambda i: divmod(keepers.index(i), split), full=True, exact=(4, 17, 19, 22), precise=gives == 'bfp8', **size, eps=eps)
        if split > 1:
            launch.compute('nn_delta_chunk_finish', finishers, full=True, exact=(22, 28, 31), precise=gives == 'bfp8', **size, eps=eps)
        launch.run(p, rows.table, self.constants, self.ready, d.conv, d.matrix, y)
        return y
