"""What the n-grams at the end of a text add to four residual streams (ConvNGram of spec/model.py).

    gate[s] = sigmoid(sign(g) root(max(|g|, 1e-6))),  g = norm(e key)[s] . norm(h)[s] / root(hidden)
    h[s] <- h[s] + gate[s] e value + silu(sum over i of taps[i] norm(gate[s] e value) of the row (3-i) step before)

e are the rows of a table that the host looks up, side by side. The convolution needs rows of earlier steps: every slot keeps those of its
last step and the ones before them, and finds them by position. kernels/nn_ngrams.hpp says how the cores share the work.

    net = NGramLayer(cards, weights, 'layers.1.ngram', hidden, width, step, state, 'ngram.1', widths)       # widths: rows of the steps and chunks
    net.feed(rows, e)           # before the step, from the host
    net.step(s, rows)           # s: the streams of nn/gated.py, in place
    net.chunk(s, rows)          # s: [1, 4, rows of this card, hidden] in BF16 in GDDR (nn/gated_chunk.py), in place

The matrices of `name`, [inputs, outputs], the streams one behind the other:
    key, value          from width: 4 x hidden, hidden
    key_norm, query_norm, conv_norm     [1, 4 x hidden]: the scales of the norms
    taps                [4, 4 x hidden], the oldest row first
"""
import numpy as np

from .launch import Launch
from .rows import STEP, line

STREAMS, TAPS = 4, 4
HEAD = 64                           # bytes of a page before its rows


class NGramLayer:
    def __init__(self, cards, weights, name, hidden, width, step, state, plane, widths, eps=1e-6):
        from .matrix import Block, Matrix
        self.setup(cards, weights, name, hidden, step, state, plane, eps)
        # The same on all cards. To divide it saves a step of four cards 27 us (0.6 %), but only with up to 8 rows: a sum of 32 rows of this width does not
        # fit into a packet. Then a row would get other bits beside 8 others than alone.
        self.mix = Matrix(cards, weights, [Block(name+'.key', None), Block(name+'.value', None)], loose=True)
        self.at = [self.mix.at[f'{name}.{m}'] for m in ('key', 'value')]
        tt, self.width = cards.tt, width
        # From the host: the tiles of the line of e, one behind the other
        self.sent = {most: cards.mail.parcel(width//32, 64*(8 if most <= 8 else 32)) for most in widths if most <= STEP}
        # For a chunk: as rows, those of the card
        self.sent |= {most: cards.put(np.zeros((1, 1, most//cards.n, width), 'f'), tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT) for most in widths if most > STEP}

    def setup(self, cards, weights, name, hidden, step, state, plane, eps):
        self.cards, self.hidden, self.parts, self.back, self.eps, tt = cards, hidden, hidden//32, step, eps, cards.tt

        def scale(part):
            """[parts, halves of a tile, rows, 16]: that of stream s in the rows 4s..4s+3."""
            a = np.asarray(weights.values(f'{name}.{part}'), 'f').reshape(STREAMS, self.parts, 2, 16)
            return np.repeat(a.transpose(1, 2, 0, 3), 4, 2)
        taps = np.asarray(weights.values(name+'.taps'), 'f').reshape(TAPS, STREAMS, self.parts, 2, 16)
        taps = [np.repeat(t.transpose(1, 2, 0, 3), 4, 2) for t in taps.swapaxes(0, 1)]
        tiles = np.stack([scale('key_norm'), scale('query_norm'), scale('conv_norm'), *taps], 1).reshape(self.parts, -1)
        self.weights = cards.put(np.ascontiguousarray(tiles), tt.float32, layout=tt.ROW_MAJOR_LAYOUT)
        self.row = STREAMS*64                               # bytes of a line core, in BF16
        self.before, self.slots = (TAPS-1)*step, state.slots
        self.page = HEAD+(self.before+STEP)*self.row
        self.plane = state.keep(plane, cards.put(np.zeros((state.slots*self.parts, self.page//4), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))

    def feed(self, rows, grams):
        """grams: e of the rows of the step in BF16, uint16 [rows, width]. For a chunk grams(first, out) writes those from row `first` on, for as many as `out`
        has: each card gets its own rows, and a host needs no others. 8,192 rows have 34 MB, so nobody copies them."""
        if rows.chunk:
            c, each = self.cards, rows.most//self.cards.n
            bits = np.zeros((c.per_host, each, self.width), '<u2')
            grams(c.first*each, bits.reshape(-1, self.width))
            return c.fill(self.sent[rows.most], *bits, given=True)
        parts, tile, high = self.width//32, rows.tile, min(rows.tile, 16)
        bits = np.zeros((tile, self.width), '<u2')
        bits[:len(grams)] = grams
        bits = np.ascontiguousarray(bits.reshape(tile//high, high, parts, 2, 16).transpose(2, 0, 3, 1, 4)).reshape(parts, -1).view('<u4')
        self.sent[rows.most].write(rows.letter, bits)

    def step(self, s, rows):
        tt, cards = self.cards.tt, self.cards
        e = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, rows.tile, self.width)), tt.bfloat16, tt.TILE_LAYOUT,
                                                       line(cards, self.width, rows.tile), tt.Tile((rows.tile, 32))), cards.mesh)
        self.sent[rows.most].land(rows.letter, e)
        self.add(s, self.mix.step(e), rows, *self.at)

    def add(self, s, products, rows, key, value):
        """products: a line, with e key and e value from these tiles on."""
        p, parts, tile = Launch(self.cards), self.parts, (rows.tile, 32)
        last = -(-(parts+1)//p.wide)*p.wide-1               # the root sends to all rows that have any of the cores
        everywhere, runs = range(last+1), min(rows.most, self.slots)
        room = HEAD+(2*STEP+self.before)*self.row           # a page, and the rows of the step behind those that it goes on from
        p.shard(0, s), p.shard(16, s)
        for index, format, tiles, shape in ((1, 'bf16', STREAMS, tile), (2, 'bf16', 1, tile), (3, 'fp32', 3, (16, 32)), (4, 'fp32', STREAMS, (16, 32)),
                                            (5, 'fp32', 1, tile), (6, 'fp32', parts, tile), (7, 'fp32', 1, (32, 32)), (8, 'bf16', STREAMS*(TAPS-1), tile),
                                            (17, 'fp32', 1, tile), (18, 'fp32', 1, tile), (19, 'bf16', STREAMS, tile)):
            p.buffer(index, everywhere, format, tiles, tile=shape)
        p.buffer(9, everywhere, 'uint32', runs, page=room)
        p.semaphore(), p.semaphore()
        size = dict(rows=rows.tile, most=rows.most, parts=parts, step=self.back)
        for role, cores in enumerate((range(parts), range(parts, parts+1))):
            p.move('nn_ngrams_io', cores, common=[rows.table.buffer_address(), self.plane.buffer_address(), self.page, room, last], role=role, **size)
            p.compute('nn_ngrams_compute', cores, common=[1/self.hidden, self.eps, self.hidden**-.5], full=True, exact=(0, 3, 4, 5, 16, 17), role=role, **size)
        each = products.memory_config().shard_spec.shape[1]//32
        p.move('nn_ngrams_read', range(parts), 1, common=[products.buffer_address(), each, key, value, self.weights.buffer_address()], role=0, **size)
        p.run(products, rows.table, self.weights, self.plane, s)

    def chunk(self, s, rows):
        """s: this card's part of the rows. kernels/nn_ngrams_chunk.hpp says how."""
        tt, cards, mine = self.cards.tt, self.cards, s.shape[2]

        def room(format, *shape):
            return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape(shape), format, tt.TILE_LAYOUT, buffer_type=tt.BufferType.DRAM), cards.mesh)
        products = self.mix.chunk(tt.to_layout(self.sent[rows.most], tt.TILE_LAYOUT))
        gates, normed = room(tt.float32, 1, 1, mine, 32), room(tt.bfloat16, 1, STREAMS, mine, self.hidden)
        seams = room(tt.bfloat16, 1, STREAMS, 32*(cards.n+2), self.hidden)
        self._grid('norm', rows, s, products, gates, normed, seams)
        self._grid('conv', rows, s, products, gates, normed, cards.sum(seams))

    def _grid(self, kind, rows, s, products, gates, normed, seams):
        """The first or the second program of a chunk."""
        p, parts, tall = Launch(self.cards), self.parts, s.shape[2]//32
        high = min(self.cards.grid.y, tall)
        cores, first = range(p.wide*high), kind == 'norm'
        # First the buffers that all cores have: TT-Metal does not see that others, with another size on some cores, end behind them.
        for index, format, tiles, page, there in ((5, 'fp32', 1+(not first), 0, True), (6, 'fp32', p.wide, 0, first), (7, 'uint32', 1, 64, True),
                                                  (16, 'fp32', 2, 0, first), (17, 'fp32', 2, 0, first)):
            if there:
                p.buffer(index, cores, format, tiles, page)
        columns = [(c+1)*parts//p.wide-c*parts//p.wide for c in range(p.wide)]
        for n in sorted(set(columns)):
            those, row = [i for i in cores if columns[i % p.wide] == n], STREAMS*n
            for index, format, tiles, page, there in (
                    (0, 'bf16', 2*row, 0, True), (1, 'bf16', 2*row, 0, first), (2, 'bf16', 2*n, 0, True), (3, 'fp32', 3*n, 0, first), (4, 'fp32', row, 0, not first),
                    (8, 'bf16', 2*row, 0, not first), (9, 'uint32', 1, 4096*(1+row)+n*self.page, True), (18, 'bf16', 2*row, 0, first),
                    (19, 'bf16', 2*row, 0, not first)):
                if there:
                    p.buffer(index, those, format, tiles, page)
        if first:
            for _ in range(4):
                p.semaphore()
        size = dict(rows=32, most=rows.most, parts=parts, step=self.back, tall=tall, high=high, cards=self.cards.n)
        moves = dict(size, each=products.shape[-1]//32, at_key=self.at[0], at_value=self.at[1], page=self.page)
        tensors = rows.table, self.cards.number, s, products, self.weights, gates, normed, seams, self.plane
        common = [1/self.hidden, self.eps, self.hidden**-.5, *(t.buffer_address() for t in tensors)]
        for part, noc in ('gather', 0), ('save', 1):
            p.move(f'nn_ngrams_chunk_{kind}_{part}', cores, noc, args=lambda i: divmod(i, p.wide), common=common, **moves)
        p.compute(f'nn_ngrams_chunk_{kind}', cores, args=lambda i: divmod(i, p.wide), common=common, full=True, exact=(3, 4, 5), **size)
        p.run(*tensors[:2], *((*tensors[2:5], self.plane, gates, seams, normed) if first else (*tensors[3:], s)))
