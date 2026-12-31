"""Muse Glimmer 1.5 on one card, two or four.

    x = embed[token]                                        the table has the norm that the release puts behind it
    for every layer:
        y = norms[0](x)
        q, k = unit(y q)*3.87, unit(y k)                    of every head: x/rms(x)
        q, k = rope(q), rope(k)                             only where there is a window. The halves of a head are the pairs
        a = softmax(q k'/sqrt(dim)) (y v)                   over the window, the row itself included, or over the whole text
        x += norms[1]((a * sigmoid(y gate)) out)
        y = norms[2](x)
        x += norms[3]((silu(y gate) * (y up)) down)
    logits = cap*tanh(scale/cap * (norm(x) head))
    and the drafts: nn/flash.py

norms: x/rms(x) with a scale. The numbers come from the ModelSpec, the weights from a converted set (nn/weights.py), matrices [inputs, outputs]:
    embed, embed_rms, norm, head, and of layer L
    layers.L.norms [4, hidden], layers.L.mixer.{q, k, v, gate, out}, layers.L.ffn.{gate, up, down}

On n cards x is the same on all, but in a chunk every card has 1/n of its rows. A card has 1/n of the queries with the head of keys and values that
they share, 1/n of the inner numbers of the feed-forward part and 1/n of the vocabulary. `out` and `down` give parts of a sum: cards.sum().

A layer of a step is seven programs: four products (nn/matrix.py), the attention with its cache (nn/attention.py), and twice the residual with
the norms around it (nn/residual.py). On several cards two sums come with them. Between them the activations are lines (nn/rows.py).
"""
import numpy as np

from ..nn.ahead import Ahead
from ..nn.attention import Angles, Attention, Place
from ..nn.embed import Embed
from ..nn.engine import Net
from ..nn.flash import Flash
from ..nn.head import Head
from ..nn.matrix import Block, Matrix
from ..nn.residual import LongResidual, Residual
from ..spec import MODEL

RING, BESIDE = 512 << 10, 40 << 10  # bytes of L1: for the weights that come ahead, at most, and for the lines that a step has at a time


class Glimmer(Net):
    model, vocab, context = MODEL, MODEL.vocab, MODEL.context
    widths = 8, 16, 32
    people = 8                      # nn/attention.py gives each of them columns of cores of its own, of the 11 of a card
    copy_first = 31                 # a step of 32 rows costs it little more than one of 8
    # Rows of a chunk. Each half of the cores of a card computes half of its rows of tiles: of 1,920 four cards would have 15 each, and one half would
    # wait. A ring has room for 2,048 beside a window
    chunks, chunks_of_four = (640, 1920), (512, 2048)
    whole = True                    # on several cards each gets all matrices for chunks, if there is room for that
    tails, trace_bytes = True, 256 << 20
    stride = 0                      # layers of a chunk from one place where other sequences can have a step to the next: 0: as many as there are cards.
                                    # That is 5 to 10 ms, and each of these places costs 20 us

    def __init__(self, cards, weights, state):
        m = self.model
        self.cards, self.slots, self.cap = cards, state.slots, m.softcap
        cards.wired = True                      # of two cards and more
        if cards.n == 4 and self.chunks == Glimmer.chunks:
            self.chunks = self.chunks_of_four
        self.embed, self.head = Embed(cards, weights), Head(cards, weights, 'head')
        # Norm 4l+i is the i-th of layer l. The one before the head is the last.
        norms = np.concatenate([*(weights.values(f'layers.{l}.norms') for l in range(m.depth)), weights.values('norm')])
        eps = m.norm_eps, m.layers[0].residual.post_eps
        self.residual = Residual(cards, norms, eps, out='bfp8')
        self.layers = [Layer(cards, weights, state, l, layer.mixer, m.norm_eps) for l, layer in enumerate(m.layers)]
        self.rope, = {layer.mixer.rope for layer in m.layers if layer.mixer.rope}
        self.angles = Angles(cards, self.rope, self.slots, self.context)
        if m.draft:
            self.block, self.more, self.sizes = m.draft.block, 1, weights.values('embed_rms')[0]
            self.flash = Flash(cards, weights, state, m, self.embed, self.head, self.residual)
        # Whether every card has all matrices for chunks: if there is room for that. Then nn/wire.py brings the heads together
        self.apart = bool(self.chunks) and cards.n > 1 and self.whole and state.room() > sum(
            weights.size(name) for name in weights.tensors if name.startswith('layers.') and not name.endswith('norms'))
        self.stride = self.stride or cards.n
        self.long = {}              # rows of a chunk -> the residual, of which a card has the rows of its own, and where the chunk is in the text
        for n in sorted(self.chunks, reverse=True):
            self.long[n] = LongResidual(cards, next(iter(self.long.values()))[0] if self.long else norms, eps, n//cards.n), Place(cards, self.rope, n)
        for layer in self.layers if self.chunks else ():
            layer.lengthen(weights, self.apart)
        if m.draft and self.chunks:
            self.flash.lengthen(weights, self.chunks)
        # With several cards the memory has nothing to do for a third of a step. In this time it brings the next of these. Only the projections read
        # their weights themselves: so many us behind each of these. The ring for them gets the L1 that all others leave: the attention has the largest
        # buffers.
        self.ahead = None
        if cards.n > 1:
            free = cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.L1).largest_contiguous_bytes_free_per_bank
            free -= max(self.layers[0].mixer.room(self.widths[-1], max(self.chunks, default=0))+BESIDE, state.beside)
            self.ahead = Ahead(cards, [(m, us) for layer in self.layers for m, us in ((layer.out, 130), (layer.up, 60), (layer.down, 20))],
                               room=min(RING, free))

    def feed(self, rows, runs):
        if rows.chunk:
            self.long[rows.most][1].send(runs[0])
            return None
        return self.sizes[[t for run in runs for t in run.tokens]] if self.block else None         # only the drafts look at them

    def step(self, rows):
        x, total, angles = self.residual, self.cards.sum, self.angles
        if self.ahead:
            self.ahead.begin()
        angles.find(rows)
        y, taps = x.begin(self.embed.step(rows), 0, rows), self.model.draft.taps if self.block else ()
        for l, layer in enumerate(self.layers):
            y = x.add(total(layer.attend(y, rows, angles), rows), 4*l+1, 4*l+2)
            y = x.add(total(layer.feed(y), rows), 4*l+3, 4*l+4, l in taps)
            if l in taps:
                y, tap = y
                self.flash.read(taps.index(l), tap, rows, angles)
        return y

    def prefill(self, rows):
        """Every card has some of the rows of the residual. If it has all matrices, only the attention of a head needs the other rows: they come together
        on the card of the head, and what it makes of them goes back. Else the cards have the matrices apart, as in a step: a product takes all
        rows, and of the sum of what the cards make of them each gets its own."""
        (x, place), cards, taps = self.long[rows.most], self.cards, self.model.draft.taps if self.block else ()
        every, mine = (lambda y: y, lambda y: y) if self.apart else (lambda y: cards.gather(y, 2), cards.share)
        place.find()
        y = x.begin(self.embed.chunk(rows.token, rows.given, own=True), 0)
        for l, layer in enumerate(self.layers):
            if l and l % self.stride == 0:                  # BatchDriver puts as many of these parts together as others can wait for
                yield
            last = l+1 == len(self.layers) and l not in taps
            project, out, up, down = layer.long
            y = project.chunk(every(y))                     # not before the yield: what every() gives has no place of its own
            if self.apart:
                y = cards.columns(y, layer.heads, layer.project.width//32)
            y = layer.mixer.chunk(y, rows, place, last)
            if last:                # a chunk leaves nothing but keys and values
                return
            y = x.add(mine(out.chunk(cards.rows(y) if self.apart else y)), 4*l+1, 4*l+2)
            y = x.add(mine(down.chunk(up.chunk(every(y)))), 4*l+3, 4*l+4, self.flash.long[rows.most][1][taps.index(l)] if l in taps else None)
            if taps and l == taps[-1]:
                self.flash.read_chunk(rows, place)

    def tail(self, rows, chunk):
        """The chunk has stopped in the last layer, with its keys and values. Its last row goes on as that of a step, but the memory brings nothing for it: what is
        in the ring is for the next step."""
        x, l, total = self.residual, len(self.layers)-1, self.cards.sum
        y = self.long[chunk.most][0].last(chunk, rows.tile)
        if self.block and l in self.model.draft.taps:       # it has not stopped
            return x.begin(y, 4*l+4, rows, go_on=True)
        self.angles.find(rows)
        y = x.begin(y, 4*l, rows, go_on=True)
        y = x.add(total(self.layers[l].attend(y, rows, self.angles, ahead=False), rows), 4*l+1, 4*l+2)
        return x.add(total(self.layers[l].feed(y, ahead=False), rows), 4*l+3, 4*l+4)

    def longer(self, part, rows, first):
        layers = range(part*self.stride, min((part+1)*self.stride, len(self.layers)-1))                 # the last one attends to nothing
        return sum(self.layers[l].mixer.longer(rows, first) for l in layers)

    def logits(self, x):
        tt, y = self.cards.tt, self.head._from_line(self.head.step(x))
        return tt.typecast(tt.slice(y, [0]*4, [1, 1, y.shape[2], self.head.words]), tt.float32)        # no zeros between the parts of the cards

    def pick(self, x):
        return self.head.pick(x)

    def drafting(self, token, depth):
        return [token]+[self.model.draft.noise_token]*depth

    def draft(self, rows, depth):
        self.angles.find(rows)
        return self.flash.block(rows, self.angles)

    def chosen(self, found, tokens, depth):
        return self.flash.walk(tokens, depth, *(a.reshape(-1, a.shape[-1]) for a in found))

    def scores(self, x):
        return self.head.scores(x)


class Layer:
    def __init__(self, cards, weights, state, number, mixer, eps):
        def name(part):
            return f'layers.{number}.{part}'
        kv = min(cards.n, mixer.kv_heads)                   # so many cards have keys of their own
        # Beside each other what has the same format in all levels of precision: where it changes, another product begins
        self.cards, self.four = cards, [Block(name('mixer.q')), Block(name('mixer.gate')), Block(name('mixer.k'), parts=kv), Block(name('mixer.v'), parts=kv)]
        # The matrices of a layer. Behind every product there is a norm, which takes away that all of it is a little too small. What goes into a
        # product is in BFP8. On several cards the memory brings the weights of the last three in a step
        usual = dict(loose=True, chunks='bfp8')
        brought = dict(usual, deep=cards.n > 1)
        self.parts = ((self.four, usual),
                      (Block(name('mixer.out'), 'inputs'), brought),
                      ([name('ffn.gate'), name('ffn.up')], dict(brought, act='swiglu', steps='bfp8')),
                      (Block(name('ffn.down'), 'inputs'), brought))
        self.project, self.out, self.up, self.down = (Matrix(cards, weights, blocks, **how) for blocks, how in self.parts)
        self.mixer = Attention(cards, state, number, mixer, eps, [self.project.at[name(f'mixer.{x}')] for x in ('q', 'k', 'v', 'gate')],
                               loose=weights.format(name('mixer.q')) == 'bfp4')
        self.share = mixer.heads, mixer.kv_heads, kv, 4     # of all cards, those that have keys of their own, tiles of a head

    def lengthen(self, weights, apart):
        """For chunks. apart: every card has all of the matrices."""
        self.long = self.project, self.out, self.up, self.down
        if apart:
            self.long = [Matrix(self.cards, weights, blocks, **dict(how, whole=True, deep=False)) for blocks, how in self.parts]
            (heads, kv_heads, kv, wide), n, at = self.share, self.cards.n, [m.at for m in (self.long[0], self.project)]
            # Where the queries, keys, values and gates of a card are among those of all heads (nn/wire.py)
            self.heads = [(at[0][b.name], wide*(kv_heads//kv if b.parts else heads//n), kv if b.parts else n, at[1][b.name]) for b in self.four]

    def attend(self, y, rows, angles, ahead=True):
        """A part of the sum over the cards, and so with feed(). ahead: as in Matrix.step()."""
        return self.out.step(self.mixer.step(self.project.step(y), rows, angles), ahead=ahead)

    def feed(self, y, ahead=True):
        return self.down.step(self.up.step(y, ahead=ahead), ahead=ahead)
