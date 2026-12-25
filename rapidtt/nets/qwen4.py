"""Qwen4-35B-A3B: its graph (Net in nn/engine.py).

A layer is a mixer, linear or sparse attention, and experts with one that every row uses. Four residual streams go through all layers. What
a part reads of them, and how much of its result each of them takes, is decided by gates that are made of the streams (nn/gated.py). One
layer first adds what the n-grams at the end of the text say (nn/ngrams.py): the host looks up their rows.

tools/convert/qwen4.py names the matrices. On n cards a mixer has 1/n of its heads, and an expert 1/n of its inner values, so what they give
is a part of a sum. In a step the streams and what is read of them are the same on all cards. In a chunk a card has them only for its own
rows, 1/n of all: the mixers and the experts get all rows, and each card adds up what they give for its own ones. Only the sparse attention
has nothing to add up: there a card computes its own rows alone, once K and V of all rows are there.
"""
from dataclasses import replace

import numpy as np

from ..nn import delta, lookup, moe
from ..nn.ahead import Ahead, Own, whole
from ..nn.delta import Delta
from ..nn.embed import Embed
from ..nn.engine import Net
from ..nn.entry import Entry
from ..nn.gated import GatedStreams
from ..nn.gated_chunk import GatedChunk
from ..nn.head import Head, Order, Tables, Turned
from ..nn.last import end, last
from ..nn.lookup import Lookup
from ..nn.moe import Experts, Router
from ..nn.next import follow
from ..nn.ngrams import NGramLayer
from ..spec.model import LinearAttention


# The us of the programs of a step on so many cards, for one row, for up to 8, 16 and 32, with their weights in the ring (tools/measure/flow.py). By these
# ahead.py finds what the memory can bring before somebody reads there himself: the projection for the index, the sparse attention its K and V, the router with
# the experts, and with several people the linear attention its states. linear: all between the two projections of a mixer. asks, look: the same of a sparse one.
# While the router computes, the experts have nothing to read: so long the memory goes on (Own.lead).
TIMES = {4: {
    1: dict(gated=6.1, write=1.6, grams=Own(45., 29.), mix=5.2, linear=8.1, index=Own(6.5, 2.8), asks=5.7, look=Own(4., 6.), out=3.4, sum=3.8,
            experts=Own(17., 4., True, 5.), head=Own(170., 0.)),
    8: dict(gated=6.1, write=2.4, grams=Own(45., 50.), mix=5.2, linear=Own(15., 4.), index=Own(6.5, 2.8), asks=8., look=Own(10., 8.), out=3.4, sum=4.6,
            experts=Own(56., 10., True, 7.), head=Own(174., 0.)),
    16: dict(gated=7.9, write=4.6, grams=Own(45., 60.), mix=7., linear=Own(15., 5.), index=Own(7.5, 3.), asks=9.5, look=Own(10., 11.), out=4.9, sum=6.,
             experts=Own(68., 11., True, 8.), head=Own(177., 0.)),
    32: dict(gated=12.1, write=4.6, grams=Own(45., 115.), mix=7., linear=Own(18., 8.), index=Own(7.5, 3.), asks=12., look=Own(17., 26.), out=4.9, sum=7.3,
             experts=Own(121., 30., True, 10.), head=Own(180., 0.))}, 2: {
    1: dict(gated=6.1, write=1.6, grams=Own(56., 32.), mix=5.6, linear=9.1, index=Own(6.5, 2.8), asks=5.7, look=Own(5., 7.), out=5., sum=3.7,
            experts=Own(24.5, 2., True, 5.), head=Own(340., 0.)),
    8: dict(gated=6.1, write=2.4, grams=Own(56., 55.), mix=5.6, linear=Own(28., 15.), index=Own(6.5, 2.8), asks=8., look=Own(12., 9.), out=5., sum=2.6,
            experts=Own(99., 11., True, 7.), head=Own(345., 0.)),
    16: dict(gated=7.9, write=4.6, grams=Own(56., 65.), mix=7., linear=Own(28., 17.), index=Own(7.5, 3.), asks=9.5, look=Own(12., 12.), out=6.5, sum=4.,
             experts=Own(130., 13., True, 8.), head=Own(350., 0.)),
    32: dict(gated=12.1, write=4.6, grams=Own(56., 120.), mix=7., linear=Own(32., 17.), index=Own(7.5, 3.), asks=12., look=Own(18., 26.), out=6.5, sum=5.5,
             experts=Own(235., 30., True, 10.), head=Own(355., 0.))}}


def mixer(cards, weights, name, part, hidden, eps, state):
    if isinstance(part, LinearAttention):
        shape = delta.Shape(hidden, part.key_heads, part.heads//part.key_heads, part.key_dim, part.value_dim, part.updates, part.conv,
                            part.gate, part.norm_first, part.fade, eps)
        return Delta(cards, weights, name, shape, state, loose=True, gives='bfp8', brought='apart')
    shape = lookup.Shape.of(part, hidden)
    # There are norms behind all of it. Several cards have less L1 for a chunk: the rings of Qwen4.ahead
    return Lookup(cards, weights, name, shape, state, loose=True, gives='bfp8', apart=True, ahead=2 if cards.n == 1 else 1)


class Layer:
    def __init__(self, cards, weights, state, streams, name, layer, hidden, eps):
        ffn = layer.ffn
        shape = moe.Shape(hidden, ffn.experts, ffn.top_k, ffn.expert.inner, gated=ffn.expert.gated, activation=ffn.expert.activation,
                          score=ffn.score, bias=ffn.bias, scale=ffn.scale, shared=ffn.shared_gated)
        self.cards, self.streams = cards, streams
        self.reads = [streams.read(weights, f'{name}.{part}_read') for part in ('mixer', 'moe')]
        self.mixer = mixer(cards, weights, name+'.mixer', layer.mixer, hidden, eps, state)
        self.router = Router(cards, weights, name+'.moe', shape)
        self.experts = Experts(cards, weights, name+'.experts', shape, shared=name+'.shared')

    def events(self, us):
        """The programs of a step, for ahead.py."""
        if isinstance(self.mixer, Delta):
            mixing = [(self.mixer.mix, us['mix']), us['linear']]
        else:                                               # without a product of its own for the index all projections are one that reads its weights itself
            mixing = [us['index'], *([(self.mixer.mix, us['mix'])] if self.mixer.index else []), us['asks'], us['look']]
        return [(self.reads[0], us['gated']), *mixing, (self.mixer.out, us['out']), us['sum'],
                (self.reads[1], us['gated']), us['experts'], us['sum']]

    def step(self, s, x, rows):
        """x: what the mixer reads of the streams. Returns this card's part of what they take at the end."""
        x = self.streams.pass_on(s, self.mixer.step(x, rows), self.reads[1], rows, reduce=True)
        return self.experts.route(x, self.router, rows)

    def mix(self, x, rows):
        """What the mixer gives in a chunk for the rows of this card, x."""
        return self.mixer.chunk(self.cards.gather(x, 2), rows, x)


class Draft:
    """One layer that proposes the next tokens, again and again on what it has made. A row of it is a token with the streams of the row before
    it, at the position of these. So it lags a position behind the trunk (nn/entry.py, nn/next.py)."""
    # The first range has most frequent words. The other wins back proposals for translations and summaries.
    first, more = 104 << 10, (144 << 10, 160 << 10)

    def __init__(self, cards, weights, state, spec, streams, hidden, eps, gates=None, turned=None):
        """gates: nn/gated_chunk.py, if there are chunks. turned: copies of the head for these words and for all, if the set has them (nn/head.py)"""
        self.cards, self.streams, self.entry = cards, streams, Entry(cards, weights, 'draft', hidden, state, eps)
        order = turned and turned[0].order
        head = Head(cards, weights, 'draft.head', self.first, self.more, order=order) if self.more[1] <= weights.shape('draft.head')[1] else None
        self.copy = turned[1] if turned else Head.for_steps(cards, weights, 'draft.head', head)       # that of the model in fewer bits
        self.head = head or self.copy
        if turned:
            head.use(turned[0])
        # Behind a chunk only what the attention keeps is made: no stream has to take its result
        self.of_chunk = gates and replace(gates.read(weights, 'draft.layers.0.mixer_read'), inject=None)
        self.layer = Layer(cards, weights, state, streams, 'draft.layers.0', spec.layers[0], hidden, eps)
        self.last = streams.read(weights, 'draft.read')

    def note(self, s, rows):
        """Behind the trunk, whose streams are s: the draft has to know K, V and the keys of the index for these rows."""
        x = self.streams.pass_on(self.entry.step(s, rows), None, self.layer.reads[0], rows)
        self.layer.mixer.note(x, follow(rows, -1))

    def chunk(self, room, y, after, rows, gates):
        """The same behind a chunk. Here a row has its own streams and the token behind it. room: the streams, which have not taken the last y yet.
        after: the tokens, gates: of the chunk."""
        room, y = self.entry.chunk(room, y, after, rows)
        gates.pass_on(room, y, self.of_chunk)
        self.layer.mixer.note(self.cards.gather(room.x, 2), rows)

    def propose(self, rows, depth):
        """uint32 [1, 1, most, depth]. rows: the tokens that come next, and their positions."""
        tt, found, s, at = self.cards.tt, [], self.entry.last(rows), follow(rows, -1)
        for d in range(depth):
            y = self.layer.step(s, self.streams.pass_on(s, None, self.layer.reads[0], at), at)
            found.append(self.head.pick(self.streams.pass_on(s, y, self.last, at, reduce=True), at))
            if d+1 < depth:
                at = follow(rows, d, found[-1])
                s = self.entry.again(s, at)
        return found[0] if depth == 1 else tt.concat(found, dim=3)


class Qwen4(Net):
    """Net of a model whose layers are described by `model`, a ModelSpec. of(model, table) makes the class for StepEngine. table: the rows of
    the n-grams on the host, nets/ngrams.py."""
    turns = back = tails = True     # the rows of images stand in time, rows and columns
    chunks = None                   # None: of 512, 2,048 and 4,096 rows, or on four cards 8,192, if the experts have four bits: what does not depend on the rows is less in a large one
    together = 2                    # layers of a chunk between two yields
    block, rounds = 4, True         # how deep the draft goes
    trace_bytes, ring = 256 << 20, 64 << 10
    brought = 204 << 10             # bytes of L1 on every core for weights that the memory brings to several cards before their turn. 0: the cores read all.
                                    # Two cards need that much
    left = None                     # the streams of the last step and its rows, for behind()

    @classmethod
    def of(cls, model, table=None, **options):
        """options: other values for `widths`, `block` and the like. Without the table it can say how much it needs."""
        return type(cls.__name__, (cls,), dict(dict(model=model, table=table, vocab=model.vocab, context=model.context), **options))

    def __init__(self, cards, weights, state):
        m, self.cards = self.model, cards
        cards.wired = True                      # of two cards and more
        if self.chunks is None:
            # Beside the weights of experts in eight bits the L1 has no room for what 8,192 rows need
            self.chunks = 512, 2048, max(4096, 2048*cards.n if weights.format('layers.0.experts.up') == 'bfp4' else 0)
        self.embed, self.streams = Embed(cards, weights), GatedStreams(cards, m.hidden, m.hc.rank, m.norm_eps)
        self.layers = [Layer(cards, weights, state, self.streams, f'layers.{l}', layer, m.hidden, m.norm_eps) for l, layer in enumerate(m.layers)]
        self.ngrams = {l: NGramLayer(cards, weights, f'layers.{l}.ngram', m.hidden, m.ngram.width, m.ngram.dilation, state, f'ngram.{l}',
                                     (*self.widths, *self.chunks), m.norm_eps) for l in m.ngram_layers}
        self.last = self.streams.read(weights, 'read')
        turned = self.block and Turned.of(weights)          # copies of the head, for the drafts and for steps, and the words of the drafts on the cores that have them in L1
        self.order = Order.of(cards, m.vocab, Draft.first, Draft.more) if turned else None
        self.head = Head(cards, weights, 'head', order=self.order)
        # The first projection of a mixer is on more cores than the other matrices, so there are two rings. Each holds the largest one that it gets, and the
        # one for the three others of a layer has what is left: then the memory brings them while the cards compute, and stands still while the experts are read.
        # One card has no sums, and what comes while a mixer computes makes that slower by more than it saves (8.5 ms a step, not 7.6, with both).
        if turned:
            few = Turned(cards, weights, Draft.first, Draft.more, rows=m.hidden//64, order=self.order and self.order.draft)
            turned = few, Turned(cards, weights, order=self.order, draft=few)
            self.head.use(turned[1])
        self.ahead, steps = None, {rows: self.events(us) for rows, us in TIMES[max(cards.n, 2)].items()}
        rooms = whole([e[0] for e in steps[1] if isinstance(e, tuple) and not isinstance(e, Own)])
        # On four cards the largest chunks need the last 4 KB
        if cards.n > 1 and (left := self.brought-(cards.n == 4)*(4 << 10)-sum(rooms.values())) >= 0:
            rooms[min(rooms)] += left
            if cards.n == 4 and cards.push and len(rooms) == 2 and len(self.layers) == 40 and self.layers[0].experts.formats[0] == 'bfp4':
                # Of the first 6.55 us the router and the shared expert need 4.1. Resume the remaining pushes behind the experts' last read.
                us = TIMES[4][1]
                steps[1] = self.events(dict(us, experts=us['experts']._replace(lead=2.4)))
            self.ahead = Ahead(cards, steps, rooms, rings=len(rooms))
        self.gates = GatedChunk(cards, m.hidden, m.norm_eps, early=3 if cards.n == 1 else 2) if self.chunks else None
        self.drafts = Draft(cards, weights, state, m.draft, self.streams, m.hidden, m.norm_eps, self.gates, turned) if self.block else None
        if self.drafts:
            self.head.use(self.drafts.copy)
            if self.drafts.head is not self.head.copy:
                # Beside the units of expert weights, the shared one and their buffers for eight rows (moe.room)
                self.draft_table = Tables(self.drafts.head.copy, self.head.copy) if turned else self.drafts.head, (776 if self.layers[0].experts.formats[0] == 'bfp4' else 900) << 10
        # Of a chunk: what the parts read in it, what outlives a yield, and the tokens behind its rows
        self.of_chunk = [self.gates.read(weights, f'layers.{l}.{part}_read') for l in range(len(m.layers)) for part in ('mixer', 'moe')] if self.chunks else ()
        self.rooms = {n: self.gates.room(n//cards.n) for n in self.chunks}
        for layer in self.layers if self.chunks else ():
            layer.mixer.widen()
        for n in self.chunks:
            moe.tables(cards, n, self.layers[0].experts.shape)
        self.after = {n: self.embed.tokens(n) for n in self.chunks} if self.block else {}
        if self.chunks:             # for tail(): the streams of its 32 rows, the last y for them, and what the head reads
            self.few, self.of_tail = self.gates.room(32), self.gates.read(weights, 'read')
            self.few_y = cards.put(np.zeros((1, 1, 32, m.hidden), 'f'), cards.tt.bfloat8_b)

    def events(self, us):
        """The programs of a step, for ahead.py."""
        found = [us['write']]
        for l, layer in enumerate(self.layers):
            found += [*([us['write'], us['grams']] if l in self.ngrams else []), *layer.events(us)]
        # The copy for turned inputs reads two thirds of what the one in four bits does
        last = [(self.head.copy.turn, us['mix']), us['head']._replace(reads=.67*us['head'].reads)] if isinstance(self.head.copy, Turned) else [us['head']]
        return [*found, (self.last, us['gated']), *last]

    def extra(self, room):
        """Copies of the experts, for chunks on several cards: then each card has all of some of them, and only their part of the work. If the KV keeps
        enough positions, some experts are on two cards, an eighth of all more on each: so the cards end at nearly the same time, whatever the text."""
        size = sum(t.buffer_num_pages()*t.buffer_page_size() for layer in self.layers for t in layer.experts.stores)
        if self.chunks and self.cards.n > 1 and size <= room:
            more = size+self.cards.n*size//8
            twice = self.cards.n*self.layers[0].experts.shape.experts//8 if more <= room else 0
            for layer in self.layers:
                layer.experts.divide(moe.Whole(self.cards, twice=twice))

    def follow(self, rows, runs):
        if not runs[0].text:                    # rows of a draft: its layer has no n-grams
            return
        def chunk(first, out, run=runs[0]):     # of a chunk, whose text can end before the last rows
            if (n := min(len(run.tokens)-first, len(out))) > 0:
                self.table.rows(run.text, run.start+first, n, out[:n])
        # The cards wait for those of a step. So all rows come in one read.
        grams = chunk if rows.chunk else self.table.rows_of([(run.text, run.start, len(run.tokens)) for run in runs])
        for layer in self.ngrams.values():
            layer.feed(rows, grams)
        if rows.chunk and self.block:           # The table of the draft layer has no rows for images: they are the token that stands for one.
            after = np.array([*runs[0].tokens[1:], *([] if runs[0].after is None else [runs[0].after])])
            self.embed.send(self.after[rows.most], np.where(after < self.vocab, after, self.model.vision.token if self.model.vision else 0))

    def begin(self, rows):
        """The layers in front of the first n-grams. Returns the streams, which have taken all of them."""
        if self.ahead:
            self.ahead.begin(next(most for most in TIMES[self.cards.n] if rows.most <= most))
        first = min(self.ngrams)
        s, x = self.streams.begin(self.embed.step(rows), self.layers[0].reads[0], rows)
        for l in range(first):
            x = self.streams.pass_on(s, self.layers[l].step(s, x, rows), self.layers[l+1].reads[0] if l+1 < first else None, rows, reduce=True)
        return s

    def step(self, rows, s=None):
        s, y = self.begin(rows) if s is None else s, None
        for l in range(min(self.ngrams), len(self.layers)):
            if l in self.ngrams:                # they go between the write and the read, which are one program elsewhere
                if y is not None:
                    self.streams.pass_on(s, y, None, rows, reduce=True)
                self.ngrams[l].step(s, rows)
                y = None
            y = self.layers[l].step(s, self.streams.pass_on(s, y, self.layers[l].reads[0], rows, reduce=True), rows)
        x = self.streams.pass_on(s, y, self.last, rows, reduce=True)
        self.left = s, rows, x
        if isinstance(self.head.copy, Turned):
            self.head.copy.take(x)
        return x

    def behind(self):
        left, self.left = self.left, None
        if isinstance(self.head.copy, Turned):
            self.head.copy.take(None)
        if left and self.drafts:
            self.drafts.note(*left[:2])

    def prefill(self, rows):
        cards, gates, kept, reads = self.cards, self.gates, self.rooms[rows.most], [*self.of_chunk, None]
        gates.begin(kept, self.embed.chunk(rows.token, rows.given, own=True), reads[0])
        for l, layer in enumerate(self.layers):
            last = self.drafts and l+1 == len(self.layers)          # then the draft layer reads the streams next, which lack the y of the experts alone
            y, before = layer.mix(kept.x, rows), None
            if last:
                gates.pass_on(kept, y, reads[2*l+1])
            else:                                                   # they take it with that of the experts, and are written once
                gates.peek(kept, y, reads[2*l+1])
                before = y
            y = cards.share(layer.experts.chunk(*layer.router.chunk(kept.x, rows, whole=True), rows, 'bfp8'))
            if l+1 in self.ngrams:
                gates.pass_on(kept, y, None, before)
                self.ngrams[l+1].chunk(kept.streams, rows)
                y = before = None
            if not last:
                gates.pass_on(kept, y, reads[2*l+2], before)
            if (l+1) % self.together == 0 and l+1 < len(self.layers):
                yield
        if self.drafts:
            end(cards, rows, [(y, self.few_y)])
            self.drafts.chunk(kept, y, self.after[rows.most], rows, gates)

    def tail(self, rows, chunk):
        """The head reads the streams behind the last layer. If there is a draft layer, they have not taken the last y."""
        kept = self.rooms[chunk.most]
        end(self.cards, chunk, [(kept.streams, self.few.streams), (kept.take, self.few.take)])
        self.gates.pass_on(self.few, self.few_y if self.drafts else None, self.of_tail)
        return last(self.cards, self.few.x, chunk, rows.tile, kept.x.shape[2])

    def logits(self, x):
        y = self.head._from_line(self.head.step(x))
        if y.shape[-1] > self.head.words:           # there are columns behind the words of this card
            y = self.cards.tt.slice(y, [0]*4, [1, 1, y.shape[2], self.head.words])
        return y

    def scores(self, x):
        return self.head.scores(x)

    def pick(self, x):
        return self.head.pick(x, self.left[1] if self.left and self.left[2] is x else None)

    def draft(self, rows, depth):
        return self.drafts.propose(rows, depth)
