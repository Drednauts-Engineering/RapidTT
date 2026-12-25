"""Mistral 5 Nano and Flash: their graph (Net in nn/engine.py).

A block is a mixer, linear or sparse attention, and a feed-forward part: experts and one that every row uses, a dense one, or none.
Three residual streams go through all blocks. The experts and their router read them before the mixer of their block has written, so the router
can work beside the mixer:

    x, z = mixer_norm(streams), mlp_norm(streams)       every norm is of a mix of the streams with shares of its own
    streams <- mixer(x)
    y = ffn_norm(streams)
    streams <- shared(y) + outof(norm(experts(into(z)))), or dense(y)

The draft block (multi-token prediction) is one more with sparse attention and experts. It has a plain residual, which starts from the last
rows h of the trunk and the embeddings of the tokens that follow them: token(token_norm(e)) + hidden(hidden_norm(h)). Its own last
rows are the h of the next proposal. For a row of the draft only the keys and values of the rows before count. So the trunk makes them
for all rows that go through it, and the draft computes one row of each sequence at a time.

tools/convert/mistral5.py names the matrices. On n cards a mixer has 1/n of its heads and a feed-forward part 1/n of its inner values, so
what they give is a part of a sum. The streams, the router, and what goes into the experts and comes out of them are the same on all cards.

A chunk has many rows, and the cards divide them: each has the streams of its own rows. The linear attention and the experts are divided as in a step.
They get the rows of all cards, and what they give is added up on the card that has the row. So do the other feed-forward parts, if the cards have no
room for their whole matrices. Otherwise each card computes its own rows alone. The sparse attention always divides the rows (nn/lookup.py). The
products are loose (nn/matrix.py): behind a text read so the KL is the same (.0110, and .0112 without).

A long chunk has several parts of 2,048 rows. In every block one after the other goes through the mixer, but the experts compute for all of them
together: whoever is needed is read once, from the RAM too, and that takes about as long for all parts as for one.
"""
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from ..nn import delta, lookup, moe, tiers
from ..nn.ahead import Ahead, Busy, Own, largest, with_experts
from ..nn.delta import Delta
from ..nn.early import Early
from ..nn.embed import Embed
from ..nn.engine import Net
from ..nn.head import Head, Order, Tables, Turned
from ..nn.last import last
from ..nn.launch import Apart, together
from ..nn.lookup import Lookup
from ..nn.matrix import Block as Of, Matrix
from ..nn.moe import Experts, Router
from ..nn.next import Before, follow
from ..nn.rows import Rows
from ..nn.streams import Read, Streams
from ..nn.weights import TILE_BYTES, Fewer
from ..spec.model import LinearAttention, Mixture

ENGINE = 48 << 20                   # bytes of GDDR on every card that nobody else counts: 3 MB of the engine, and holes that the encoder leaves behind it
FED = 2                             # among the lines of a chunk: what the feed-forward part reads. 0 and 1: what the next block does
ONE = 1., 0., 0.                    # of the three streams: the draft block has only the first
# The us of the programs of a step of Nano on so many cards, for one row, for up to 8, 16 and 32, with their weights in the ring (nets/qwen4.py has more of
# this). beside: the recurrence with the router, router: that alone. sums: over the cards, and the streams. first: what comes before the first block
TIMES = {4: {
    1: dict(first=15., mix=8.9, recur=9.8, beside=Own(11., 2.), router=Own(11., 1.5), ask=Own(13.5, 4.6), index=Own(8.6, 2.5), write=3.3, look=Own(13., 9.4), out=2.4, sums=6.6, up=5., experts=Own(9.5, 6.5),
            norm=5.8, down=3.8, dense=7., head=Own(250., 0.)),
    8: dict(first=30., mix=9.4, recur=Own(9., 5.), beside=Own(18., 9.), router=Own(12., 7.), ask=Own(13.5, 4.7), index=Own(8.6, 2.5), write=4.3, look=Own(20., 15.), out=2.6, sums=7.7, up=5., experts=Own(85., 13.),
            norm=6.3, down=3.8, dense=7., head=Own(251., 0.)),
    16: dict(first=50., mix=11., recur=Own(16., 8.), beside=Own(20., 10.), router=Own(15., 15.), into=Own(6.5, 3.), ask=Own(13.5, 4.9), index=Own(8.6, 4.6), write=5.5, look=Own(20., 13.), out=3.5, sums=12., up=8., experts=Own(133., 25.),
             norm=10., down=4.6, dense=9., head=Own(255., 0.)),
    32: dict(first=90., mix=14., recur=Own(25., 12.), beside=Own(30., 12.), router=Own(18., 26.), into=Own(6.5, 3.3), ask=Own(13.5, 4.9), index=Own(8.6, 4.6), write=6.7, look=Own(20., 11.), out=4.4, sums=16., up=10.8, experts=Own(226., 32.),
             norm=13., down=5.4, dense=10., head=Own(260., 0.))}}
TIMES[2] = {rows: dict(us, sums=us['sums']-1., ask=Own(19., 4.6), experts=Own(2*us['experts'].reads, us['experts'].rest), head=Own(2*us['head'].reads, 0.),
                       recur=us['recur']+1.8 if rows == 1 else Own(2*us['recur'].reads, us['recur'].rest)) for rows, us in TIMES[4].items()}
PLAIN = ONE, ONE, ONE, *((1., 1., 1.),)*4
BESIDE = 9.4                        # the us in which the memory brings the matrices of a router and of the product beside it, if a card has all of them (early.py)


class Part(namedtuple('Part', 'rows streams lines behind')):
    """Of a chunk: the table of its rows, and what outlives a yield, in memory of its own: the streams, what is read of them, and the tokens behind its own."""
    def out(self, reads, first=0):
        """Where the lines of these reads stand."""
        return [self.lines[first+i, r.format] for i, r in enumerate(reads)]


def do(part, rows, *args):
    """A part of nn/ has a program for steps and one for chunks."""
    return (part.chunk if rows.chunk else part.step)(*args)


def mixer(cards, weights, name, part, hidden, eps, state, between, brought, early_out=False):
    if isinstance(part, LinearAttention):
        shape = delta.Shape(hidden, part.key_heads, part.heads//part.key_heads, part.key_dim, part.value_dim, part.updates, part.conv,
                            part.gate, part.norm_first, part.fade, eps)
        return Delta(cards, weights, name, shape, state, loose=True, last=True, brought=brought, early_out=early_out)
    shape = lookup.Shape.of(part, hidden)
    # Only Nano (4 index heads) has been measured with a product of its own for the index, and only for the ring this is faster
    return Lookup(cards, weights, name, shape, state, loose=True, chunks=between, apart=brought and shape.index_heads == 4)


class Norm:
    """The RMS norm of a line, or of the rows of a chunk, for a product."""
    def __init__(self, cards, weights, name, eps, between):
        scale = weights.values(name)[0]
        self.streams = Streams(cards, len(scale), eps=eps)
        self.read = Read(ONE, self.streams.scale(scale), between)

    def step(self, x, rows=None, reduce=False):
        """reduce: x is this card's part of a sum"""
        return self.streams.norm(x, self.read, rows, reduce)


def shape_of(part, hidden):
    """That of the experts of a Mixture."""
    return moe.Shape(hidden, part.experts, part.top_k, part.expert.inner, part.latent, part.expert.gated, part.expert.activation, part.score, part.bias,
                     part.scale)


class Chosen:
    """The experts that the router chooses, up to the norm of their sum. They have to be loaded when all else is on the cards."""
    def __init__(self, cards, weights, name, part, hidden, eps, between, streams=None):
        self.shape = shape_of(part, hidden)
        self.cards, self.weights, self.name, self.router = cards, weights, name, Router(cards, weights, name, self.shape)
        self.early, self.into = Early(cards, weights, name, self.router, streams), Matrix(cards, weights, Of(name+'.into', None), loose=True)
        self.norm = Norm(cards, weights, name+'.norm', eps, between)

    def load(self, homes=None):
        self.homes, self.experts = homes, Experts(self.cards, self.weights, self.name, self.shape, homes=homes)

    def look(self, z, rows):
        """What step() needs of the line that the experts read."""
        return self.early.step(z, rows, self.experts)[:2]

    def step(self, chosen, z, rows, mix=None):
        y = self.experts.step(z, chosen, rows)
        if mix and y.dtype == self.cards.tt.float32 and self.cards.exchange.fits(y):
            # Flash: the two sums, norm and down give 22 to 26 us. Leave the buffers of down; its inputs and weights are free again for the router.
            y = self.cards.exchange.sum(y, rows, lambda: mix.expect(blocks=25, beside=144 << 10))
            return self.norm.step(y, rows)
        return self.norm.step(y, rows, reduce=True)


# While a block computes: the experts of a later block live in RAM, and its router reads the streams as soon as the mixer of this one has written (Router.step). chosen:
# these experts. read: what the router reads. Of the experts that it chooses then 80 % are the right ones, and 61 if a block with only a mixer comes between (computed, Flash)
Soon = namedtuple('Soon', 'chosen read')


class Block:
    next_mix = None                     # the matrix for which this block asks during one of its sums

    def __init__(self, cards, weights, state, streams, name, layer, shares, eps, between='bfp8', brought=False, early_out=False):
        """shares: a number for each stream, for every read and write, as tools/convert/mistral5.py orders them. between: Mistral5.between.
        brought: the memory will bring what weights it can (events())."""
        ffn, hidden, routed = layer.ffn, streams.width, isinstance(layer.ffn, Mixture)

        def read(i, norm, format):
            return Read(shares[i], streams.scale(weights.values(f'{name}.{norm}_norm')[0]), format)
        self.cards, self.streams, self.divided, self.whole = cards, streams, False, None
        self.early_out = early_out
        self.mixer = mixer(cards, weights, name+'.mixer', layer.mixer, hidden, eps, state, between, brought, early_out)
        # The router and the index of the sparse attention read BF16
        self.reads, self.mixed = [read(0, 'mixer', between if isinstance(layer.mixer, LinearAttention) else 'bf16')], shares[3:5]
        self.up = self.chosen = None
        if not ffn:
            return
        self.then, self.fed = [read(2, 'ffn', 'bf16' if routed and not ffn.early else between)], shares[5:7]
        dense, part = (name+'.shared', ffn.shared) if routed else (name+'.dense', ffn)
        self.names = [dense+'.up', dense+'.down']
        if routed:
            if ffn.early:
                self.reads.append(read(1, 'mlp', 'bf16'))
            # A sum over the cards comes behind an early router, and can bring each card the parts of the experts' input that the others make
            self.chosen = Chosen(cards, weights, name+'.mlp', ffn, hidden, eps, between, streams if ffn.early else None)
            self.names.append(name+'.mlp.outof')        # it reads what the experts give: one product with `down`, one sum
        up, *down = self.names
        self.parts = (up, dict(act=part.activation, loose=True, chunks=between)), ([[Of(name, 'inputs')] for name in down], dict(loose=True))
        (above, ups), (below, downs) = self.parts
        self.down = Matrix(cards, weights, below, deep=True, **downs)
        self.up = Matrix(cards, weights, above, **ups, **(dict(deep=True, cores=self.down.runs[0].cores) if brought else {}))

    def events(self, us, rows, brought=0.):
        """The programs of a step with so many rows, for ahead.py. us: TIMES. brought: Experts.brought"""
        routed, linear, early = self.chosen, isinstance(self.mixer, Delta), len(self.reads) > 1
        split = not linear and self.mixer.index             # what the index gets, then q and kv from the ring (Lookup.index_first)
        if split and self.cards.n == 2 and rows == 1:
            # Enough time for two visits of down. For more rows the memory brings the first units of the experts instead.
            us = dict(us, experts=us['experts']._replace(lead=6.))
        if brought and early:                               # the memory brings the matrices of the router, too, and does not stand still for the recurrence beside it
            us = dict(us, router=us['router'].rest+9.)
            us['beside'] = us['router']+1.
        elif early and isinstance(us['router'], Own):       # the cores read them themselves, and a card may have only a part of one
            more = us['router'].reads*(1-routed.early.part)
            us = dict(us, router=us['router']._replace(reads=us['router'].reads-more, rest=us['router'].rest+more))
        asked = [us['index'], (self.mixer.mix, us['mix'])] if split else [us['ask']]
        mixing = [(self.mixer.mix, us['mix']), us['recur']] if linear else [*asked, us['write'], us['look']]
        look = [us['router']] if routed else []
        if early and routed.homes:
            mixing, look = [*look, *mixing], []
        elif early and self._apart(SimpleNamespace(most=rows)):
            mixing, look = [mixing[0], us['beside']], []        # the router beside the recurrence
        found = [*mixing, (self.mixer.out, us['out']), us['sums']]
        if brought and early:                               # beside the product `leaves` if the router comes behind the mixer, or else before everything
            found.insert(next(i for i, e in enumerate(found) if isinstance(e, tuple) and e[0] is self.mixer.leaves) if look else 0, Busy(BESIDE*routed.early.part))
        if early:
            found[-1:-1] = look
        if not self.up:
            return found
        up, down = ('up', 'down') if routed else ('dense', 'dense')
        found = [*found, *(() if early else look), (self.up, us[up]), *([us['experts'], us['norm']] if routed else []), (self.down, us[down]), us['sums']]
        if brought and routed:
            of = [i for i, e in enumerate(found) if any(e is us[name] for name in ('beside', 'router') if name in us)]
            found = with_experts(found, of[0], next(i for i, e in enumerate(found) if e is us['experts']), brought)
        return found

    def _apart(self, rows):
        """The number of cores of the recurrence and the rectangle of the router and `into`, if both fit."""
        if not isinstance(self.mixer, Delta):
            return
        heads, early = self.mixer.heads, self.chosen.early
        if rows.most <= 8:
            # Nano on two cards: leave five columns for the router. Five runs side by side, then at most three more.
            lanes = 5 if self.cards.n == 2 and heads == 12 and rows.most == 8 else rows.most
        else:                                           # with fewer than eight runs side by side it would take longer than one after the other
            lanes = min(early.spare(rows)//heads, rows.most)
            if lanes < 8:
                return
        if apart := early.cores(rows, lanes*heads):
            return lanes*heads, apart

    def divide(self, weights, whole):
        """From now on every card has its own rows of a chunk. whole: it gets the whole matrices of the feed-forward part, and of the last product of a
        linear attention."""
        self.divided = True
        if whole and isinstance(self.mixer, Delta):
            self.mixer.widen()
        if self.up and whole:
            self.whole = [Matrix(self.cards, weights, blocks, whole=True, **how) for blocks, how in self.parts]

    def _all(self, x):
        return self.cards.gather(x, 2) if self.divided else x

    def _sum(self, y, rows):
        return self.cards.share(y) if self.divided else self.cards.sum(y, rows)

    def chunk(self, parts, lines, reads):
        """step() for a chunk, a generator: wherever it yields, all that it needs later is in the memory of the parts. lines: for each of the parts what
        self.reads asks for, and at the end what `reads` of the next block asks for."""
        chosen, early, table, every = self.chosen, len(self.reads) > 1, None, [None]*len(parts)
        if early:                                       # experts from RAM have the time of the mixer, too, to come
            every, table = self._choose([z for _, z in lines], parts, [x for x, _ in lines])
        for i, part in enumerate(parts):
            lines[i], every[i] = self._mix_chunk(lines[i], every[i], part, reads), None
            yield
        if not self.up:
            return
        if chosen:
            z = [line[1] if early else part.out(self.then, FED)[0] for line, part in zip(lines, parts)]
            table = table or self._choose(z, parts, [None]*len(parts))[1]
            chosen.experts.compute([self._all(chosen.into.chunk(a)) for a in z], table)
            yield
        for i, part in enumerate(parts):
            lines[i] = self._feed(part, table, i, reads)
            yield

    def _choose(self, zs, parts, beside):
        """The experts of all rows, from what the router reads of those that this card has. beside: for each part what the mixer reads of these, or None. The
        wires bring the rows of the other cards while the router works. Returns them, and the experts."""
        rows, every, made = [part.rows for part in parts], [], []
        for z, table, x in zip(zs, rows, beside):
            whole, choices = (None, self.chosen.router.chunk(z, table)) if x is None else self.chosen.router.chunk(z, table, beside=x)
            every.append(whole)
            made.append(choices)
        return every, self.chosen.experts.pairs(made, rows)

    def _mix_chunk(self, lines, every, part, reads):
        """The mixer. every: what it reads, of all rows, if they have come already. Returns the lines that are read next, or these if there is a feed-forward
        part."""
        x, alone = lines[0], isinstance(self.mixer, Lookup) or self.mixer.whole             # then it gives the rows of this card, not a part of a sum
        y = self.mixer.chunk(self._all(x) if every is None else every, part.rows, x)
        if not alone:
            y = self._sum(y, part.rows)
        if not self.up:
            return self.streams.pass_on(part.streams, y, *self.mixed, reads, part.out(reads))
        self.streams.pass_on(part.streams, y, *self.mixed, self.then, part.out(self.then, FED))
        return lines

    def _feed(self, part, table, i, reads):
        """The feed-forward part for part i. table: of its experts, if it has some."""
        (up, down), more, (x,) = self.whole or (self.up, self.down), [], part.out(self.then, FED)
        if table:
            more = [self.chosen.norm.step(self._sum(self.chosen.experts.gather(table, i), part.rows))]
        if self.whole:
            y = down.chunk(up.chunk(x), *more)
        else:                                           # this card has a part of the inner values, for all rows
            y = self._sum(down.chunk(up.chunk(self._all(x)), *map(self._all, more)), part.rows)
        return self.streams.pass_on(part.streams, y, *self.fed, reads, part.out(reads))

    def _mix(self, lines, rows):
        """What the mixer gives, and Chosen.look() of the experts if they are early."""
        if len(lines) == 1:
            return self.mixer.step(lines[0], rows), None
        if self.chosen.homes:                           # experts from RAM have the time of the mixer, too, to come
            look = self.chosen.look(lines[1], rows)
            # Flash has no ring of matrices. Do not compete with the 25 MB of mix: ask for expert weights beside the recurrence, if it leaves the last core.
            if self.cards.n > 1 and self.cards.ahead and self.cards.ahead.mail:
                m, experts = self.mixer, self.chosen.experts
                if isinstance(m, Delta) and min(m.heads*rows.most, 110//m.heads*m.heads) < 110:
                    if self.cards.n == 4 and 1 < rows.most <= 8 and m.mix.pushed:
                        del lines[1]                  # fit the result above the weights of mix, leaving one space for the experts and down
                    p = m.mix.step(lines[0])
                    with together(self.cards):
                        y = m.recur(p, rows)
                        experts.post(look[0], rows)
                    return m.out.step(y), look
                y = m.step(lines[0], rows)
                experts.post(look[0], rows)
                return y, look
            return self.mixer.step(lines[0], rows), look
        others, apart = self._apart(rows) or (0, None)
        # The router comes some time behind this product. Meanwhile the memory brings what that reads, if it can.
        behind = self.mixer.mix if apart else self.mixer.leaves
        expect = (lambda: self.chosen.early.expect(rows, others, behind)) if self.chosen.experts.asks(rows.most) else None
        if not apart:
            return self.mixer.step(lines[0], rows, expect), self.chosen.look(lines[1], rows)
        p = self.mixer.mix.beside(lines[0], expect)
        free = Apart.block(others, apart.all, apart.period)
        with together(self.cards):
            *look, told = self.chosen.early.step(lines[1], rows, self.chosen.experts, apart, self.mixer.of(free, rows))
            y = self.mixer.recur(p, rows, free, told)
        return self.mixer.out.step(y), look

    def step(self, s, lines, rows, reads, soon=None):
        """Consumes lines, the list that self.reads asks for. s, the streams, moves on. Returns what `reads` of the next block asks for. soon: a Soon, or None"""
        y, look = self._mix(lines, rows)
        ask = self.cards.n > 1 or self.early_out and rows.most == 1
        if self.up:
            # The router of a later block has cores beside `up`. With 32 rows it needs more than there are, and a program of its own, which for fewer takes longer than it brings
            apart = soon and self.up.spare(soon.chosen.router.cores(rows))
            soon = soon if apart or rows.most > 8 else None
            x, *ahead = self.streams.pass_on(s, y, *self.mixed, [*self.then, *([soon.read] if soon else [])], rows=rows, reduce=True,
                                             beside=look[1] if look and isinstance(look[1], moe.Parts) else None)
            if self.chosen and not look:                    # not early: they read what the shared expert reads. Those from RAM can come beside `up`
                look = self.chosen.look(x, rows)
            if soon and not apart:
                soon.chosen.router.step(*ahead, rows, soon.chosen.experts, soon=True)
            with together(self.cards):
                # The memory brings `down` while the experts work: their cores ask for less than it gives, and those of `down` have nothing else to wait for
                brings = ask and look and not apart and self.up.spare(1) and self.down.expect(later=self.up.reading, beside=self.chosen.experts.others(rows))
                parts = [self.up.step(x, narrow=bool(apart or brings))]
                if apart:
                    soon.chosen.router.step(*ahead, rows, soon.chosen.experts, apart, soon=True)
            if look:
                mix = self.next_mix if brings and self.cards.n == 4 and rows.tile == 8 else None
                parts.append(self.chosen.step(*look, rows, mix))
            y = self.down.step(*parts)
            if ask and self.next_mix:
                del parts, x, ahead, look           # free both sides of the hole left by the first expert weights
        # On Flash the sum gives 7.5 or 8.8 us for blocks of 415 KB. On one card of Nano there is no exchange and each block is 664 KB.
        def expect():
            blocks = (1 if self.cards.n == 1 else 6)+len(reads)
            self.next_mix.expect(blocks=blocks, beside=(512 if rows.tile == 8 else 960) << 10)
        late = ask and self.next_mix and not self.next_mix.pushed
        return self.streams.pass_on(s, y, *(self.fed if self.up else self.mixed), reads, rows=rows, reduce=True, expect=expect if late else None)


class Draft:
    def __init__(self, cards, weights, state, spec, embed, hidden, eps, between, order=None):
        self.cards, self.embed, self.streams = cards, embed, Streams(cards, hidden, eps=eps)
        self.head = Head(cards, weights, 'draft.head', order=order and order.draft)     # the first half of the tokens in fewer bits: every proposal reads all of it
        if Turned.of(weights):                              # or a third of that, and then a few columns
            self.head.use(Turned(cards, weights, weights.shape('draft.head')[1], rows=hidden//64, order=order and order.draft))
        self.token_norm, self.hidden_norm = (Norm(cards, weights, f'draft.{x}_norm', eps, between) for x in ('token', 'hidden'))
        self.into = Matrix(cards, weights, [[Of('draft.token', 'inputs')], [Of('draft.hidden', 'inputs')]], loose=True)
        # In eight bits the memory needs 16 us more on two cards for these three. Of the tokens of a step that costs .1 % (measured: 6,162 rows of nine texts, 1.859 and 1.857 tokens a step). In the
        # shared expert it would be .3 %, in what the draft starts from .8, and for the draft of Qwen4 as much as it saves, 1 %.
        few = Fewer(weights, [f'draft.layers.0.mixer.{m}' for m in ('q', 'kv', 'out')])
        self.block = Block(cards, few, state, self.streams, 'draft.layers.0', spec.layers[0], PLAIN, eps, between)
        self.last = [Read(ONE, self.streams.scale(weights.values('draft.norm')[0]))]
        self.before = Before(cards, hidden, state, 'draft.hidden')

    def start(self, e, h, rows):
        """What its residual starts from."""
        return self.cards.sum(do(self.into, rows, self.token_norm.step(e), self.hidden_norm.step(h)), rows)

    def note(self, e, h, rows):
        """Behind the trunk: what the draft has to know of these rows. e: the embeddings of their tokens in a step, and of the tokens after
        them in a chunk. h: the last rows."""
        if not rows.chunk:                              # a token and the row before it make a row of the draft, at the position before
            h, rows = self.before.step(h, rows), follow(rows, -1)
        else:
            self.before.chunk(h, rows)
        self.block.mixer.note(self.streams.norm(self.start(e, h, rows), self.block.reads[0]), rows)

    def propose(self, rows, depth):
        """uint32 [1, 1, most, depth]. rows: the tokens that come next, and their positions."""
        tt, found, h, at = self.cards.tt, [], self.before.last(rows), follow(rows, -1)
        for d in range(depth):
            s, lines = self.streams.begin(self.start(self.embed.step(at), h, at), self.block.reads)
            h, = self.block.step(s, lines, at, self.last)
            found.append(self.head.pick(h, at))
            if d+1 < depth:
                at = follow(rows, d, found[-1])
        return found[0] if depth == 1 else tt.concat(found, dim=3)


class Mistral5(Net):
    """Net of a model whose blocks are described by `model`, a ModelSpec: of(model) makes the class for StepEngine."""
    trace_bytes, ring = 128 << 20, 64 << 10
    rounds = True                   # the draft block computes one proposal after the other
    left = None                     # the embeddings of the last step, its last line and its rows, for behind()
    tails = True
    chunks = None                   # rows of the programs that read long prompts. None: 2,048 and 4,096, for which the experts are read as often. If they
                                    # live in the RAM of the hosts, 8,192 as well: what a chunk needs from there is nearly the same for more rows
    part = 2048                     # rows of a chunk that go through a mixer at a time
    together = 6                    # so many pieces of a block between two yields: its mixer and its feed-forward part for each part, and its experts
    between = 'bfp8'                # the format in a chunk of what only a product reads next. bf16: twice as much to move, and a KL lower by .0005
    wired = True                    # whether nn/wire.py brings the rows of a chunk from card to card, or TT-NN
    brought = None                  # bytes of L1 on every core for weights that the memory brings before their turn (nn/ahead.py): with 140 KB a step of one
                                    # sequence takes a tenth less, and the chunks have room beside it. 0: the cores read all of them. None: that, if there
                                    # are several cards and no experts in RAM. With them a step takes 3 % less, but a long prompt 3 to 5 % more
    usage = None                    # [layers with experts, experts]: how often a workload chose each. It decides who stays on the cards. If it is
                                    # None and they do not all fit, the set of the weights can have it: usage.npy

    @classmethod
    def of(cls, model, **options):
        """options: other values for `widths`, `chunks`, `block` and the like."""
        return type(cls.__name__, (cls,), dict(dict(model=model, vocab=model.vocab, context=model.context, block=model.draft.depth), **options))

    @classmethod
    def experts(cls):
        """[(name, moe.Shape)] of all layers that have some."""
        m = cls.model
        parts = [(f'layers.{i}.mlp', layer.ffn) for i, layer in enumerate(m.layers)]+[('draft.layers.0.mlp', layer.ffn) for layer in m.draft.layers if cls.block]
        return [(name, shape_of(part, m.hidden)) for name, part in parts if isinstance(part, Mixture)]

    @classmethod
    def require(cls, weights, hosts, cards, beside=0):
        tiers.require(weights, cls.experts(), hosts, cards, beside, cls.chunks != ())

    def __init__(self, cards, weights, state):
        self.cards, m, large = cards, self.model, self._too_large(cards, weights)
        cards.wired = self.wired
        if self.chunks is None:
            self.chunks = (self.part, 2*self.part, *([4*self.part] if large else []))
        if self.brought is None:
            self.brought = 0 if large else 140 << 10
        # Where the experts do not fit, all that a step hardly needs makes room for them, if the RAM has some
        self.image_ram = tiers.ram_left(weights, self.experts(), cards.hosts)-weights.size('embed')*cards.per_host//cards.n if large else 0
        self.embed = Embed(cards, weights, divided=True, ram=self.image_ram > 0)
        if self.block and Turned.of(weights):                # then the head has the words of the drafts on the cores that have them in L1, and so has its copy
            self.order = Order.of(cards, m.vocab, weights.shape('draft.head')[1])
        self.streams, self.head = Streams(cards, m.hidden, eps=m.norm_eps), Head(cards, weights, 'head', order=self.order)
        brought = bool(self.brought) and cards.n > 1        # on several cards the memory has nothing to do for half of a step
        early_out = cards.n == 1 and m.hidden == 3072 and cards.push and weights.format('head') == 'bfp4'
        self.blocks = [Block(cards, weights, state, self.streams, f'layers.{i}', layer, weights.values(f'layers.{i}.streams'), m.norm_eps,
                             self.between, brought, early_out) for i, layer in enumerate(m.layers)]
        for block in self.blocks if self.chunks else ():
            if isinstance(block.mixer, Lookup):
                block.mixer.widen()                         # before anybody asks how much memory is left
        self.last = [Read(weights.values('read')[0], self.streams.scale(weights.values('norm')[0]))]
        self.reads = [*(b.reads for b in self.blocks), self.last]
        self.drafts = Draft(cards, weights, state, m.draft, self.embed, m.hidden, m.norm_eps, self.between, self.order) if self.block else None
        if self.drafts and m.hidden == 3072:
            # Nano: with less than this the index (on four cards 677 KB with what is there beside it), or two units of expert weights and the recurrence beside them (on two 561) get less than they take
            self.draft_table = self.drafts.head.copy or self.drafts.head, (680 if cards.n == 4 else 640) << 10
        elif self.drafts and m.hidden == 5632 and cards.n == 4:       # Flash: 578 KB for eight rows. Only the first part of the head fits beside them
            self.draft_table = self.drafts.head, 640 << 10
        chosen = [b.chosen for b in (*self.blocks, *([self.drafts.block] if self.drafts else [])) if b.chosen]
        sizes = {(min(n, self.part), i) for n in self.chunks for i in range(-(-n//self.part))}      # the rows of a part, and its number
        lines = {(i, r.format) for reads in self.reads for i, r in enumerate(reads)} | {(FED, r.format) for b in self.blocks if b.up for r in b.then}
        self.by_rows = cards.n > 1 and bool(self.chunks)        # the cards divide the rows of a chunk
        if self.by_rows and any(n % (64*cards.n) for n, _ in sizes):               # pages of the router's choices
            raise ValueError(f'{cards.n} cards cannot divide the parts of chunks of {self.chunks} rows')
        if any(n > self.part and n % self.part for n in self.chunks):
            raise ValueError(f'a chunk of more than {self.part} rows is a multiple of it, not one of {self.chunks}')

        def room(n):                                    # all but the first one of a Part
            mine = n//cards.n if self.by_rows else n
            return self.streams.room(mine), {at: self.streams.room(mine, 1, at[1]) for at in sorted(lines)}, self.embed.tokens(n) if self.block else None
        # What all chunks need stays on the cards. The experts get what is left beside it and beside the rest: what a chunk makes of them is the largest part
        self.rooms = {(n, i): room(n) for n, i in sorted(sizes)}
        # The tables of the parts of a chunk that has several, each with the rows of images that it gets: 23 MB for Flash. Who makes them with the first chunk
        # takes them from what is there for the programs, for the KV has all else by then
        given = m.hidden if state.beside else 0
        self.spreads = self.tables = {n: [Rows(cards, self.part, given=given) for _ in range(n//self.part)] for n in self.chunks if n > self.part}
        turned = Turned.of(weights)                             # the head in fewer bits
        few = Turned.bytes(weights, cards.n) if turned else weights.size('head.few')//cards.n if 'head.few' in weights.tensors else 0

        def copy():                                             # so pick() reads a third or half as much (nn/again.py)
            self.head.use(Turned(cards, weights, order=self.order, draft=self.drafts and self.drafts.head.copy) if turned else Head(cards, weights, 'head.few'))
            if turned and self.draft_table:
                self.draft_table = Tables(self.draft_table[0], self.head.copy), self.draft_table[1]
        if turned and large:                                    # before the experts take what is left: beside it there are holes
            copy()
            few = 0
        images = 2*given*sum(n for n in self.chunks if n not in self.tables)               # the same for the others: the engine makes their tables later
        reserve, shape = state.missing()+state.spare+ENGINE+images+few*large, chosen[0].shape
        if self.chunks:
            slices = moe.chunk_room(shape, [weights.format(chosen[0].name+'.down')], max(1, shape.inner//32//shape.columns//cards.hosts), moe.blocks(cards)).slices
            reserve += 2*shape.io*shape.chosen*slices*max(self.chunks)      # chunks of all sizes use the same memory
        self.homes = tiers.homes(cards, weights, [(c.name, c.shape) for c in chosen], self.usage, reserve=reserve, chunks=bool(self.chunks))
        for c in chosen:
            c.load(self.homes)
        self.soon = [None]*len(self.blocks)
        # Not if the cores of a step read some rows of `down` in the RAM: hardly any comes while the experts of a later block do, half of whom nobody wants then (measured)
        for i, (block, after) in enumerate(zip(self.blocks, self.blocks[1:])) if self.homes and not self.homes.often else ():
            for b in self.blocks[i+1 if after.up else i+2:][:1]:
                if block.up and b.chosen and len(b.reads) > 1:
                    self.soon[i] = Soon(b.chosen, b.reads[1])
        if few and (large if self.homes else few <= state.room()):              # some experts take their memory only in ready()
            copy()
        # Whether there is room for the whole matrices of the feed-forward parts, and of the last products of the linear attention
        names = [name for i, b in enumerate(self.blocks) for name in (*(b.names if b.up else ()), *([f'layers.{i}.mixer.out'] if isinstance(b.mixer, Delta) else ()))]
        whole = sum(TILE_BYTES[weights.format(name)]*np.prod(weights.shape(name))//1024 for name in names)
        fits = not self.homes and whole+reserve <= cards.room()
        self.ahead = None
        if brought:
            # The index and the recurrence beside the router need this space even when the draft head stays in L1.
            if cards.n == 4 and m.hidden == 3072 and chosen and chosen[0].experts.up == 320:
                self.brought = min(self.brought, 120 << 10)
            self.bring(self.brought)
        elif self.homes and (early_out or cards.n == 4 and m.hidden == 5632) and chosen[0].experts.facts():
            self.ahead = Ahead(cards, [], experts=chosen[0].experts)
            for block, after in zip(self.blocks, self.blocks[1:]) if cards.ahead and cards.ahead.mail else ():
                if isinstance(after.mixer, Delta) and after.mixer.mix.runs[0].formats == ('bfp4',):
                    block.next_mix = after.mixer.mix
        if self.by_rows:
            for block in self.blocks:
                block.divide(weights, fits)
        for n in sorted(self.chunks, reverse=True):
            chosen[0].experts.make_room(n)                      # for all layers. Then the KV takes what is left
        if self.homes:                                          # if that has all of its pages already nobody will call settle()
            self.homes.ready(start=not state.asked)

    def _too_large(self, cards, weights):
        """Whether the experts alone are more than the GDDR of all cards."""
        memory = cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.DRAM)
        chosen = [(f'layers.{i}.mlp.up', layer.ffn) for i, layer in enumerate(self.model.layers) if isinstance(layer.ffn, Mixture)]
        return sum(f.experts*tiers.bytes_of(shape_of(f, self.model.hidden), weights.format(name)) for name, f in chosen
                   ) > cards.n*memory.num_banks*memory.total_bytes_per_bank

    def lend_images(self, encoder):
        if self.homes and self.image_ram > 0:
            encoder.lend(self.homes, self.image_ram)

    def settle(self, state):
        if self.homes:
            self.homes.borrow(state.paged(), state.pages)
            if 'images' in self.homes.memory:
                self.homes.reserve()
            self.homes.start()
            self.lends = True

    def lend(self, count):
        self.homes.lend(count)

    def close(self):
        if self.homes:
            self.homes.close()

    def bring(self, room):
        """The memory brings the weights of steps into a ring of so many bytes on every core: those of the matrices that are on as many cores as most are."""
        us, experts = TIMES[min(self.cards.n, 4)], next((b.chosen.experts for b in self.blocks if b.chosen), None)
        brought = experts.brought if experts else 0.
        # With the copy for turned inputs a head reads .63 of what the one in four bits does
        last = (lambda us: [(self.head.copy.turn, us['up']), us['head']._replace(reads=.63*us['head'].reads)]) if isinstance(self.head.copy, Turned) else lambda us: [us['head']]
        steps = {rows: [us[most]['first'], *(e for b in self.blocks for e in b.events(us[most], rows, brought if brought and experts.asks(rows) else 0.)), *last(us[most])]
                 for rows in self.widths for most in [next(n for n in us if rows <= n)]}
        whole = [e[0] for e in steps[self.widths[0]] if hasattr(e, '__len__') and hasattr(e[0], 'runs') and len(e[0].runs[0].matrices) == 1]
        if whole:                                           # small models can have none for it
            cores = largest(whole)

            def itself(e):
                """What reads its weights itself, and then tells the memory to go on"""
                return Own(e[1], 0.) if isinstance(e, tuple) and not isinstance(e, Own) and not (e[0] in whole and e[0].runs[0].cores == cores) else e
            self.ahead = Ahead(self.cards, {rows: [itself(e) for e in events] for rows, events in steps.items()}, room, experts=experts)
            for b in self.blocks:
                if b.chosen:
                    b.chosen.experts.behind = b.up

    def step(self, rows):
        if self.ahead:
            self.ahead.begin(rows.most)
        e = self.embed.step(rows)
        s, lines = self.streams.begin(e, self.blocks[0].reads)
        for block, after, soon in zip(self.blocks, self.reads[1:], self.soon):
            lines = block.step(s, lines, rows, after, soon if rows.most > 1 else None)
        self.left = e, lines[0], rows
        if isinstance(self.head.copy, Turned):
            self.head.copy.take(lines[0])
        return lines[0]

    def behind(self):
        left, self.left = self.left, None
        if isinstance(self.head.copy, Turned):
            self.head.copy.take(None)
        if left and self.drafts:
            self.drafts.note(*left)

    def least(self, rows):
        return max(1, rows-self.part+1)                     # none of the parts can be empty

    def parts(self, rows):
        """A list of Part."""
        most = min(rows.most, self.part)
        return [Part(table, *self.rooms[most, i]) for i, table in enumerate(self.tables.get(rows.most, [rows]))]

    def feed(self, rows, runs):
        if not rows.chunk:
            if self.homes and self.homes.keep_images:
                self.homes.step()
            return
        run, = runs
        tokens = np.array([*run.tokens, *([] if run.after is None else [run.after])])
        for i, part in enumerate(self.parts(rows)):
            table, first, given = part.rows, i*self.part, None
            some = tokens[first:first+table.most+1]     # with the one behind them
            if table is not rows:
                if first >= len(run.tokens):
                    raise ValueError(f'{len(run.tokens)} rows for a chunk of {rows.most}: a part would have none')
                if (images := some[some >= self.vocab]).size:       # rows that come from the host: this part gets its own
                    given, some = run.given[images.min()-self.vocab:images.max()-self.vocab+1], np.where(some < self.vocab, some, some-images.min()+self.vocab)
                table.send([run._replace(start=run.start+first, tokens=some[:len(run.tokens)-first][:table.most].tolist(), given=given)])
            if part.behind is not None:
                self.embed.send(part.behind, some[1:])

    def all(self, x):
        """The rows of all cards, from those that each has of a part of a chunk."""
        return self.cards.gather(x, 2) if self.by_rows else x

    def prefill(self, rows):
        parts, done = self.parts(rows), 0
        lines = [self._begin(part) for part in parts]
        for block, after in zip(self.blocks, self.reads[1:]):
            for _ in block.chunk(parts, lines, after):
                done += 1
                if done % self.together == 0 and not self.homes:
                    yield
            if self.homes and done >= self.together:            # nobody works with experts here, so pages of the KV can come back before the next piece: lend()
                done = 0
                yield
        if self.drafts:
            for part, (h, *_) in zip(parts, lines):
                self.drafts.note(self.embed.chunk(part.behind, part.rows.given), self.all(h), part.rows)
        if self.homes:
            self.homes.end_chunk()

    def _begin(self, part):
        e = self.embed.chunk(part.rows.token, part.rows.given)
        return self.streams.begin(self.cards.part(e, 2) if self.by_rows else e, self.reads[0], part.streams, part.out(self.reads[0]))[1]

    def tail(self, rows, chunk):
        """The last row is in the last part of the chunk, and what the head reads of the streams there has not been moved."""
        part = self.parts(chunk)[-1]
        return last(self.cards, *part.out(self.last), part.rows, rows.tile)

    def logits(self, x):
        y = self.head._from_line(self.head.step(x))
        return self.cards.tt.slice(y, [0]*4, [1, 1, y.shape[2], self.head.words])           # without the columns behind the words of this card

    def scores(self, x):
        return self.head.scores(x)

    def pick(self, x):
        return self.head.pick(x, self.left[2] if self.left and self.left[1] is x else None)

    def draft(self, rows, depth):
        return self.drafts.propose(rows, depth)
