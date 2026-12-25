"""DFlash-2, a small model that drafts a block of tokens at once for a large one (spec/model.py: BlockDraft). On one card, two or four.

    flash = Flash(cards, weights, state, model, embed, head, residual)
    flash.read(i, tap, rows, angles)            # in every step, after layer model.draft.taps[i], for all i in turn: what the rows leave for the
                                                # drafts to come. tap: the residual, a line
    flash.read_chunk(rows, place)               # the same in a chunk, behind the last of these. place: attention.Place of the chunk
    words, logits, gates = flash.block(rows, angles)            # the rows of the step are blocks: a token, and noise behind it
    flash.walk(tokens, depth, words, logits, gates)             # on the host: the drafts

    text:   x = norm(taps into),  k, v = unit(x k) factors, x v                 of every layer, turned by the position: nn/context.py
    block:  x = embed[token] without the norm of the large model
            for every layer:
                y = norms[0](x);  x += conv[1](attention(conv[0](y)) out)       the rows of a block see each other and the text
                y = norms[1](x);  x += conv[1]((silu(z gate) * (z up)) down)    z = conv[0](y)
            y = norm(x)                                                         words: the best by the head of the large model
    walk:   the word w of the next row with the largest  logit + sum(before[last word] * (y hidden) * after[w]). The logit has no softcap here

A step reads the text for all of its rows, also for those that are taken back: the next ones at their positions write over them. The conversion
has the names and shapes of the weights (tools/convert/glimmer.py).
"""
from ctypes import c_int64, c_void_p
from dataclasses import replace

import numpy as np

from ..ops import backend

from .attention import Attention
from .context import Context
from .conv import Conv
from .matrix import Block, Matrix
from .residual import LongResidual, Residual


class Pieces:
    """A matrix of a set as n matrices, NAME/0, NAME/1..., each with its part of the inputs."""
    def __init__(self, weights, name, n):
        self.weights, self.name, self.n, self.format = weights, name, n, lambda _: weights.format(name)
        self.names = [f'{name}/{i}' for i in range(n)]

    def shape(self, _):
        inputs, outputs = self.weights.shape(self.name)
        return inputs//self.n, outputs

    def part(self, name, split=None, i=0, n=1):
        if split == 'outputs':
            raise ValueError('a piece has all outputs')
        return self.weights.part(self.name, 'inputs', self.names.index(name)*n+i, self.n*n)


class Flash:
    def __init__(self, cards, weights, state, model, embed, head, residual):
        """embed, head, residual: of the large model (nn/embed.py, nn/head.py, nn/residual.py)."""
        self.cards, self.spec, self.embed, self.head = cards, model.draft, embed, head
        eps, layers = (model.norm_eps, None), model.draft.layers
        # Of the text. Two of the taps at a time
        into, scale = Pieces(weights, 'draft.into', len(self.spec.taps)), weights.values('draft.into_norm')
        self.pairs = [[[Block(name, 'inputs')] for name in into.names[i:i+2]] for i in range(0, into.n, 2)]
        self.into, self.held = [Matrix(cards, into, pair, loose=True, chunks='bfp8') for pair in self.pairs], []
        self.sum, self.source = Residual(cards, scale, eps), (into, scale, eps)
        both = [(f'draft.{l}.mixer.k', f'draft.{l}.mixer.v') for l in range(len(layers))]
        self.text = Matrix(cards, weights, [name for pair in both for name in pair], loose=True)
        # Of a block
        self.residual = Residual(cards, np.concatenate([*(weights.values(f'draft.{l}.norms') for l in range(len(layers))), weights.values('draft.norm')]), eps,
                                 residual)
        self.layers = [Layer(cards, weights, state, l, layer.mixer, model.norm_eps) for l, layer in enumerate(layers)]
        self.at = [[self.text.at[name] for name in pair] for pair in both]
        self.context = Context(cards, [layer.mixer for layer in self.layers], model.norm_eps,
                               np.stack([weights.values(f'draft.{l}.mixer.norms')[1] for l in range(len(layers))]), self.at)
        self.gate = Matrix(cards, weights, Block('draft.hidden', None))
        self.before, self.after = (np.ascontiguousarray(weights.values(f'draft.{name}'), 'f') for name in ('before', 'after'))

    def lengthen(self, weights, chunks):
        """For read_chunk(). chunks: how many rows they can have. Every card has all of these matrices, for a tap has only the rows of the card."""
        tt, cards, (into, scale, eps) = self.cards.tt, self.cards, self.source
        self.wide = [Matrix(cards, into, pair, whole=True, loose=True, chunks='bfp8') for pair in self.pairs] if cards.n > 1 else self.into
        self.long = {}              # rows of a chunk -> the norm of the sum, and a place for every tap
        for n in (n//cards.n for n in chunks):
            tap = tt.TensorSpec(tt.Shape((1, 1, n, scale.shape[1])), tt.bfloat8_b, tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG)
            self.long[n*cards.n] = LongResidual(cards, scale, eps, n, keep=False), [tt.allocate_tensor_on_device(tap, cards.mesh) for _ in self.spec.taps]

    def read(self, i, tap, rows, angles):
        """rows: rows.Rows, angles: attention.Angles of the step."""
        self.held.append(tap)
        last = i+1 == len(self.spec.taps)
        if len(self.held) == 2 or last:                 # no more than two lines wait in L1
            y = self.cards.sum(self.into[i//2].step(*self.held), rows)
            z, self.held = self.sum.add(y, None, 0) if i > 1 else self.sum.begin(y, 0, rows), []
        if last:
            self.context.step(self.text.step(z), rows, angles)

    def read_chunk(self, rows, place):
        """All taps are in their places."""
        total, taps = self.long[rows.most]
        y = total.begin([matrix.chunk(*taps[2*j:2*j+2]) for j, matrix in enumerate(self.wide)], 0)
        y = self.text.chunk(self.cards.gather(y, 2))
        for layer, at in zip(self.layers, self.at):
            layer.mixer.keep(y, at, rows, place)

    def block(self, rows, angles):
        """For every row the best words and their logits, as the head gives them: uint32 and FP32 [1, 1, rows, candidates] in rows. And the gate of the
        pairs with the word before, the bits of BF16, [1, 1, rows, rank or more]. The first word of `more` in the table is the RMS of the
        embedding, with which the table of embeddings has been divided."""
        x, tt = self.residual, self.cards.tt
        z = x.begin(self.embed.step(rows), 0, rows, times=True)
        for l, layer in enumerate(self.layers):
            z = x.add(layer.attend(z, rows, angles), None, 2*l+1)
            z = x.add(layer.feed(z, rows), None, 2*l+2)
        gate = tt.to_layout(self.gate._from_line(self.gate.step(z)), tt.ROW_MAJOR_LAYOUT)
        return *self.head.top(z, self.spec.candidates), tt.bitcast(gate, tt.uint16)

    def walk(self, tokens, depth, words, logits, gates):
        """tokens: the first of each block. depth: how many rows stand behind it. The others: what block() gave, as NumPy arrays. Returns the
        drafts of each block."""
        first, out = np.array(tokens, '<i8'), np.empty((len(tokens), depth), '<i8')
        a = [np.ascontiguousarray(x).reshape(-1, x.shape[-1]) for x in (words, logits, gates)]
        if len(a[0]) < len(tokens)*(depth+1) or backend().rapid_nn_drafts(
                *(x.ctypes.data_as(c_void_p) for x in (self.before, self.after)), c_int64(len(self.after)), self.spec.rank,
                *(x.ctypes.data_as(c_void_p) for x in a[:2]), a[0].shape[1], a[2].ctypes.data_as(c_void_p), a[2].shape[1],
                first.ctypes.data_as(c_void_p), len(tokens), depth, out.ctypes.data_as(c_void_p)):
            raise ValueError('no drafts from these words')
        return out.tolist()


class Layer:
    def __init__(self, cards, weights, state, number, mixer, eps):
        at, self.cards = f'draft.{number}.', cards
        three = [Block(at+'mixer.'+name) for name in 'qkv']
        self.project, self.out = Matrix(cards, weights, three), Matrix(cards, weights, Block(at+'mixer.out', 'inputs'))
        # What goes into `down` is in BFP8: in BF16 it would not find room in the L1 of a single card
        self.up = Matrix(cards, weights, [at+'ffn.gate', at+'ffn.up'], act='swiglu', steps='bfp8')
        self.down = Matrix(cards, weights, Block(at+'ffn.down', 'inputs'))
        self.conv = {part: Conv(cards, weights, f'{at}{part}_conv') for part in ('mixer', 'ffn')}
        # A row sees `window` positions before it, and itself.
        self.mixer = Attention(cards, state, number, replace(mixer, window=mixer.window+1), eps, [self.project.at[b.name] for b in three],
                               factors=weights.values(at+'mixer.norms'))

    def around(self, part, y, rows, middle):
        conv = self.conv[part]
        change = conv.change(y)
        return conv.step(self.cards.sum(middle(conv.step(y, change, 0, rows)), rows), change, 1, rows)

    def attend(self, y, rows, angles):
        return self.around('mixer', y, rows, lambda y: self.out.step(self.mixer.step(self.project.step(y), rows, angles)))

    def feed(self, y, rows):
        return self.around('ffn', y, rows, lambda y: self.down.step(self.up.step(y)))
