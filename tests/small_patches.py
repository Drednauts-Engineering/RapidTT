"""rapidtt/nn/patches.py on the cards of tests/small_ttnn.py: its programs in NumPy, in FP32. They read the same streams of weights and the same
tables, and write in the same places."""
from contextlib import contextmanager
from itertools import groupby
from unittest.mock import patch

import numpy as np

from rapidtt.nn import patches
from rapidtt.nn.weights import TILE, TILE_BYTES, unpack
from tests.small_ttnn import Tensor, bits
from tests.vision_reference import gelu, gelu_tanh, silu, widen


class Stream:
    def __init__(self, cards, tiles, cast=0):
        self.tiles, self.at = tiles, 0
        self.format = next(f for f in (patches.FORMAT, patches.FINE) if TILE_BYTES[f] == tiles.shape[1])

    def matrix(self, inputs, outputs):
        """The next one of patches.columns() with so many tiles."""
        tiles = self.tiles[self.at:self.at+inputs*outputs]
        self.at += len(tiles)
        tiles = tiles.reshape(outputs//2, inputs, 2, -1).swapaxes(0, 1).reshape(inputs*outputs, -1)
        return unpack(tiles, self.format, (TILE*inputs, TILE*outputs))

    def begin(self):
        self.at = 0


class Part:
    def __init__(self, cards, shape, l1=0):
        self.cards, self.shape = cards, shape

    def steps(self, rows):
        return [(1, 1, 0, rows, 1)]

    def norm(self, x):
        s = self.shape
        x = x-x.mean(-1, keepdims=True) if s.centered else x
        return x/np.sqrt(np.square(x).mean(-1, keepdims=True)+s.eps)

    def times(self, x, stream, outputs, one=1):
        """x @ (the next matrix). one: the input of its bias, if there are any."""
        if self.shape.centered:
            x = np.concatenate([x, np.where(np.arange(TILE) < 2, one, np.zeros((len(x), 1)))], 1, dtype='f')
        return x @ stream.matrix(x.shape[1]//TILE, outputs)


class Start(Part):
    def run(self, pixels, places, x, stream, rows):
        s, n = self.shape, TILE*rows
        for card, (pixels, x) in enumerate(zip(pixels.parts, x.parts)):
            stream.begin()
            given = np.zeros((n, TILE*s.inputs), 'f')
            given[:, :TILE*s.pixels], given[:, -TILE] = pixels[0, 0, :n], 1
            if places:
                near = places.parts[card].reshape(-1, 4)[:n]
                share = widen(near >> 16)
                np.add.at(given, (np.arange(n)[:, None], TILE*s.pixels+(near & 0xffff).astype(int)), share)
            y = given @ stream.matrix(s.inputs, s.width)
            if s.norm:
                y = self.norm(y)
                for c in range(0, s.dim, 2*TILE):
                    y[:, c:c+2*TILE] = self.times(y[:, c:c+2*TILE], stream, 2)
            x[0, 0, :n] = y


class End(Part):
    def run(self, x, order, out, stream, rows):
        s, n = self.shape, TILE*rows
        for x, order, out in zip(x.parts, order.parts, out.parts):
            stream.begin()
            t = self.norm(x[0, 0, :patches.CELL*n]).reshape(n, -1)
            for (_, kind), outputs in zip(s.joins, s.outputs):
                t = np.concatenate([np.tile(np.arange(TILE) < 2, (n, 1)), t], 1, dtype='f') @ stream.matrix(1+t.shape[1]//TILE, outputs)
                t = {'gelu': gelu, 'gelu_tanh': gelu_tanh, None: lambda t: t}[kind](t)
            if s.last is not None:
                t = t/np.sqrt(np.square(t).mean(-1, keepdims=True)+s.last)
            order = order.ravel()[:n]
            out[0, 0, order[order != patches.NOBODY]] = bits(t[order != patches.NOBODY], 'uint16')


class Layer(Part):
    def run(self, x, a, turns, out, stream, rows):
        s, n, cards = self.shape, TILE*rows, len(x.parts)
        nothing = [None]*cards
        for card, (x, a, turns, *made) in enumerate(zip(*(t.parts if t else nothing for t in (x, a, turns, *(out or ()))))):
            stream.begin()
            x = x[0, 0, :n]
            if a is not None:
                x += self.times(a[0, 0, :n], stream, s.width)
                u = self.behind(x, stream, s.inside*(1+(s.activation == 'swiglu')))
                if s.activation == 'swiglu':
                    gate, u = np.moveaxis(u.reshape(n, -1, 2, TILE), 2, 0)
                    u = (silu(gate)*u).reshape(n, -1)
                else:
                    u = {'gelu': gelu, 'gelu_tanh': gelu_tanh}[s.activation](u)
                x += self.times(u, stream, s.width)
            if made:
                both = self.behind(x, stream, 2*s.wide).reshape(n, s.heads, 2, s.head).transpose(2, 1, 0, 3)
                a, b, c, d = both[..., ::2], both[..., 1::2], turns[0, 0, :n, ::2], turns[0, 0, :n, 1::2]
                both = np.stack([a*c-b*d, b*c+a*d], -1).reshape(both.shape)
                q, first = made[0], card*made[0].shape[2]
                q[0, :, :n] = both[0]
                for t, values in zip(made[1:], (both[1], self.behind(x, stream, s.wide).reshape(n, s.heads, s.head).swapaxes(0, 1))):
                    t[0, :, first:first+n] = values

    def behind(self, x, stream, outputs):
        """norm(x) @ (the next matrix), as nn_patch_layer.cpp computes it"""
        s = self.shape
        size = np.sqrt((x.var(-1, keepdims=True) if s.centered else np.square(x).mean(-1, keepdims=True))+s.eps)
        return self.times(x, stream, outputs, size)/size


class Wire(Part):
    def run(self, k, v, rows):
        for parts in k.parts, v.parts:
            tall = parts[0].shape[2]//len(parts)
            for i, own in enumerate(parts):
                for other in parts:
                    other[0, :, i*tall:i*tall+TILE*rows] = own[0, :, i*tall:i*tall+TILE*rows]


def alarms(cards, layers):
    return Tensor([np.zeros((1, 1, layers, 4), '<u4') for _ in range(cards.n)], 'uint32', layout='rows')


class Attend(Part):
    limit = 76

    def plan(self, tables, rooms, parts=1, wire=None, careful=False):
        return tables, parts

    def run(self, q, k, v, out, plan, alarm, layer, part=0, wire=None, sent=0, careful=False):
        s, (tables, parts), limit = self.shape, plan, np.inf if careful else self.limit
        if wire:
            wire.run(k, v, sent)
        for i, (q, k, v, out, alarm, (hidden, entries)) in enumerate(zip(*(t.parts for t in (q, k, v, out, alarm)), tables)):
            tall = entries[-1][0] if entries else 0
            mine, start = range(TILE*(part*tall//parts), TILE*((part+1)*tall//parts)), 0
            for end, group in groupby(entries, lambda entry: entry[0]):
                keys = np.concatenate([np.arange(TILE*first+(0 if first else hidden), TILE*last) for _, first, last, _ in group])
                asks, start = np.arange(TILE*start, TILE*end), end
                asks = asks[np.isin(asks, mine)]
                if not len(asks):
                    continue
                scores = q[0][:, asks] @ k[0][:, keys].swapaxes(-1, -2)*s.size**-.5
                most = scores.max(-1, keepdims=True)
                alarm[0, 0, layer, i] |= (abs(most) > limit).any()
                p = np.exp(scores-most)
                out[0, 0, asks] = (p @ v[0][:, keys]/p.sum(-1, keepdims=True)).swapaxes(0, 1).reshape(len(asks), -1)


@contextmanager
def instead():
    """These in the place of those. The weights keep all their bits."""
    with patch.multiple(patches, Stream=Stream, Start=Start, End=End, Layer=Layer, Wire=Wire, Attend=Attend, alarms=alarms, FORMAT='fp32',
                        FINE='fp32', CUT=1, LARGER=1, taken=lambda numbers: numbers):
        yield
