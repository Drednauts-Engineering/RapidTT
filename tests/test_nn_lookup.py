"""Attention to a part of the positions (nn/lookup.py) against tests/qwen4_reference.py: tools/sim 1 -m unittest tests.test_nn_lookup

The products with the matrices are not in it: the projections of the rows are made here, and what the heads give is compared. A row x of
the hidden width is just all that the matrices take from it, side by side."""
from collections import defaultdict, namedtuple
from dataclasses import replace
from functools import partial
import os
import unittest
from unittest import mock
from zlib import crc32

import numpy as np

from rapidtt.nn import lookup
from rapidtt.nn.lookup import KEYS, PAGE, RECORD, RING, Attend, Shape, centred
from rapidtt.nn.next import follow
from rapidtt.nn.rows import NONE, Rows, Run, everywhere, line
from rapidtt.nn.weights import pack, unpack
from tests import qwen4_reference as reference
from tests.on_cards import cards, soil
from tests.qwen4_plain import read
from tests.test_nn_gated import bf16, off

QWEN4 = Shape(0, 16, 2, every=4, gate=True, norm=True, rope=64, theta=1e6, sections=(11, 11, 10))
NANO = Shape(0, 16, 1, every=1, index_norm='layer', share=True)
FLASH = replace(NANO, heads=32, index_heads=8)


def bfp8(x):
    """As the packer rounds FP32: every number to 7 bits first, then the 16 of a group to the exponent of the largest one. Halves go up."""
    a = np.asarray(x, 'd').reshape(-1, 16)
    unit = lambda largest: np.exp2(np.floor(np.log2(largest.clip(1e-30)))-6)
    y = np.floor(np.abs(a)/unit(np.abs(a))+.5)*unit(np.abs(a))
    group = unit(y.max(-1, keepdims=True))
    return (np.sign(a)*np.floor(y/group+.5).clip(0, 127)*group).reshape(np.shape(x))


def turns(positions, theta, dims, sections=None):
    """Those of the reference as the cards have them: of angles in FP32, in BF16. positions: [rows], or [rows, 3] if there are images."""
    if positions.ndim == 1:
        positions = positions[:, None]
    else:                                                       # each pair has one of the three numbers
        pair = np.arange(dims//2)
        positions = positions[:, np.where(pair < 3*np.array(sections)[pair%3], pair%3, 0)]
    angle = positions.astype('f')*(1/np.float32(theta)**(np.arange(0, dims, 2, dtype='f')/max(dims, 1)))
    return bf16(np.cos(angle)), bf16(np.sin(angle))


def places(n, images):
    """Time, row and column of n positions of a text with images (nn/turns.py), {the first position: (rows, columns)}: [n, 3]"""
    out, done, number = np.empty((n, 3), int), 0, 0
    for begin, (down, right) in sorted(images.items()):
        out[done:begin] = np.arange(number, number+begin-done)[:, None]
        number, done = number+begin-done, begin+down*right
        row, column = np.divmod(np.arange(down*right), right)
        out[begin:done] = number+np.stack([0*row, row, column], 1)
        number += max(down, right)
    out[done:] = np.arange(number, number+n-done)[:, None]
    return out


class Take:
    """A matrix [inputs, outputs] that passes on some of its inputs."""
    __array_ufunc__ = None

    def __init__(self, columns):
        self.columns = columns

    def __getitem__(self, at):
        return Take(self.columns[at[1]])

    def __rmatmul__(self, x):
        return x[:, self.columns.start:self.columns.stop]


# What a step of so many rows gets on the cards: the table, the line of the projections, and that of x. Of a chunk that several cards divide these are
# for K, V and the keys of all rows, and what a card has for its own ones stands by itself. apart: of a step the part of p that the index gets
Inputs = namedtuple('Inputs', 'rows p x own own_x apart', defaults=(None, None, None))
# What it should give, for the rows `look`. y: the outputs of the heads. For a row that the index chooses for: the scores of its groups, and those it
# takes
Wanted = namedtuple('Wanted', 'look y scores groups')


class Sparse:
    """A layer on the cards, and the same in NumPy. pages: of every slot. images: also of every slot, if there are some: see places().
    part: (i, n) on a single card: of a chunk it has what card i of n has. apart: in steps the index gets its part of the projections in a line of its own"""
    many = 512                                                  # rows of a chunk. Of a larger one the reference only looks at some

    def __init__(self, mesh, shape, pages, seed=0, images=None, part=None, apart=False):
        from rapidtt.nn.engine import State
        s, n, self.rng = shape, mesh.n, np.random.default_rng(seed)
        self.cards, self.shape, self.pages = mesh, shape, pages
        self.heads, self.wide = s.heads//n, (1+s.gate)*s.dim
        ends = np.cumsum([0, s.heads*self.wide, s.kv*2*s.dim, s.index_heads*s.index_dim, s.index_dim, s.index_heads]).tolist()
        self.hidden = -(-ends[-1]//32)*32
        self.w = {m: Take(range(a, b)) for m, a, b in zip(('q', 'kv', 'iq', 'ik', 'share'), ends, ends[1:])}
        widths = dict(q_norm=s.dim, k_norm=s.dim, iq_norm=128, ik_norm=128)
        self.scales = {name: 1.5+.3*self.rng.standard_normal((1, n), 'f') for name, n in widths.items()}
        self.asked = self.w['iq']                               # what makes the queries for the index in the line of the projections
        if s.index_norm == 'layer':                             # scale and bias
            self.scales['ik_norm'] = np.concatenate([self.scales['ik_norm'], self.rng.standard_normal((1, 128), 'f')])
            self.scales['iq_norm'] = np.array([[1.5], [0]])+.3*self.rng.standard_normal((2, self.hidden))
            self.scales['iq'] = np.eye(self.hidden) @ self.w['iq']
            self.asked = centred(self.scales['iq'], *self.scales['iq_norm'])[0]
        self.w.update({name: a for name, a in self.scales.items() if name != 'iq'}, out=Take(range(s.heads*s.dim)))
        # On a card q and kv begin on a core. What belongs to the index has no such place.
        tiles, asks = (self.heads*self.wide//32, s.kv*2*s.dim//32), 4*s.index_heads+s.share
        each = -(-(sum(tiles)+4+asks)//(mesh.grid.x*mesh.grid.y))
        kv = -(-tiles[0]//each)*each
        self.width, ik = -(-(kv+tiles[1]+4+asks)//each)*each*32, kv+tiles[1]
        self.at = dict(q=0, kv=kv, ik=ik, iq=ik+4, **(dict(share=ik+4+4*s.index_heads) if s.share else {}))
        self.apart, self.apart_width = {m: at-ik for m, at in self.at.items() if apart and at >= ik}, 32*(4+asks)
        # Of a chunk: the cards of this host among so many, and what one of them has for its rows
        self.mine, self.n = ([part[0]], part[1]) if part else (range(mesh.first, mesh.first+mesh.per_host), n)
        iq = s.heads*self.wide//32
        self.own, self.own_width = dict(q=0, iq=iq, **(dict(share=iq+4*s.index_heads) if s.share else {})), 32*(iq+asks)
        self.state = State(mesh, len(pages), 1+max(p for of in pages for p in of), max(map(len, pages))*PAGE)
        numbers = np.full((len(pages), 256), NONE, '<u4')
        for slot, of in enumerate(pages):
            numbers[slot, :len(of)] = of
        everywhere(mesh, numbers.ravel(), self.state.table)
        self.net, self.inputs, self.traces = Attend(mesh, self, 'layers.3.mixer', s, self.state), {}, {}
        if part:
            self.net.n = self.n
            # Only the number changes. The cards also find there where the memory of the host is: nn/exchange.py.
            area = mesh.read(mesh.number)[0].reshape(-1, mesh.number.shape[-1]).copy()
            area[:, 0] = part[0]
            everywhere(mesh, area[0], mesh.number)
            np.testing.assert_array_equal(mesh.read(mesh.number)[0].reshape(area.shape), area)
        for plane in self.net.keys, self.net.values, self.net.index, self.net.block:
            if plane is not None:                               # GDDR has what others have left in it: any bits
                self.write(plane, [self.rng.bytes(4*int(np.prod(tuple(plane.shape))))]*mesh.per_host)
        self.places = images and [places(len(of)*PAGE, those) for of, those in zip(pages, images)]
        self.k, self.v = ({slot: np.zeros((0, s.kv, s.dim)) for slot in range(len(pages))} for _ in 'kv')
        # The keys of the index, and what they are made of
        self.index, self.raw = ({slot: np.zeros((0, 128)) for slot in range(len(pages))} for _ in range(2))

    def turns_at(self, slot, positions):
        """What the rows at these positions turn by: [rows], or [rows, 3] if there are images"""
        return self.places[slot][positions] if self.places else np.asarray(positions)

    def rotate(self, x, cos, sin, rotate=reference.rotate):
        """That of the reference, but keys are rounded as in GDDR, and the queries for the index as they go to all cores."""
        x = rotate(x, cos, sin)
        if x.shape[1:] == (self.shape.index_heads, self.shape.index_dim):
            return bf16(x)
        return bfp8(x) if x.ndim == 2 or x.shape[1:] == (self.shape.kv, self.shape.dim) else x

    def values(self, name):
        return self.scales[name.split('.')[-1]]

    def of_heads(self, a):
        """What the cards of this host have in a step of a, whose columns belong to the heads: [cards, ...]"""
        c = self.cards
        return np.stack(np.split(a, c.n, 1)[c.first:c.first+c.per_host])

    def of_rows(self, a, most):
        """And of the rows of a chunk: a list for these cards"""
        some = most//self.n
        return [a[i*some:(i+1)*some] for i in self.mine]

    # ---- to the cards --------------------------------------------------------------------------------------------------
    def new(self, shape, format, layout, memory, tile=32):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape(shape), format, layout, memory, tt.Tile((tile, 32))), self.cards.mesh)

    def send(self, tensor, parts):
        """parts: a tensor on the host for every card of it."""
        c, tt = self.cards, self.cards.tt
        whole = tt.from_host_shards([parts[(i-c.first) % c.per_host] for i in range(c.n)], tt.MeshShape(*c.shape))
        tt.copy_host_to_device_tensor(whole, tensor)

    def fill(self, lengths):
        """Every slot gets so many positions with random K, V and keys, as if steps had written them."""
        s, tt, normal = self.shape, self.cards.tt, self.rng.standard_normal
        for slot, n in enumerate(lengths):
            self.k[slot], self.v[slot] = (bfp8(normal((n, s.kv, s.dim))) for _ in 'kv')
            self.index[slot], self.raw[slot] = bfp8(normal((n//s.every, 128))), bf16(normal((n, 128)))
        for plane, have in (self.net.keys, self.k), (self.net.values, self.v):
            whole = np.zeros((self.state.pages*PAGE, s.kv, s.dim), 'f')
            for slot, n in enumerate(lengths):
                for i, page in enumerate(self.pages[slot]):
                    some = have[slot][i*PAGE:(i+1)*PAGE]
                    whole[page*PAGE:page*PAGE+len(some)] = some
            self.write(plane, [self.packed(whole)]*self.cards.per_host)
        whole, some = np.zeros((self.state.pages*PAGE//s.every, 128), 'f'), PAGE//s.every
        for slot, a in self.index.items():
            for i, page in enumerate(self.pages[slot]):
                part = a[i*some:(i+1)*some]
                whole[page*some:page*some+len(part)] = part
        self.write(self.net.index, [pack(whole, 'bfp8')]*self.cards.per_host)
        if s.every > 1:
            block = np.zeros((len(lengths), *RING), np.uint8)
            for slot, n in enumerate(lengths):
                last = np.arange(max(0, n-RING[0]), n)
                block[slot, last % RING[0], :256] = (bf16(self.raw[slot][last]).view('<u4') >> 16).astype('<u2').view(np.uint8)
                three = self.places[slot][last] if self.places else np.repeat(last[:, None], 3, 1)
                block[slot, last % RING[0], 256:268] = three.astype('<u4').view(np.uint8)
            self.write(self.net.block, [block]*self.cards.per_host)

    def write(self, plane, parts):
        """Bytes for every card of this host."""
        tt = self.cards.tt
        spec = tt.TensorSpec(plane.shape, plane.dtype, tt.ROW_MAJOR_LAYOUT)
        self.send(plane.tensor, [tt.host_tensor_from_bytes(np.frombuffer(a, np.uint8), spec) for a in parts])

    def packed(self, a):
        """[positions, KV heads, dim] as the pages of a plane."""
        kv = self.shape.kv
        a = a.reshape(-1, 4, kv, 8, 2, 16)                      # quads, positions, KV heads, tiles, halves
        if self.shape.every == 4:
            quads = a.reshape(-1, PAGE//4, 4, kv, 8, 2, 16)
            return pack(quads.transpose(0, 3, 1, 4, 2, 5, 6).reshape(-1, 32), 'bfp8').reshape(-1)
        faces = a.transpose(0, 2, 1, 3, 4, 5).reshape(-1, 2, 2, 16, 16)         # a face for a position
        tiles = pack(faces.transpose(0, 1, 3, 2, 4).reshape(-1, 32), 'bfp8').reshape(-1, kv, 1088).swapaxes(0, 1)
        out = np.zeros((kv, len(a), 4, RECORD[1]), np.uint8)
        out[..., :16], out[..., 64:] = tiles[..., :64].reshape(kv, -1, 4, 16), tiles[..., 64:].reshape(kv, -1, 4, 256)
        return out.reshape(kv, -1, PAGE, RECORD[1]).swapaxes(0, 1).reshape(-1)

    def stored(self, plane):
        """[cards, positions, KV heads, dim] from the pages of a plane."""
        out, kv = [], self.shape.kv
        for part in self.cards.read(plane.tensor):
            every = self.shape.every
            part = part.view(np.uint8).reshape(-1, kv, PAGE//every, RECORD[every]).swapaxes(1, 2).reshape(-1, kv, RECORD[every])
            if self.shape.every == 4:
                a = unpack(part.reshape(-1, 1088), 'bfp8', (part.size//1088*32, 32)).reshape(-1, kv, 8, 4, 32)
                out.append(a.transpose(0, 3, 1, 2, 4).reshape(-1, kv, 256))
            else:
                tiles = np.concatenate([part[..., :16].reshape(-1, 4, kv, 16).swapaxes(1, 2).reshape(-1, 64),
                                        part[..., 64:].reshape(-1, 4, kv, 256).swapaxes(1, 2).reshape(-1, 1024)], 1)
                a = unpack(tiles, 'bfp8', (len(tiles)*32, 32)).reshape(-1, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4)
                out.append(a.reshape(-1, kv, 4, 256).swapaxes(1, 2).reshape(-1, kv, 256))
        return np.stack(out)

    # ---- steps ---------------------------------------------------------------------------------------------------------
    def of(self, most):
        """The inputs of a step: they keep their places, so that what was recorded finds them."""
        if most not in self.inputs:
            tt, rows = self.cards.tt, Rows(self.cards, most, turns=self.places is not None)
            sizes = [(max(rows.tile, most), width) for width in (self.width, self.hidden)]
            if rows.chunk and self.n > 1:
                sizes += (most//self.n, self.own_width), (most//self.n, self.hidden)
            lines = [self.new((1, 1, *size), tt.bfloat16, tt.TILE_LAYOUT,
                              tt.DRAM_MEMORY_CONFIG if rows.chunk else line(self.cards, size[1], rows.tile), rows.tile) for size in sizes]
            self.inputs[most] = Inputs(rows, *lines)
            if self.apart and not rows.chunk:
                own = self.new((1, 1, rows.tile, self.apart_width), tt.bfloat16, tt.TILE_LAYOUT, line(self.cards, self.apart_width, rows.tile), rows.tile)
                self.inputs[most] = self.inputs[most]._replace(apart=own)
        return self.inputs[most]

    def make(self, runs, look=None):
        """Random projections of the rows, and what is Wanted. look: of one long run only these rows. The reference takes them one by one, and for many
        that is slow."""
        s, n, normal = self.shape, sum(count for _, _, count in runs), partial(self.rng.standard_normal, dtype='d' if look is None else 'f')
        size = np.exp(.5*normal((n, 1)))
        q, k, v = (normal((n, c*s.dim))*size for c in (s.heads, s.kv, s.kv))
        gates, index = normal((n, s.heads*s.dim)), bf16(normal((n, (s.index_heads+1)*s.index_dim+s.index_heads)))
        q = [bf16(q), bf16(gates)] if s.gate else [bf16(q)]
        kv = bf16(k) if s.norm else bfp8(k), bfp8(v)
        x = np.concatenate([np.stack([p.reshape(n, s.heads, s.dim) for p in q], 2).reshape(n, -1),
                            np.stack([p.reshape(n, s.kv, s.dim) for p in kv], 2).reshape(n, -1), index], 1)
        x = np.pad(x, [(0, 0), (0, self.hidden-x.shape[1])], constant_values=1)
        if look is not None:
            (slot, start, _), = runs
            self.keep(x, slot, start)
            want = Wanted(look, np.empty((len(look), s.heads*s.dim)), [], [])
            for y, i in zip(want.y, look):
                groups = (start+i+1)//s.every
                scores = self.scores(x[i:i+1], slot, start+i, self.index[slot][:groups])
                best = np.sort(np.argsort(-scores, kind='stable')[:s.budget//s.every])
                y[:] = self.attended(x[i:i+1], slot, start+i, best)
                all_ = len(best) == groups
                want.scores.append([] if all_ else scores), want.groups.append([] if all_ else best)
            return x, want
        want, at = Wanted(np.arange(n), [], [], []), 0
        for slot, start, count in runs:
            begun = np.arange(start//s.every*s.every, start)    # positions of a group that is not whole
            state = dict(k=self.k[slot][:start], v=self.v[slot][:start], keys=self.index[slot][:start//s.every], part=self.raw[slot][begun],
                         start=turns(self.turns_at(slot, begun), s.theta, s.rope, s.sections))
            for i in range(at, at+count):
                with mock.patch.multiple(reference, turns=turns, rotate=self.rotate):
                    y, (see,) = reference.lookup(s, x[i:i+1], self.w, state, self.turns_at(slot, [start+i-at]))
                all_ = (start+i-at+1)//s.every <= s.budget//s.every
                want.y.append(y)
                want.groups.append([] if all_ else see[:s.budget:s.every]//s.every)
                want.scores.append([] if all_ else self.scores(x[i:i+1], slot, start+i-at, state['keys']))
            self.k[slot], self.v[slot], self.index[slot] = state['k'], state['v'], state['keys']
            self.raw[slot], at = np.concatenate([self.raw[slot][:start], x[at:at+count] @ self.w['ik']]), at+count
        return x, want._replace(y=np.concatenate(want.y))

    def keep(self, x, slot, start):
        """K, V and the keys of the index that these rows leave."""
        s, w, end = self.shape, self.w, start+len(x)
        turn = lambda positions: turns(self.turns_at(slot, positions), s.theta, s.rope, s.sections)
        k, v = (x @ w['kv']).reshape(len(x), s.kv, 2, s.dim).transpose(2, 0, 1, 3)
        k = self.rotate(reference.rms(k, w['k_norm'], s.eps) if s.norm else k, *turn(np.arange(start, end)))
        self.k[slot], self.v[slot] = (np.concatenate([a[slot][:start], b]) for a, b in ((self.k, k), (self.v, v)))
        self.raw[slot], first = np.concatenate([self.raw[slot][:start], x @ w['ik']]), start//s.every
        key = self.raw[slot][first*s.every:end//s.every*s.every].reshape(-1, s.every, 128).mean(1)
        key = reference.layer_norm(key, *w['ik_norm'], s.eps) if s.index_norm == 'layer' else reference.rms(key, w['ik_norm'], s.eps)
        self.index[slot] = np.concatenate([self.index[slot][:first], self.rotate(key, *turn(np.arange(first, end//s.every)*s.every))])

    def scores(self, x, slot, position, keys):
        """Of all groups for a row."""
        s, w, heads = self.shape, self.w, (1, self.shape.index_heads, 128)
        if s.index_norm == 'layer':
            iq = (reference.layer_norm(x, *w['iq_norm'], s.eps) @ w['iq']).reshape(heads)
        else:
            iq = reference.rms((x @ w['iq']).reshape(heads), w['iq_norm'], s.eps)
        iq = self.rotate(iq, *turns(self.turns_at(slot, [position]), s.theta, s.rope, s.sections))
        return (np.maximum(iq[0] @ keys.T, 0)*((x @ w['share']).T if s.share else 1)).sum(0)

    def attended(self, x, slot, position, groups):
        """What the heads give for a row that attends to these groups."""
        s, w = self.shape, self.w
        p = (x @ w['q']).reshape(1, s.heads, 1+s.gate, s.dim)
        q = reference.rms(p[:, :, 0], w['q_norm'], s.eps) if s.norm else p[:, :, 0]
        q = reference.rotate(q, *turns(self.turns_at(slot, [position]), s.theta, s.rope, s.sections))[0]
        see = np.concatenate([(groups[:, None]*s.every+np.arange(s.every)).ravel(), np.arange((position+1)//s.every*s.every, position+1)])
        out = []
        for v, mine in enumerate(np.split(q, s.kv)):
            logits = mine @ self.k[slot][see, v].T/np.sqrt(s.dim)
            weight = np.exp(logits-logits.max(1, keepdims=True))
            out.append(weight/weight.sum(1, keepdims=True) @ self.v[slot][see, v])
        return (np.concatenate(out)*(reference.sigmoid(p[0, :, 1]) if s.gate else 1)).reshape(-1)

    def give(self, inputs, runs, x):
        """Wild numbers stand in the line where no matrix is, and in the empty rows."""
        c, tt, rows = self.cards, self.cards.tt, inputs.rows
        form, of_rows = dict(layout=tt.TILE_LAYOUT, tile=tt.Tile((rows.tile, 32))), rows.chunk and self.n > 1
        made = dict(kv=x @ self.w['kv'], ik=x @ self.w['ik'], iq=x @ self.asked, share=x @ self.w['share'])

        def fill(tensor, *parts):
            """parts: (the first column, [the rows of each card of this host])"""
            a = np.full((c.per_host, *tuple(tensor.shape)[2:]), 1e30, 'f')
            for column, cards_ in parts:
                for to, part in zip(a, cards_):
                    to[:len(part), column:column+part.shape[1]] = part
            self.send(tensor, [tt.Tensor(np.array(bf16(part)[None, None], order='C'), tt.bfloat16, **form) for part in a])
        apart = self.apart if inputs.apart is not None else {}
        some = [(32*self.at[m], [part]*c.per_host) for m, part in made.items() if m not in apart and (m in ('kv', 'ik') or m in self.at and not of_rows)]
        fill(inputs.p, *some, *([] if of_rows else [(0, self.of_heads(x @ self.w['q']))]))
        if apart:
            fill(inputs.apart, *((32*at, [made[m]]*c.per_host) for m, at in apart.items()))
        if not self.shape.norm:                                 # for the layer norm in front of the index
            fill(inputs.x, (0, [x]*c.per_host))
        if of_rows:
            made['q'] = x @ self.w['q']
            fill(inputs.own, *((32*column, self.of_rows(made[m], rows.most)) for m, column in self.own.items()))
            if not self.shape.norm:
                fill(inputs.own_x, (0, self.of_rows(x, rows.most)))
        rows.send([Run(slot, start, [0]*count, turn=self.places and self.places[slot][start:start+count].T) for slot, start, count in runs])

    def compute(self, inputs):
        """Returns the outputs, and what the index has chosen, by the name of the method of Attend: tensors that keep their place in L1."""
        rows, p, x, own, own_x, apart = inputs
        chosen = defaultdict(list)

        def keep(name, method):
            return lambda *args: chosen[name].append(method(*args)) or chosen[name][-1]
        with mock.patch.multiple(self.net, **{name: keep(name, getattr(self.net, name)) for name in ('_lists', 'choose')}):
            if not rows.chunk:
                return self.net.step(p, rows, self.at if apart is None else {**self.at, **self.apart}, x, apart), chosen
            self.net.facts(p, rows, self.at)
            return self.net.chunk(*((p, rows, self.at, x) if own is None else (own, rows, self.own, own_x))), chosen

    def record(self, most):
        """From now on steps of this width are replayed."""
        tt, mesh, inputs = self.cards.tt, self.cards.mesh, self.of(most)
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        self.traces[most] = trace, self.compute(inputs)
        tt.end_trace_capture(mesh, trace, cq_id=0)

    def replay(self, most):
        trace, out = self.traces[most]
        self.cards.tt.execute_trace(self.cards.mesh, trace, cq_id=0, blocking=False)
        return out

    def chosen(self, tensors, places):
        """The whole groups that the index has chosen for every row that this host knows: {row: groups}. None: the row sees all. places: a list for each
        of the cards here, [(row, slot, position)]"""
        if tensors['_lists']:                                   # a chunk
            lists, lengths, batches, _ = tensors['_lists'][0]
            found = [self.picked(*card, batches, [place[1:] for place in mine]) if mine else []
                     for *card, mine in zip(self.cards.read(lists), self.cards.read(lengths), places)]
        else:
            found = [[row[1:1+row[0]].astype(np.int64) if row[0] else None for part in parts for row in part]
                     for parts in zip(*(self.cards.read(t) for t in tensors['choose'] if t is not None))]
        out = {}
        for mine, groups in zip(places, found):
            for (r, *_), g in zip(mine, groups):                # In a step all cards choose for all rows.
                if not np.array_equal(out.setdefault(r, g), g):
                    raise AssertionError(f'row {r}: {g} on one card and {out[r]} on another one')
        return out

    def picked(self, lists, lengths, batches, places):
        """The same from the lists of Attend.pick(): kernels/nn_lookup_lists.hpp. None for a row that has to see all, and does. Blocks whose
        rows all have to have no list."""
        every, best, found = self.shape.every, self.shape.budget//self.shape.every, []
        some, lists, lengths = 32//every, lists.reshape(-1, batches, 2*128//every), lengths.reshape(self.net.cores, -1)
        for r, (_, position) in enumerate(places):
            if (places[min(r | 31, len(places)-1)][1]+1)//every <= best:
                found.append(None)
                continue
            b, row, tiles = r//32, r % 32, np.arange(lengths[r//32 % self.net.cores, r//32//self.net.cores*4])
            if every == 4:
                word, bit = 16*(tiles % 4//2)+2*(row//4)+tiles % 2, 8*(row % 4)+7-np.arange(some)
            else:
                word, bit = 64*(tiles % 4//2)+32*(row//16)+16*(row % 2)+row % 16//2*2+tiles % 2, 31-np.arange(some)
            sees = lists[b, tiles//4, 4*some+word][:, None] >> bit & 1 > 0
            numbers = lists[b, :, :4*some].reshape(-1, some)[:len(tiles)]
            groups, whole = numbers[sees].astype(np.int64), (position+1)//every
            if (np.diff(groups) <= 0).any():
                raise AssertionError(f'row {r}: the groups are not in order: {groups}')
            if (position+1) % every and (len(groups) == 0 or groups[-1] != whole):
                raise AssertionError(f'row {r} does not see its own group: {groups}')
            if (numbers[-1] != (position-row)//every+np.arange(some)).any():
                raise AssertionError(f'row {r}: the last tile is not that of its block, but {numbers[-1]}')
            groups = groups[groups < whole]
            if whole <= best and len(groups) != whole:
                raise AssertionError(f'row {r} should see all: {groups}')
            found.append(groups if whole > best else None)
        return found

    def step(self, most, *runs):
        inputs, look = self.of(most), None
        if most > self.many:                                    # three rows of a block, and the last one
            (_, _, n), = runs
            look = [r for mine in self.of_rows(np.arange(n), most) for r in mine if r % 32 in (0, 13, 31) or r+1 == n]
        x, want = self.make(runs, look)
        self.give(inputs, runs, x)
        y, choice = self.replay(most) if most in self.traces else self.compute(inputs)
        places, others, gaps = [(slot, start+i) for slot, start, count in runs for i in range(count)], 0, [0]
        every, number = [(r, *place) for r, place in enumerate(places)], {int(r): i for i, r in enumerate(want.look)}
        for r, mine in self.chosen(choice, self.of_rows(every, most) if inputs.rows.chunk else [every]*self.cards.per_host).items():
            if r not in number:
                continue
            scores, groups = want.scores[number[r]], want.groups[number[r]]
            if mine is None and len(groups) == 0:
                continue
            if mine is None or len(mine) != len(groups) or (np.diff(mine) <= 0).any() or mine[-1] >= len(scores):
                raise AssertionError(f'row {r}: {mine}, not {groups}')
            if (other := np.setxor1d(mine, groups)).size:       # They have to be as good as the last one that was taken.
                gaps += (np.abs(scores[other]-scores[groups].min())/np.abs(scores).max()).tolist()
                want.y[number[r]], others = self.attended(x[r:r+1], *places[r], mine), others+other.size//2
        got = read(self.cards, y)
        rows = self.of_rows(np.arange(len(x)), most) if inputs.rows.chunk else [np.arange(len(x))]*self.cards.per_host
        right = [want.y]*self.cards.per_host if inputs.rows.chunk else self.of_heads(want.y)
        errors = np.array([off(card[i], wanted[number[r]]) for card, wanted, mine in zip(got, right, rows) for i, r in enumerate(mine) if r in number])
        rest = max(np.abs(card[len(mine):-(-len(mine)//32)*32]).max(initial=0) for card, mine in zip(got, rows))
        error, worst = (np.sqrt(np.square(errors).mean()), errors.max()) if len(errors) else (0, 0)
        how = f'{most} rows{", replayed" if most in self.traces else ""}, runs {runs}'
        bits = ' '.join(f'{crc32(np.ascontiguousarray(card[:len(mine)])):08x}' for card, mine in zip(got, rows))     # to compare versions
        print(f'{how}: {error:.1e}, a row {worst:.1e} at most; {others} other groups, {max(gaps):.1e} apart; {bits}', flush=True)
        return error, worst, rest, max(gaps)

    def note(self, most, by, *runs):
        """What a step leaves in GDDR, and nothing else, for rows that are `by` positions further on (nn/next.py)."""
        inputs, there = self.of(most), [(slot, max(0, start+by), count-max(0, -start-by)) for slot, start, count in runs]
        x, at = self.make(there)[0], 0
        for (_, _, count), (_, _, some) in zip(runs, there):
            x, at = np.insert(x, [at]*(count-some), 1e30, 0), at+count         # wild numbers for a row before the start
        self.give(inputs, runs, x)
        if inputs.rows.chunk:                                   # Its rows stand where those of the trunk do.
            self.net.facts(inputs.p, inputs.rows, self.at)
        else:
            self.net.step(inputs.p, follow(inputs.rows, by), {m: self.at[m] for m in ('kv', 'ik')})

    def check(self, test):
        """K, V and the index in GDDR are those of the reference."""
        for name, plane, have in ('K', self.net.keys, self.k), ('V', self.net.values, self.v):
            stored = self.stored(plane)
            for slot, a in have.items():
                at = np.concatenate([page*PAGE+np.arange(PAGE) for page in self.pages[slot]])[:len(a)]
                same = (stored[:, at] == a).mean()
                print(f'{name} of slot {slot}, {len(a)} positions: {same:.5f} the same', flush=True)
                test.assertGreater(same, .999)
        some = PAGE//self.shape.every
        for card in self.cards.read(self.net.index.tensor):
            stored = unpack(card.view(np.uint8).reshape(-1, 1088), 'bfp8', (card.shape[0]*KEYS[0], 128))
            for slot, want in self.index.items():
                got = stored[np.concatenate([page*some+np.arange(some) for page in self.pages[slot]])[:len(want)]]
                same, error = (got == want).mean(), np.abs(got-want).max(initial=0)
                print(f'{len(want)} keys of slot {slot}: {same:.5f} the same, others off by {error:.1e}', flush=True)
                test.assertGreater(same, .999)


class Step(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        soil(self.cards, len(self.id()))                        # other bits in every test
        self.most = 96 if self.cards.n == 1 else 128            # rows of a small chunk: each card has as many, whole tiles of them

    def run_steps(self, net, steps):
        for most, *runs in steps:
            # Of what a row gives. With two phases the products of a chunk leave out the last bit of every query and weight, up to 2^-7 of
            # the number. That is most of the error then. With more phases it is close to that of a step. The weights of Qwen4 are off by .25 %.
            error, worst, rest, gap = net.step(most, *runs)
            short = most > 32 and net.net.fidelity == 'HiFi2'
            self.assertLess(error, 8e-3 if short else 5.5e-3 if most > 32 else 5e-3)
            self.assertLess(worst, 2e-2 if short else 1e-2)
            self.assertEqual(rest, 0)                           # the empty rows
            # With a layer norm, the projections are rounded before the bias is added. The reference does not know that.
            self.assertLess(gap, 1e-3 if net.shape.index_norm == 'rms' else 4e-3)

    def everything(self, shape):
        """All positions are seen. Sequences side by side, empty rows, rows that are taken back, a new sequence in an old slot."""
        net = Sparse(self.cards, replace(shape, budget=5120), ([3, 1], [0], [2]))
        self.run_steps(net, [(32, (0, 0, 18), (2, 0, 14)), (32, (0, 18, 9), (1, 0, 4), (2, 10, 7)), (8, (0, 27, 1), (1, 4, 3), (2, 16, 2)),
                             (1, (1, 7, 1)), (1, (1, 8, 1)), (8, (0, 0, 5))])
        net.check(self)
        # Long ones: up to the first rows behind a page
        net.fill([4090, 2046, 300])
        self.run_steps(net, [(8, (0, 4090, 3), (1, 2046, 5)), (32, (0, 4092, 13), (2, 299, 6)), (1, (1, 2051, 1)), (1, (0, 4101, 1))])
        net.note(32, 0, (0, 4102, 3), (1, 2050, 9))
        self.run_steps(net, [(8, (1, 2059, 2), (0, 4105, 1))])
        # As a draft layer gets them: a new sequence among others that go on, and then the rest of its third group
        net.note(32, -1, (1, 2051, 6), (2, 0, 11), (0, 4103, 2))
        net.note(8, -1, (2, 11, 3), (1, 2057, 1))
        net.check(self)

    def some(self, shape, **more):
        """The index has chosen, and what was recorded is replayed with other rows."""
        net = Sparse(self.cards, replace(shape, budget=64), ([3, 1], [0], [2]), **more)
        net.fill([4090, 58, 300])
        self.run_steps(net, [(32, (0, 4090, 9), (1, 58, 14), (2, 300, 4)), (8, (0, 4097, 3), (2, 301, 1)), (1, (0, 4100, 1)), (16, (0, 4099, 2), (1, 60, 9))])
        for most in 1, 8, 16, 32:
            net.record(most)
        self.run_steps(net, [(8, (1, 65, 4)), (32, (2, 302, 17), (0, 4100, 1), (1, 0, 10)), (8, (2, 318, 1), (1, 10, 7)),
                             (32, (0, 4101, 32)), (1, (2, 319, 1)), (16, (1, 17, 9), (2, 320, 3), (0, 4133, 1))])
        net.check(self)

    def chunks(self, shape):
        """96 rows at a time, or less. Steps go on behind them, and the index chooses for most rows. Of four cards one has no rows, or two."""
        net, most = Sparse(self.cards, replace(shape, budget=64), ([3, 1], [0], [2])), self.most
        net.fill([4064, 0, 0])
        self.run_steps(net, [(most, (1, 0, 96)), (most, (0, 4064, 70)), (8, (1, 96, 5), (0, 4134, 2)), (most, (1, 96, 96)), (most, (0, 4128, 21))])
        # As a draft layer gets them
        net.note(most, 0, (2, 0, 96))
        net.note(most, 0, (2, 96, 50))
        net.note(most, 0, (1, 160, 75))
        net.check(self)
        self.run_steps(net, [(8, (1, 233, 6))])                 # behind a row that was not the last one of the chunk
        net.check(self)

    def test_qwen4_chunks(self):
        self.chunks(QWEN4)

    def test_nano_chunks(self):
        self.chunks(NANO)

    def larger(self, shape):
        """Chunks with a larger budget. In some of them every row sees all positions, in others only the first ones do."""
        net, most = Sparse(self.cards, replace(shape, budget=256), ([3, 1], [0], [2])), self.most
        net.fill([4064, 0, 0])
        self.run_steps(net, [(most, (1, 0, 96)), (most, (1, 96, 70)), (8, (1, 166, 3)), (most, (1, 160, 96)), (512, (2, 0, 512)),
                             (most, (0, 4064, 70))])
        net.check(self)

    def parts(self, shape):
        """What each of four cards has of a chunk, on one card. A text can end in the rows of any of them."""
        if self.cards.n > 1:
            raise unittest.SkipTest('they have their parts')
        for part in range(4):
            net = Sparse(self.cards, replace(shape, budget=256), ([3, 1], [0]), part=(part, 4))
            net.fill([4064, 0])
            self.run_steps(net, [(512, (1, 0, 512)), (256, (0, 4064, 201)), (128, (1, 512, 40))])
            net.check(self)

    def test_again(self):
        """The same chunk gives the same bits every time. On a real card the threads of a core never meet at the same clocks again. When one of them took a
        number too early, only some of the answers changed, and all of them were still as close as run_steps() wants them."""
        simulated = 'RAPIDTT_SIMULATED' in os.environ
        for name, shape in ('Qwen4', QWEN4), ('Nano', NANO), ('Flash', FLASH):
            net = Sparse(self.cards, replace(shape, budget=256), ([3, 1], [0]), part=(1, 4) if self.cards.n == 1 else None)
            net.fill([4064, 0])
            for most, run in ((512, (1, 0, 512)), (256, (0, 4064, 201)), (2048, (1, 0, 2048)))[:2 if simulated else 3]:
                self.run_steps(net, [(most, run)])
                bits = [tuple(crc32(np.ascontiguousarray(card)) for card in read(self.cards, net.compute(net.of(most))[0]))
                        for _ in range(2 if simulated else 24)]
                print(f'{name}, {most} rows: {len(bits)} times, {len(set(bits))} kinds of bits:', *(f'{b:08x}' for b in bits[0]), flush=True)
                self.assertEqual(len(set(bits)), 1)

    def test_large(self):
        """Chunks of 4,096 rows for one card, and of 8,192 for four, on one card: full ones, one that ends in the third part, and a card without rows.
        With all phases, for then a row has to be as exact as that of a step."""
        if self.cards.n > 1:
            raise unittest.SkipTest('one card is enough')
        self.enterContext(mock.patch.object(Attend, 'fidelity', 'HiFi4'))
        for most, count, part in (4096, 4096, None), (8192, 8192, (3, 4)), (8192, 4608, (2, 4)), (8192, 4608, (3, 4)):
            net = Sparse(self.cards, QWEN4, (range(7), range(7, 9)), part=part)
            net.fill([16384, 0])
            self.run_steps(net, [(most, (1, 0, count)), (most, (0, 16384, count)), (8, (0, 16384+count, 3))])
            net.check(self)

    def test_qwen4_parts(self):
        self.parts(QWEN4)

    def test_nano_parts(self):
        self.parts(NANO)

    def test_fidelity(self):
        """The others that a chunk can have"""
        for fidelity in 'HiFi3', 'HiFi4':
            with mock.patch.object(Attend, 'fidelity', fidelity):
                for shape in QWEN4, NANO, FLASH:
                    print(fidelity, flush=True)
                    self.larger(shape)

    def test_images(self):
        """The rows turn by time, row and column. Images begin and end anywhere in a chunk, and one goes on in the next. Steps and chunks
        go on behind them, also in a group that begins in an image."""
        images = [{4066: (5, 6), 4110: (4, 4)}, {5: (2, 3), 40: (7, 4), 90: (3, 5), 150: (4, 4), 170: (2, 9)}, {60: (3, 12)}]
        net, most = Sparse(self.cards, replace(QWEN4, budget=64), ([3, 1], [0], [2]), images=images), self.most
        net.fill([4064, 0, 0])
        self.run_steps(net, [(most, (1, 0, 96)), (most, (1, 96, 70)), (8, (1, 166, 3)), (most, (0, 4064, 70)), (most, (1, 160, 96)),
                             (32, (0, 4134, 9), (1, 256, 14), (2, 0, 7)), (most, (2, 0, 96)), (1, (2, 96, 1))])
        net.note(most, 0, (2, 96, 41))
        net.note(8, -1, (2, 138, 5), (1, 270, 2))
        net.check(self)

    def test_qwen4_larger(self):
        self.larger(QWEN4)

    def test_nano_larger(self):
        self.larger(NANO)

    def test_flash_larger(self):
        self.larger(FLASH)

    def test_far(self):
        """A chunk behind 20,000 positions. Its lists are long, and go on in many cores."""
        for shape in QWEN4, NANO:
            net = Sparse(self.cards, shape, (range(6), [6]))
            net.fill([20448, 300])
            self.run_steps(net, [(self.most, (0, 20448, 90))])

    def farther(self, shape):
        """Behind 131,072 positions, as one of four cards has it. Not for the simulator: it takes minutes there. The reference takes half a
        second for a row, so there are few."""
        if 'RAPIDTT_SIMULATED' in os.environ:
            raise unittest.SkipTest('a card')
        net = Sparse(self.cards, shape, (range(33),), part=(0, 4) if self.cards.n == 1 else None)
        net.fill([131072])
        self.run_steps(net, [(256, (0, 131072, 34))])

    def test_qwen4_farther(self):
        self.farther(QWEN4)

    def test_nano_farther(self):
        self.farther(NANO)

    def test_long(self):
        """Every core has many pages of keys, for up to 32 rows."""
        net = Sparse(self.cards, QWEN4, (range(16), range(16, 20)))
        net.fill([65500, 9000])
        self.run_steps(net, [(1, (0, 65500, 1)), (8, (1, 9000, 1), (0, 65501, 5)), (32, (0, 65503, 32)),
                             (32, (1, 9001, 20), (0, 65500, 3))])

    def test_small(self):
        """As the small models of other tests have it: fewer queries than a vector has rows."""
        net = Sparse(self.cards, replace(QWEN4, heads=4, budget=256), ([2], [0], [3]))
        self.run_steps(net, [(8, (0, 0, 5), (2, 0, 3)), (1, (0, 5, 1)), (32, (2, 3, 18), (0, 6, 9), (1, 0, 4))])
        net.check(self)

    def test_qwen4(self):
        self.everything(QWEN4)

    def test_nano(self):
        self.everything(NANO)

    def test_qwen4_some(self):
        self.some(QWEN4)

    def test_nano_some(self):
        self.some(NANO)

    def test_flash_some(self):
        self.some(FLASH)

    def test_quiet(self):
        """Each core with a ring tells the memory once, whether it reads no piece of a list, one, or several. Including when the index chooses."""
        from tests.nn_ring import Quiet
        c = self.cards
        net, ahead = Sparse(c, QWEN4, [[i] for i in range(8)]), Quiet(c)
        starts = [2056, 2044, 1550, 775, 2100, 2000, 32, 60]
        net.fill(starts)
        for most, counts in (1, [1]), (8, [1]*8), (16, [3, 1, 2, 2, 3, 1, 1]), (8, [1]):
            inputs = net.of(most)
            net.give(inputs, [(i, starts[i], n) for i, n in enumerate(counts)], net.rng.standard_normal((sum(counts), net.hidden), 'f'))
            want = read(c, net.compute(inputs)[0])
            before = ahead.told()
            with mock.patch.object(c, 'ahead', ahead):
                got = read(c, net.compute(inputs)[0])
            np.testing.assert_array_equal(got, want)
            self.assertEqual(ahead.told()-before, ahead.cores*ahead.units)

    def test_apart(self):
        """What the index gets comes in a line of its own."""
        for shape in QWEN4, NANO:
            self.some(shape, apart=True)

    def test_tie_at_zero(self):
        """A mark just above zero must distinguish no scores from all of them, even between zero and the smallest normal."""
        net = Sparse(self.cards, NANO, [[0]])
        net.fill([4095])
        inputs = net.of(1)
        net.give(inputs, [(0, 4095, 1)], np.zeros((1, net.hidden), 'f'))  # weights of all index heads are zero
        _, iq = net.net.write(inputs.p, inputs.rows, net.at, inputs.x)
        for choice in self.cards.read(net.net.choose(iq, inputs.rows)):
            np.testing.assert_array_equal(choice[0, 1:], np.arange(NANO.budget))

    def test_divide(self):
        """Whole rows on different cards, and the pages of one long row shared by all of them. Even ties go in position order."""
        c = self.cards
        if c.n < 2:
            self.skipTest('several cards')

        def check(runs, tie=False):
            n = sum(count for _, _, count in runs)
            x = net.rng.standard_normal((n, net.hidden), 'f')
            if tie:
                x.fill(0)
            net.give(inputs, runs, x)
            _, iq = net.net.write(inputs.p, inputs.rows, net.at, inputs.x)
            with mock.patch.object(c, 'n', 1):               # every card chooses for the whole step, independently
                local = net.net.choose(iq, inputs.rows)
            one = c.read(local)[0][:n]
            for choice in c.read(net.net.choose(iq, inputs.rows)):
                np.testing.assert_array_equal(choice[:n, 0], one[:, 0])
                for row, expected in zip(choice, one):
                    np.testing.assert_array_equal(row[1:1+expected[0]], expected[1:1+expected[0]])
                if tie:
                    np.testing.assert_array_equal(choice[0, 1:], np.arange(NANO.budget))

        for shape in NANO, FLASH, QWEN4:
            pages = [[1+i, 9+i]+[0]*22+[17+i] for i in range(8)]
            quarters = c.n == 4 and shape != QWEN4
            if quarters:
                end = 16*4*32*c.grid.x*c.grid.y             # last length with four batches per card
                pages[0] += [0]*(1+end//PAGE-len(pages[0]))
            net = Sparse(c, replace(shape, heads=4*c.n), pages)
            keys = pack(net.rng.standard_normal((net.state.pages*PAGE//shape.every, 128), 'f'), 'bfp8')
            net.write(net.net.index, [keys]*c.per_host)
            inputs = net.of(8)
            check([(i, 3100+4*i, 1) for i in range(8)])
            check([(1, 3012, 2), (3, 3509, 1)])
            # Short runs share keys. A long draft also divides the counting across cards.
            before = c.read(c.number)
            size = 5 if shape == QWEN4 else 4
            check([(3, 24*PAGE-2, size)])
            np.testing.assert_array_equal(c.read(c.number), before)
            check([(3, 24*PAGE+32*shape.every-2, size)])
            self.assertFalse(np.array_equal(c.read(c.number), before))
            if quarters:
                for start, extra in ((32*PAGE-1, 1), (end-4, 1), (end-3, 0)):
                    # Both movers and the unpacker count a list exchange, and sometimes a scores exchange before it.
                    before = np.array(c.read(c.number))[..., 64:76:4]
                    check([(0, start, 4)], tie=start == end-4)
                    np.testing.assert_array_equal(np.array(c.read(c.number))[..., 64:76:4]-before, 1+extra)
            if shape == NANO:
                check([(4, 24*PAGE+31, 1)])
                check([(5, 24*PAGE+16, 1)], tie=True)
                check([(6, 24*PAGE+17, 4)], tie=True)
                check([(i, 7064+i, 1) for i in range(7)])
                check([(0, 16, 1), (1, 3096, 1), (2, 18, 1), (3, 3050, 1)])
                before = c.read(c.number)
                check([(0, 72, 1), (1, 16, 1)])            # no list and no communication
                np.testing.assert_array_equal(c.read(c.number), before)
            del inputs, net

    def test_mixed(self):
        """Replay one step as long readers join short ones, drafts get shorter, and a slot crosses the index budget."""
        c = self.cards
        if c.n < 2:
            self.skipTest('several cards')
        # Two long readers share a repeated page (ties) but write to pages of their own.
        pages = [[1], [2], [3], [4], [0]*4+[5], [0]*32+[6]]
        steps = ([(3, 112, 1), (0, 61, 1), (1, 2047, 1), (2, 160, 1)],
                 [(3, 113, 1), (0, 62, 1), (1, 2048, 1), (2, 161, 1), (4, 4*PAGE, 4)],
                 [(4, 4*PAGE+3, 1), (1, 2049, 3), (2, 162, 2), (0, 63, 1), (3, 114, 1)],
                 [(5, 32*PAGE, 4)],                         # quarters on four cards of Nano
                 [(0, 64, 5)],                              # one KV read for several query tiles of Qwen4
                 [(3, 115, 1), (5, 32*PAGE+2, 2)],
                 [(5, 32*PAGE+4, 1)],                       # one long row
                 [(2, 164, 2), (1, 2052, 1), (0, 68, 3), (4, 4*PAGE+4, 1)])

        def step():
            q, iq = net.net.write(p, rows, at, x, apart)
            choice = net.net.choose(iq, rows)
            y = net.net.look(p, q, rows, at, choice)
            with mock.patch.object(c, 'n', 1):               # every card searches all rows by itself
                local = net.net.choose(iq, rows)
            return choice, y, local, net.net.look(p, q, single, at, local)

        single = Rows(c, 8)
        for shape in QWEN4, NANO:
            best = shape.budget//shape.every
            net = Sparse(c, shape, pages, apart=shape == QWEN4)
            net.fill([61, 2047, 160, 112, PAGE, PAGE])
            inputs, at, trace = net.of(8), {**net.at, **net.apart}, None
            rows, p, x, _, _, apart = inputs
            for runs in steps:
                # For the reference look, each row has a list of its own, even in a short draft.
                one = [Run(slot, start+i, [0]) for slot, start, count in runs for i in range(count)]
                single.send(one)
                net.give(inputs, runs, net.rng.standard_normal((len(one), net.hidden), 'f'))
                if trace is None:
                    step()
                    trace = c.tt.begin_trace_capture(c.mesh, cq_id=0)
                    choice, y, local, want = step()
                    c.tt.end_trace_capture(c.mesh, trace, cq_id=0)
                c.tt.execute_trace(c.mesh, trace, cq_id=0, blocking=True)
                for got, expected in zip(c.read(choice), c.read(local)):
                    for run, a, b in zip(one, got, expected):
                        size = best if (run.start+1)//shape.every > best else 0
                        self.assertEqual(a[0], size)
                        np.testing.assert_array_equal(a[:1+size], b[:1+size])
                out = read(c, y)
                self.assertTrue(np.isfinite(out).all())
                np.testing.assert_array_equal(out.view('u4'), read(c, want).view('u4'))
            c.tt.release_trace(c.mesh, trace)

    def test_wrap(self):
        """One scan per pass. The last worker gets nine pages, three batches: the next two straddle the end of its four-batch buffer.
        The third pass finds its start again only if each push ends at or before the end."""
        start = 8*self.cards.grid.x*self.cards.grid.y*32
        n = start//PAGE+1
        net = Sparse(self.cards, NANO, [range(i*n, (i+1)*n) for i in range(3)])
        net.fill([start]*3)
        with mock.patch.object(lookup, 'SCORES', 4):
            self.run_steps(net, [(8, (0, start, 1), (1, start, 1), (2, start, 1))])

    def test_shared(self):
        """At 160,000 positions Nano chooses for eight readers in several passes. They share 39 pages, not the ones they write to.
        A pair of batches of keys straddles the end of the circular buffer before the last pass (test_wrap)."""
        if 'RAPIDTT_SIMULATED' in os.environ:
            raise unittest.SkipTest('test_wrap takes the same path with shorter sequences')
        c, start = self.cards, 159999
        net = Sparse(c, replace(NANO, heads=4*c.n), [[*range(39), 39+i] for i in range(8)])
        net.state.context = 1 << 20                             # room for the scores as in a full layer, without that many pages of data
        for plane in net.net.keys, net.net.values:
            data = np.concatenate([net.packed(net.rng.standard_normal((PAGE, 1, 256), 'f')) for _ in range(net.state.pages)])
            net.write(plane, [data]*c.per_host)
        keys = pack(net.rng.standard_normal((net.state.pages*PAGE, 128), 'f'), 'bfp8')
        net.write(net.net.index, [keys]*c.per_host)
        inputs, x = net.of(8), net.rng.standard_normal((8, net.hidden), 'f')

        def step(slots):
            net.give(inputs, [(i, start, 1) for i in slots], x[slots])
            y, choice = net.compute(inputs)
            groups = net.chosen(choice, [[(r, i, start) for r, i in enumerate(slots)]]*c.per_host)
            return groups, read(c, y)[:, :len(slots)]

        groups, y = step(list(range(8)))
        self.assertTrue(np.isfinite(y).all())
        for i in range(8):
            alone, row = step([i])
            self.assertEqual(len(groups[i]), NANO.budget)
            np.testing.assert_array_equal(groups[i], alone[0])
            np.testing.assert_array_equal(y[:, i:i+1].view('<u4'), row.view('<u4'))

    def test_passes(self):
        """The scores of all rows find no place on a core at the same time."""
        with mock.patch.object(lookup, 'SCORES', 4):
            for shape in QWEN4, NANO:
                self.some(shape)


class Speed(unittest.TestCase):
    """How long the programs of a step take: bin/rapidtt python -m tests.on_cards tests.test_nn_lookup.Speed. The numbers are not looked at."""
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)

    def time(self, name, shape, pages, steps, lengths, part=None):
        """steps: how many rows, and of how many sequences. These all have the same pages. part: that of Sparse"""
        from tools import measure
        net = Sparse(self.cards, shape, [range(pages)]*8, part=part)
        keys = pack(net.rng.standard_normal((pages*PAGE//shape.every, 128)), 'bfp8')
        net.write(net.net.index, [keys]*self.cards.per_host)
        for most, slots in steps:
            inputs, each = net.of(most), most//slots
            for length in 0, *lengths:                          # the first time to compile and record
                start, x = max(0, length-each), net.rng.standard_normal((most, net.hidden), 'f')
                if most > 32:                                   # Rows beside each other want much the same, as in a real text.
                    x[:, net.w['iq'].columns.start:net.w['iq'].columns.stop] *= .4
                    x[:, net.w['iq'].columns.start:net.w['iq'].columns.stop] += .92*net.rng.standard_normal((1, len(net.w['iq'].columns)))
                net.give(inputs, [(slot, start, each) for slot in range(slots)], x)
                if length:
                    measure.step(self.cards, f'{name}: {slots} times {each} rows at {length} positions', lambda: net.replay(most),
                                 times=200 if most <= 32 else 10)
                else:
                    net.compute(inputs)
                    net.record(most)

    def test_all(self):
        """Sequences that are not longer than what a row looks at"""
        for name, shape in (('Qwen4', QWEN4), ('Qwen4, one of four cards', replace(QWEN4, heads=4, kv=1)),
                            ('Nano, one of four cards', replace(NANO, heads=4))):
            self.time(name, shape, 1, ((1, 1), (8, 8), (32, 8)), (512, 2048))

    def test_some(self):
        """Longer ones"""
        pages = 4 if 'RAPIDTT_SIMULATED' in os.environ else 256
        for name, shape in ('Qwen4', QWEN4), ('Nano, one of four cards', replace(NANO, heads=4)):
            self.time(name, shape, pages, ((1, 1), (8, 1), (8, 8), (32, 8)), (2*PAGE, pages*PAGE//8, pages*PAGE))

    def test_chunk(self):
        """Many rows of a prompt: the first ones, and behind 16,384 and 131,072 positions. K, V and keys of all of them, and what the last one of so many
        cards does for its own ones. This is without the products with the matrices."""
        pages, rows = (2, 128) if 'RAPIDTT_SIMULATED' in os.environ else (33, 2048)
        for model, shape, *several in ('Qwen4', QWEN4, 4, 1, 2), ('Nano', NANO, 4, 2), ('Flash', FLASH, 4):
            for n in several:
                self.time(f'{model}, one of {n} cards' if n > 1 else model, shape, pages, ((rows, 1),),
                          [length for length in (rows, 4*PAGE+rows, 32*PAGE+rows) if length <= pages*PAGE], (n-1, n) if n > 1 else None)

    def test_large(self):
        """What a card does for each of its rows, if a chunk has more of them"""
        rows, pages = (256, 512) if 'RAPIDTT_SIMULATED' in os.environ else (2048, 4096, 8192), 6
        for name, part, sizes in ('Qwen4', None, rows[:2]), ('Qwen4, one of 4 cards', (3, 4), rows[::2]):
            for most in sizes:
                self.time(name, QWEN4, pages, ((most, 1),), (most, 4*PAGE+most), part)

    def test_fidelity(self):
        """What the bits cost that two phases leave out"""
        for fidelity in 'HiFi2', 'HiFi3', 'HiFi4':
            with mock.patch.object(Attend, 'fidelity', fidelity):
                for name, part in ('Qwen4', None), ('Qwen4, one of 4 cards', (3, 4)):
                    self.time(f'{name}, {fidelity}', QWEN4, 5, ((2048, 1),), (2048, 4*PAGE+2048), part)

    def test_ends(self):
        """How the cores share the lists best: lookup.ENDS"""
        for name, shape, part in ('Qwen4', QWEN4, None), ('Qwen4, one of 4 cards', QWEN4, (3, 4)), ('Nano, one of 2 cards', NANO, (1, 2)):
            for end in (0, 13, 27, 40) if shape.every == 4 else (0, 8, 16):
                with mock.patch.dict(lookup.ENDS, {shape.every: end}):
                    self.time(f'{name}, ENDS {end}', shape, 5, ((2048, 1),), (2048, 4*PAGE+2048), part)

    def test_profile(self):
        """What the cores wait for: python3 -B -m tools.measure --cards 1 --test tests.test_nn_lookup.Speed.test_profile"""
        self.time('Qwen4, one of 4 cards', QWEN4, 5, ((2048, 1),), (4*PAGE+2048,), (3, 4))


if __name__ == '__main__':
    unittest.main()
