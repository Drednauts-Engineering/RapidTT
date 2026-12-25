"""The programs for many patches (nn/patches.py), against the same in NumPy:
bin/rapidtt python -m tests.on_cards tests.test_nn_patches, or tools/sim 1."""
from itertools import groupby
import os
import unittest

import numpy as np

from rapidtt.nn import patches
from rapidtt.nn.patches import Entry, Exit, Shape
from rapidtt.nn.weights import pack
from rapidtt.spec import CONFIG, model
from tests import vision_reference as reference
from tests.nn_time import us
from tests.on_cards import cards, once, soil
from tools import measure

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


def distance(got, want):
    """Of every row from the right one, relative to its length: the median and the largest."""
    d = np.linalg.norm(got-want, axis=-1)/np.linalg.norm(want, axis=-1)
    return f'{np.median(d):.4f}, at most {d.max():.4f}', float(d.max())


def five_bits(x):
    """Values as a Layer makes them."""
    return patches.near(x, 5)


def paged(a, head, back=False):
    """q, k, v or a as TT-NN has to get or gives them, for whom each of their tiles is a page, while for nn/patches.py the `head` tiles of a row of a
    head are one. a: [..., rows, numbers], where these pages are 8, 16..."""
    *_, rows, width = a.shape
    tiles = a.reshape(-1, rows//32, 32, width//32, 32).swapaxes(2, 3)
    flat = tiles.reshape(-1, 32, 32)
    page, i = np.divmod(np.arange(len(flat)), head//32)
    assert len(flat)//(head//32) % 8 == 0
    there, out = (page//8*(head//32)+i)*8+page % 8, np.empty_like(flat)
    if back:
        out = flat[there]
    else:
        out[there] = flat
    return out.reshape(tiles.shape).swapaxes(2, 3).reshape(a.shape)


def whole(rows):
    """So many tiles of patches that their pages are a multiple of 8."""
    return -(-rows//8)*8


def norm(x, centered, eps):
    return reference.rms(x-x.mean(-1, keepdims=True) if centered else x, eps)


class Layer(unittest.TestCase):
    often = 1, 1                                            # programs in a recording, and replays of it
    few = None                                              # cores that have patches at most, of each group
    groups = None                                           # of cores in a Layer, if not as many as it takes
    fine = True                                             # all bits of the keys count
    careful = False                                         # the attention for scores of any size

    def setUp(self):
        self.cards, self.rng = cards(trace_bytes=16 << 20), np.random.default_rng(0)
        self.addCleanup(self.cards.close)
        soil(self.cards)
        self.made = {}

    def weights(self, s):
        """Those of a layer of this Shape, with random numbers."""
        w, heads = {}, s.heads*s.head
        for name, inputs, outputs in (('qk', s.dim, 2*heads), ('v', s.dim, heads), ('out', heads, s.dim),
                                      ('up', s.dim, s.inner*(1+(s.activation == 'swiglu'))), ('down', s.inner, s.dim), ('norm1', 0, s.dim),
                                      ('norm2', 0, s.dim)):
            w[name] = self.rng.normal(0, inputs**-.5, (inputs, outputs)).astype('f') if inputs else self.rng.normal(1, .2, (1, outputs)).astype('f')
            if s.centered:
                w[name+'.bias'] = self.rng.normal(0, .2, (1, outputs)).astype('f')
        for name in 'qk', 'qk.bias', 'v', 'v.bias':
            if name in w:                                   # what fills up a head is 0
                w[name].reshape(len(w[name]), -1, s.head)[..., s.size:] = 0
        return w

    def stream(self, s, *parts):
        """Weights for all tests of this Shape, and on the cards those for a Layer with these parts: back, front."""
        w = self.made.setdefault(s, None) or self.weights(s)
        self.made[s] = w
        if (s, parts) not in self.made:
            five = dict(pack=lambda w, format: pack(patches.near(w, 5), format))
            fits = {name: five for name in ('qk', 'v', 'out', 'up', 'down') if {'qk': 'front', 'v': 'front'}.get(name, name) in s.lofi}
            self.made[s, parts] = patches.Stream(self.cards, np.concatenate([getattr(s, part)(w, fits=fits) for part in parts]))
        return w, self.made[s, parts]

    def patches(self, rows, dim):
        x = self.rng.normal(0, 1, (rows*32, dim)).astype('f')
        x[:, 3] += 9                                        # one number is much larger, as in real ones
        return x

    def put(self, a, format='bfloat16'):
        a = np.asarray(a, 'f')
        return self.cards.put(a.reshape((1,)*(4-a.ndim)+a.shape), getattr(self.cards.tt, format))

    def room(self, shape, format):
        tt = self.cards.tt
        return tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape(shape), getattr(tt, format), tt.TILE_LAYOUT, buffer_type=tt.BufferType.DRAM),
                                            self.cards.mesh)

    def put_heads(self, a, room):
        """q, k or v, [heads, rows, head], with room for so many tiles of rows. What is behind the rows is no number that anybody may use."""
        full = np.full((len(a), 32*room, a.shape[-1]), 9e9, 'f')
        full[:, :a.shape[1]] = a
        return self.put(paged(full, a.shape[-1]), 'bfloat8_b')

    def time(self, name, run):
        """us of these programs"""
        return us(self.cards, run, *self.often)

    def cut(self, part):
        part.few = self.few
        if self.groups:
            part.divide = lambda rows: [(self.groups, 0, rows)]

    def start(self, e, rows):
        rng, n = self.rng, 32*rows
        if e not in self.made:
            sizes = {'embed': (.05, 3*e.side**2), 'embed.bias': (.2, 1), **({'table': (.3, e.table**2)} if e.table else {}),
                     **({'first.bias': (.2, 1)} if e.centered else {})}
            w = {name: rng.normal(0, size, (inputs, e.dim)).astype('f') for name, (size, inputs) in sizes.items()}
            if e.norm:
                w['first'] = rng.normal(1, .2, (1, e.dim)).astype('f')
            self.made[e] = w, patches.Stream(self.cards, e.start(w))
        (w, stream), part, tt = self.made[e], patches.Start(self.cards, e), self.cards.tt
        self.cut(part)
        pixels = reference.bf16(rng.uniform(-1, 1, (n, e.side, e.side, 3)).astype('f'))
        lines = np.pad(pixels.reshape(n, e.side, -1), ((0, 0), (0, 0), (0, e.line-3*e.side))).reshape(n, -1)
        on_pixels, on_x, near, places = self.put(lines), self.room((1, 1, n, e.dim), 'bfloat16'), None, 0
        if e.table:
            index, share = rng.permuted(np.tile(np.arange(e.table**2), (n, 1)), axis=1)[:, :4], reference.bf16(rng.uniform(0, 1, (n, 4)).astype('f'))
            share[::3, 1:3] = 0                             # those say nothing: the same row can stand there twice
            index[::3, 1] = index[::3, 0]
            near = self.cards.put((index.astype('<u4') | share.view('<u4')).reshape(1, 1, rows, -1), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
            places = (w['table'][index]*share[..., None]).sum(1)
        took = self.time(f'start, {rows} rows', lambda: part.run(on_pixels, near, on_x, stream, rows))
        want = pixels.transpose(0, 3, 1, 2).reshape(n, -1) @ w['embed']+w['embed.bias']+places
        if e.norm:
            want = norm(want, e.centered, e.eps)*w['first']+w.get('first.bias', 0)
        text, far = distance(self.cards.read(on_x)[0][0, 0], want)
        print(f'start {e.dim} {e.side} {e.table} {e.norm}, {rows} rows: off by {text}, {took:.0f} us', flush=True)
        self.assertLess(far, .005)

    def end(self, e, rows):
        """rows: tiles of tokens. As behind the layers of the releases, one number of every patch is a giant, and the shift of the norm, if there is one,
        takes it away: what rounding does to its weights must not stay."""
        rng, n, tt = self.rng, 32*rows, self.cards.tt
        x, order = self.patches(patches.CELL*rows, e.dim), rng.permutation(n)
        x[:, 5] += 60
        widths = [patches.CELL*e.dim, *(outputs for outputs, _ in e.joins)]
        if e not in self.made:
            w = {'last': rng.normal(1, .2, (1, e.dim)).astype('f')}
            for i, (a, b) in enumerate(zip(widths, widths[1:])):
                w[f'join.{i}'] = rng.normal(0, a**-.5, (a, b)).astype('f')
                if e.centered:
                    w[f'join.{i}.bias'] = rng.normal(0, .2, (1, b)).astype('f')
            if e.centered:
                w['last.bias'] = rng.normal(0, .2, (1, e.dim)).astype('f')
                w['last.bias'][0, 5] = -w['last'][0, 5]*norm(x, True, e.eps)[:, 5].mean()
            self.made[e] = w, patches.Stream(self.cards, e.end(w, e.seen(self.patches(1, e.dim)+60*(np.arange(e.dim) == 5))), e.cast)
        (w, stream), part = self.made[e], patches.End(self.cards, e)
        self.cut(part)
        tokens = n-7
        order = np.where(order < tokens, order, patches.NOBODY).astype('<u4')           # some rows are no tokens
        on_x, on_order = self.put(x), self.cards.put(order.reshape(1, 1, rows, 32), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
        out = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 1, tokens, widths[-1])), tt.uint16, tt.ROW_MAJOR_LAYOUT), self.cards.mesh)
        took = self.time(f'end, {rows} rows', lambda: part.run(on_x, on_order, out, stream, rows))
        t = (norm(x, e.centered, e.eps)*w['last']+w.get('last.bias', 0)).reshape(n, -1)
        for i, (_, kind) in enumerate(e.joins):
            t = t @ w[f'join.{i}']+w.get(f'join.{i}.bias', 0)
            t = {'gelu': reference.gelu, 'gelu_tanh': reference.gelu_tanh}[kind](t) if kind else t
        if e.last is not None:
            t = norm(t, False, e.last)
        want = np.empty((tokens, widths[-1]), 'f')
        want[order[order != patches.NOBODY]] = t[order != patches.NOBODY]
        text, far = distance(reference.widen(self.cards.read(out)[0][0, 0]), want)
        print(f'end {e.dim} {e.joins} {e.last}, {rows} rows, {part.divide(rows)}: off by {text}, {took:.0f} us', flush=True)
        self.assertLess(far, .03)

    def layer(self, s, rows, *parts, more=0):
        """What a Layer does to x, and the queries, keys and values that it makes. parts: back, front, or both. more: tiles of patches that have room
        and are not computed."""
        parts = parts or ('back', 'front')
        (w, stream), heads, head, part, all = self.stream(s, *parts), s.heads, s.head, patches.Layer(self.cards, s), 32*(rows+more)
        x, a = self.patches(rows+more, s.dim), self.rng.normal(0, 1, (all, heads*head)).astype('f')
        angles = self.rng.uniform(0, 6, (all, head//2)).astype('f')
        self.cut(part)
        on_a = on_turns = out = None
        if 'back' in parts:
            full = np.full((32*whole(rows+more), heads*head), 9e9, 'f')
            full[:all] = a
            on_a = self.put(paged(full, head), 'bfloat8_b')
        if 'front' in parts:
            on_turns = self.put(patches.near(np.stack([np.cos(angles), np.sin(angles)], -1), 7).reshape(all, head))
            out = [self.room((1, heads, 32*whole(rows+more), head), 'bfloat8_b') for _ in 'qkv']
        on_x = self.put(x)
        part.run(on_x, on_a, on_turns, out, stream, rows)
        y, got = self.cards.read(on_x)[0][0, 0], [paged(self.cards.read(t)[0][0], head, True)[:, :32*rows] for t in out or ()]
        took = self.time(f'{" and ".join(parts)}, {rows} rows', lambda: part.run(on_x, on_a, on_turns, out, stream, rows))
        name = f'{" and ".join(parts)} {s.activation} {s.dim} {s.inner} {heads}x{head}, {rows} rows, {part.divide(rows)}'
        self.assertTrue((y[32*rows:] == reference.bf16(x)[32*rows:]).all())
        want, far = x[:32*rows], []
        if 'back' in parts:
            want = want+a[:32*rows] @ w['out']+w.get('out.bias', 0)
            u = (norm(want, s.centered, s.eps)*w['norm2']+w.get('norm2.bias', 0)) @ w['up']+w.get('up.bias', 0)
            if s.activation == 'swiglu':
                gate, u = u.reshape(len(u), -1, 2, 32).transpose(2, 0, 1, 3).reshape(2, len(u), -1)
                u = gate/(1+np.exp(-gate))*u
            else:
                u = {'gelu': reference.gelu, 'gelu_tanh': reference.gelu_tanh}[s.activation](u)
            want = want+u @ w['down']+w.get('down.bias', 0)
            text, most = distance(y[:32*rows]-x[:32*rows], want-x[:32*rows])
            far.append(most)
            print(f'{name}: x off by {text}, {took:.0f} us', flush=True)
        if 'front' in parts:                                    # from the x that is there
            h = norm(y[:32*rows], s.centered, s.eps)*w['norm1']+w.get('norm1.bias', 0)
            qk = (h @ w['qk']+w.get('qk.bias', 0)).reshape(len(h), heads, 2, head).transpose(2, 1, 0, 3)
            a, b, cos, sin = qk[..., ::2], qk[..., 1::2], np.cos(angles[:32*rows]), np.sin(angles[:32*rows])
            want = [*np.stack([a*cos-b*sin, b*cos+a*sin], -1).reshape(qk.shape),
                    (h @ w['v']+w.get('v.bias', 0)).reshape(len(h), heads, head).swapaxes(0, 1)]
            if s.ones:
                want[2][..., -16:] = 1
            for n, g, t in zip('qkv', got, want):
                text, most = distance(g, t)
                far.append(most)
                print(f'{name}: {n} off by {text}, {took:.0f} us', flush=True)
        self.assertLess(max(far), .035)

    def attend(self, heads, head, size, tall, hidden, ends, first=0, mine=None, large=1, parts=1, table=None):
        """tall: tiles of keys, those of all cards. mine: tiles of rows of this card, the ones from tile `first` on. hidden, ends: as for
        patches.spread(). table: instead of what that makes of them, the table of this card. large: times this the scores are larger, and
        more than 4 is too much: then the kernel has to say so. parts: programs that share the rows."""
        rng, n, mine = self.rng, 32*tall, mine or tall
        like = rng.normal(0, 1, (heads, n//16, size)).repeat(16, 1)                 # neighbours are alike
        q, k, v = (rng.normal(0, 1, (heads, n, size))+a for a in (like, 1.5*like, 0))
        q *= large
        part = patches.Attend(self.cards, layer(heads=heads, head=head, size=size))
        part.workers, part.fine = part.workers[:self.few], self.fine
        q = q[:, 32*first:32*(first+mine)]
        full = [np.pad(a, ((0, 0), (0, 0), (0, head-size))).astype('f')[None] for a in (q, k if self.fine else five_bits(k), five_bits(v))]
        if part.shape.ones:                                 # as Shape.front() has them
            full[2][..., -16:] = 1
        on = [self.put_heads(a[0], whole(rows)) for a, rows in zip(full, (mine, tall, tall))]
        q, k, v = (paged(self.cards.read(t)[0][0], head, True)[..., :size] for t in on)         # what the card has of them
        hidden, entries = table = table or patches.spread(first//mine+1, mine, hidden, ends)[-1]
        out, alarm = self.room((1, 1, 32*whole(mine), heads*head), 'bfloat8_b'), patches.alarms(self.cards, 3)
        plan = part.plan([table], self.made.setdefault('plans', {}), parts, careful=self.careful)
        took = self.time(f'attend, {mine} rows of {tall}', lambda: [part.run(*on, out, plan, alarm, 1, i, careful=self.careful) for i in range(parts)])
        bad = large > 4 and not self.careful
        self.assertEqual(self.cards.read(alarm)[0][0, 0].any(-1).tolist(), [False, bad, False])
        if bad:
            return
        got = paged(self.cards.read(out)[0][0, 0], head, True)[:32*mine].reshape(32*mine, heads, head)[..., :size]
        some = np.arange(0 if first else hidden, 32*entries[-1][0], max(1, n//400))
        want, start = np.zeros((len(some), heads, size), 'f'), 0
        for end, group in groupby(entries, lambda entry: entry[0]):
            keys = np.concatenate([np.arange(32*a+(0 if a else hidden), 32*b) for _, a, b, _ in group])
            of, start = np.flatnonzero((some >= start) & (some < 32*end)), 32*end
            for h in range(heads):
                s = q[h, some[of]] @ k[h, keys].T*size**-.5
                p = np.exp(s-s.max(-1, keepdims=True))
                want[of, h] = p/p.sum(-1, keepdims=True) @ v[h, keys]
        text, far = distance(got[some].reshape(len(some), -1), want.reshape(len(some), -1))
        print(f'attend {heads}x{head}, {mine} rows of {tall}: off by {text}, {took:.0f} us', flush=True)
        self.assertLess(far, .1)

    def meanwhile(self, heads, head, size, rows, hidden, *used):
        """The attention of patches that all see all, while the keys and values are on their way. used: how many tiles of them each card has, up to
        `rows`."""
        n, cards = self.cards.n, self.cards
        if n == 1:
            self.skipTest('there is no other card')
        s, sent, rows = layer(heads=heads, head=head, size=size), rows, whole(rows)
        tall = 32*rows
        like = self.rng.normal(0, 1, (heads, n*tall//16, size)).repeat(16, 1)
        q, k, v = (self.rng.normal(0, 1, (heads, n*tall, size))+a for a in (like, 1.5*like, 0))
        full = [np.pad(a, ((0, 0), (0, 0), (0, head-size))).astype('f') for a in (q, k, five_bits(v))]
        if s.ones:
            full[2][..., -16:] = 1
        on_q = cards.put(np.stack([paged(a, head) for a in full[0].reshape(heads, n, tall, head).swapaxes(0, 1)]), cards.tt.bfloat8_b, split=0)
        own = np.arange(n*tall)//tall == np.arange(n)[:, None]
        both = [cards.put(np.stack([paged(np.where(mine[:, None], a, 0).astype('f'), head) for mine in own]), cards.tt.bfloat8_b, split=0)
                for a in full[1:]]
        part, wire = patches.Attend(cards, s), self.made.setdefault(('wire', s), patches.Wire(cards, s))
        out, alarm = self.room((1, 1, tall, heads*head), 'bfloat8_b'), patches.alarms(cards, 1)
        plan = part.plan(patches.around(cards.shape, rows, hidden, used[:n]), self.made.setdefault('plans', {}), wire=wire)
        took = self.time(f'attend meanwhile, {rows} rows', lambda: part.run(on_q, *both, out, plan, alarm, 0, wire=wire, sent=sent))
        self.assertFalse(any(t.any() for t in cards.read(alarm)))
        for i, got in enumerate(cards.read(out), cards.first):
            some = np.arange(i*tall+hidden*(i == 0), i*tall+32*used[i], max(1, tall//200))
            if not len(some):
                continue
            keys = np.concatenate([np.arange(j*tall+hidden*(j == 0), j*tall+32*used[j]) for j in range(n)])
            want = np.zeros((len(some), heads, size), 'f')
            for h in range(heads):
                scores = q[h, some] @ k[h, keys].T*size**-.5
                p = np.exp(scores-scores.max(-1, keepdims=True))
                want[:, h] = p/p.sum(-1, keepdims=True) @ v[h, keys]
            got = paged(got[0, 0], head, True).reshape(tall, heads, head)[some-i*tall, :, :size]
            text, far = distance(got.reshape(len(some), -1), want.reshape(len(some), -1))
            print(f'attend {heads}x{head} meanwhile, {sent} rows on card {i} of {n}: off by {text}, {took:.0f} us', flush=True)
            self.assertLess(far, .1)

    def wire(self, s, tall, rows):
        """Each card has `tall` tiles of patches, and the first `rows` of them get to the others."""
        n, tall = self.cards.n, whole(tall)
        if n == 1:
            self.skipTest('there is no other card')
        both, on = [self.rng.normal(0, 1, (s.heads, n*tall*32, s.head)).astype('f') for _ in 'kv'], []
        place = np.arange(n*tall*32)//(tall*32), np.arange(n*tall*32) % (tall*32) < rows*32     # whose a patch is, and whether it goes
        for t in both:
            own = np.stack([paged(np.where((place[0] == i)[:, None], t, 0), s.head) for i in range(n)])
            on.append(self.cards.put(own, self.cards.tt.bfloat8_b, split=0))
        wire = self.made.setdefault(('wire', s), patches.Wire(self.cards, s))
        took = self.time(f'wire, {rows} rows', lambda: wire.run(*on, rows))
        for name, t, got in zip('kv', both, on):
            for i, card in enumerate(self.cards.read(got), self.cards.first):
                there = place[1] | (place[0] == i)
                far = abs(paged(card.reshape(t.shape), s.head, True)-np.where(there[:, None], t, 0)).max()
                self.assertLess(far, .05, f'{name} on card {i}')
        print(f'wire {s.heads}x{s.head}, {rows} rows of each of {n} cards: {took:.0f} us', flush=True)


def layer(dim=128, heads=2, head=96, size=None, inner=224, activation='gelu', centered=True, lofi=()):
    return Shape(dim, heads, head, size or head, inner, activation, centered, 1e-5, tuple(lofi))


@once
class Programs(Layer):
    groups = 1

    def test_start(self):
        """As three releases have it, by one group of cores, two and three. Some cores have several passes."""
        for some in Entry(128, 16, 12, '', 1e-6), Entry(192, 14, 0, 'rms', 1e-5), Entry(192, 14, 8, 'layer', 1e-5):
            self.few = None
            self.start(some, 3)
            for self.groups in range(1, some.width//2+1):
                self.few = 2
                self.start(some, 5)

    def test_end(self):
        """As three releases have it."""
        for some in (Exit(192, ((256, 'gelu'), (192, None)), True, 1e-6, None), Exit(192, ((192, None), (256, 'gelu_tanh'), (192, None)), False, 1e-5, None),
                     Exit(192, ((256, 'gelu'), (192, 'gelu'), (384, None)), True, 1e-5, 1e-5),
                     Exit(192, ((256, 'gelu'), (192, 'gelu'), (384, None)), True, 1e-5, 1e-5, double=False)):
            for self.groups in 2, 3:                        # each has two columns of every matrix
                self.few = None
                self.end(some, 2)
                self.few = 2
                self.end(some, 5)

    def test_layer(self):
        """All parts and activations. One row for a core, then two."""
        for self.few in None, 2:
            self.layer(layer(head=64, activation='gelu_tanh'), 3)
            self.layer(layer(head=96, size=72), 3, 'back')
            self.layer(layer(head=96, size=72), 3, 'front', more=2)
            self.layer(layer(192, 2, 128, activation='swiglu', centered=False), 3)

    def test_lofi(self):
        """Some matrices with weights of five bits, and all."""
        for lofi in ('front', 'out', 'up'), ('down',), patches.LOFI:
            for self.few in None, 2:
                self.layer(layer(head=96, size=72, lofi=lofi), 3)
                self.layer(layer(192, 2, 128, activation='swiglu', centered=False, lofi=lofi), 3)

    def test_attend(self):
        self.attend(2, 96, 72, 9, 7, [9])
        self.attend(2, 96, 96, 14, 0, [2, 5, 13])
        self.attend(4, 128, 128, 12, 31, [12], 4, 4)
        self.attend(2, 96, 96, 40, 9, None, 20, 5, table=(9, [(4, 20, 38, 0), (4, 0, 17, 0)]))       # the last cards of an image can have room, too
        self.fine = False
        self.attend(2, 96, 72, 9, 7, [9])
        self.fine, self.few = True, 3                       # several pieces of work for a core, of all lengths
        self.attend(4, 96, 96, 43, 3, [11, 43], parts=3)
        self.attend(2, 96, 96, 9, 0, [9], large=2)
        self.attend(2, 96, 96, 9, 0, [9], large=5)          # too large

    def test_any_scores(self):
        """The attention that takes the keys twice."""
        self.careful = True
        self.attend(2, 96, 72, 9, 7, [9], large=5)
        self.attend(4, 128, 128, 20, 31, [20], 4, 4, large=8)
        self.attend(2, 96, 96, 9, 0, [9], large=16)
        self.few = 3
        self.attend(2, 96, 96, 43, 3, [11, 43], large=.1, parts=2)

    def test_wire(self):
        """tools/sim 2 and 4. Again and again, for the counts go on."""
        for heads, head, tall, rows in ((2, 96, 5, 4), (2, 128, 3, 3), (3, 64, 1, 1), (2, 96, 35, 33), (2, 96, 5, 5)):
            self.wire(layer(heads=heads, head=head), tall, rows)

    def test_meanwhile(self):
        """tools/sim 2 and 4, too. The image ends on the last card or on one before, or every card has some room left."""
        others = self.cards.n-1
        self.meanwhile(2, 96, 72, 5, 9, *[5]*others, 4)
        self.meanwhile(2, 128, 128, 3, 0, *[3]*others, 0)
        self.meanwhile(4, 96, 96, 7, 31, *[7]*others, 7)
        self.meanwhile(4, 96, 96, 7, 31, 2, 6, 0, 5)
        self.meanwhile(2, 96, 96, 18, 5, 18, 17, 2, 18)     # several blocks of keys from each card

    def test_passes(self):
        """Cores with two tiles of patches in a pass, then with one, or none."""
        self.few = 2
        self.layer(layer(head=64), 5)
        self.layer(layer(192, 2, 64, activation='swiglu', centered=False), 7, more=2)

    def test_groups(self):
        """Two, three and five groups of cores, each with a part of the columns: one pass, then some, the last ones without rows for a core."""
        for self.groups, dim in (2, 128), (3, 192), (5, 384):
            for self.few, rows in (None, 3), (2, 7):
                self.layer(layer(dim, 4, 64, inner=608, activation='gelu_tanh'), rows)
                self.layer(layer(dim, 5, 128, inner=352, activation='swiglu', centered=False), rows)

    def test_divide(self):
        """As the costs say, on 110 cores."""
        part = patches.Layer(self.cards, layer(320, inner=384))
        for rows, programs in {1: [(5, 0, 1)], 20: [(5, 0, 20)], 21: [(3, 0, 21)], 33: [(3, 0, 33)], 34: [(2, 0, 34)], 53: [(2, 0, 53)],
                               54: [(3, 0, 54)], 67: [(1, 0, 67)], 108: [(1, 0, 108)], 128: [(1, 0, 108), (5, 108, 20)], 150: [(1, 0, 108), (2, 108, 42)],
                               172: [(1, 0, 108), (3, 108, 64)], 200: [(1, 0, 200)]}.items():
            self.assertEqual(part.divide(rows), programs)
        self.assertEqual(patches.Layer(self.cards, layer()).divide(5), [(2, 0, 5)])             # no two columns of each matrix for three

    def test_two_programs(self):
        """The rows that are left when every core has one."""
        self.groups = None
        s = layer(192, inner=384)
        part = patches.Layer(self.cards, s)
        for left, groups in (3, 3), (34, 2):
            all = part.cores[1]
            self.assertEqual(part.divide(all+left), [(1, 0, all), (groups, all, left)])
            self.layer(s, all+left)

    def test_pace(self):
        """Cores without patches in the last pass are ahead of the others, for many blocks of weights."""
        self.few = 3
        self.layer(layer(512, 8, 64, inner=1024), 8)


@unittest.skipIf(SIMULATED, 'its times mean nothing')
@once
class Speed(Layer):
    """The layers of the releases, for as many patches as a large image has, and a smaller one."""
    often = 8, 5

    def test_groups(self):
        """The rows that a card of four has of an image of 1,024x1,024 pixels, and as many as two groups of cores can have."""
        for name in 'mistral-5-nano', 'muse-glimmer-1.5', 'qwen4-35b-a3b':
            s = Shape.of(model.load(CONFIG/f'models/{name}.json').vision)
            for rows in 43, 46, 54:
                for self.groups in 2, 3:
                    print(name, end=' ')
                    super().layer(s, rows)

    def test_qwen4(self):
        self.layer('qwen4-35b-a3b', 128, 288, 64, 32)

    def test_mistral5(self):
        self.layer('mistral-5-nano', 172, 288, 86, 43)

    def test_glimmer(self):
        self.layer('muse-glimmer-1.5', 172, 512, 86, 43)

    def test_attend(self):
        """Of an image of 1,024x1,024 pixels, the rows that the fullest of one card, two and four has. Then those of Muse Glimmer within windows."""
        for name, keys, cards in (('qwen4-35b-a3b', 128, (128, 64, 32)), ('mistral-5-nano', 172, (172, 86, 43)), ('muse-glimmer-1.5', 172, (172, 88, 46))):
            s = Shape.of(model.load(CONFIG/f'models/{name}.json').vision)
            for rows in cards:
                for self.fine in True, False:
                    print(name, 'HiFi2' if self.fine else 'LoFi', end=' ')
                    self.attend(s.heads, s.head, s.size, keys, 0, None, keys-rows, rows, table=(0, [(rows, 0, keys, 0)]))
        self.fine = True
        for some in (4, 32, 32, 32, 32, 10, 10, 10, 10), (4, 32, 32, 10, 10), (4, 32, 10):
            print('windows of', name, end=' ')
            self.attend(s.heads, s.head, s.size, sum(some), 28, np.cumsum(some).tolist())

    def test_wire(self):
        """Of two cards or four: images of 3,840 patches and 9,216, or 4,096 and 16,384."""
        for name, *sizes in ('qwen4-35b-a3b', 120, 288), ('mistral-5-nano', 120, 288), ('muse-glimmer-1.5', 128, 512):
            for rows in sizes:
                print(name, rows, end=': ')
                s, each = Shape.of(model.load(CONFIG/f'models/{name}.json').vision), rows//self.cards.n
                self.wire(s, each, each)
                self.meanwhile(s.heads, s.head, s.size, each, 5, *(min(each, rows-first) for first in range(0, rows, each)))

    def layer(self, name, *sizes):
        v = model.load(CONFIG/f'models/{name}.json').vision
        s = Shape.of(v)
        for rows in sizes:
            print(name, end=' ')
            super().layer(s, rows)
            for ends in [rows], *([[*range(32, rows+1, 32)]] if v.window else []):
                print(name, end=' ')
                self.attend(s.heads, s.head, s.size, rows, 5, ends)


@unittest.skipIf(SIMULATED, 'its times mean nothing')
class Ledger(Layer):
    """Where the time of the programs goes, for as many patches of 3,840 as one card has, or each of four:
    python -m tools.measure --cards 1 --test tests.test_nn_patches.Ledger.test_qwen4"""
    def time(self, name, run):
        measure.program(self.cards, f'{self.kind}, {name}', run, times=100)
        return 0

    def layer(self, kind):
        self.kind, v = kind, model.load(CONFIG/f'models/{kind}.json').vision
        s = Shape.of(v)
        for rows in (120, 60, 30):
            super().layer(s, rows)
            self.attend(s.heads, s.head, s.size, 120, 0, [120], 120-rows, rows)

    def test_attend(self):
        """Some of Speed.test_attend."""
        for name, keys, rows in ('qwen4-35b-a3b', 128, 128), ('qwen4-35b-a3b', 128, 32), ('mistral-5-nano', 172, 172):
            self.kind, s = name, Shape.of(model.load(CONFIG/f'models/{name}.json').vision)
            self.attend(s.heads, s.head, s.size, keys, 0, None, keys-rows, rows, table=(0, [(rows, 0, keys, 0)]))
        self.kind, s = 'windows', Shape.of(model.load(CONFIG/'models/muse-glimmer-1.5.json').vision)
        for some in (4, 32, 32, 32, 32, 10, 10, 10, 10), (4, 32, 10):
            self.attend(s.heads, s.head, s.size, sum(some), 28, np.cumsum(some).tolist())

    def test_qwen4(self):
        self.layer('qwen4-35b-a3b')

    def test_mistral5(self):
        self.layer('mistral-5-nano')

    def test_glimmer(self):
        self.layer('muse-glimmer-1.5')


if __name__ == '__main__':
    unittest.main()
