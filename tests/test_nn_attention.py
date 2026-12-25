"""Attention of a step (nn/attention.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_attention

The parts of a model on two and four cards have fewer heads, so one card can show all three shapes. On a card it also prints times."""
import os
import time
import unittest
from unittest import mock

import numpy as np

from rapidtt.nn.rows import Rows, Run, everywhere, line
from rapidtt.nn.weights import pack, unpack
from rapidtt.paged_kv import PAGE_TOKENS, PagedKVAllocator
from rapidtt.spec.model import GroupedAttention, HeadNorm, Rope
from tests.on_cards import cards, soil
from tests.test_nn_residual import BFP8, bf16, put, repeated

EPS, DIM, WINDOW = 1e-5, 128, 2048


def rms(x):
    return x/np.sqrt(np.square(x).mean(-1, keepdims=True)+EPS)


def turn(x, positions, theta=5e5):
    """x: [rows, ..., dim]"""
    angle = np.multiply.outer(np.asarray(positions, float), theta**-(np.arange(0, DIM, 2)/DIM))
    cos, sin = (f(angle).reshape(len(x), *[1]*(x.ndim-2), DIM//2) for f in (np.cos, np.sin))
    a, b = x[..., :DIM//2], x[..., DIM//2:]
    return np.concatenate([a*cos-b*sin, b*cos+a*sin], -1)


def bfp8(x):
    return unpack(pack(x.reshape(-1, DIM), 'bfp8'), 'bfp8', (x.size//DIM, DIM)).reshape(x.shape)


class Text:
    """Keys and values of a sequence, for all positions up to the last step."""
    def __init__(self, rng, slot, kv, n):
        self.slot = slot
        self.keys, self.values = bfp8(rms(rng.standard_normal((n, kv, DIM), 'f'))), bfp8(rng.standard_normal((n, kv, DIM), 'f'))


def look(q, keys, values, sees):
    """What the queries [rows, heads, dim] take from keys and values [positions, KV heads, dim]. sees: [rows, positions]"""
    share, out = q.shape[1]//keys.shape[1], np.empty_like(q)
    for h in range(q.shape[1]):
        score = q[:, h] @ keys[:, h//share].T/np.sqrt(DIM)
        score = np.where(sees, score, -np.inf)
        weight = np.exp(score-score.max(-1, keepdims=True))
        out[:, h] = weight/weight.sum(-1, keepdims=True) @ values[:, h//share]
    return out


def expect(shape, text, start, q, k, v, gate, factors):
    """The rows of a run and the keys that they leave. q, gate: [rows, heads, dim]. k, v: [rows, kv, dim]. factors: of a block, for q and k."""
    at = np.arange(start, start+len(q))
    q, k = rms(q)*shape.norm.queries, rms(k)
    if factors is not None:
        q, k = q*factors[0], k*factors[1]
    if shape.rope:
        q, k = turn(q, at), turn(k, at)
    keys, values = np.concatenate([text.keys[:start], k]), np.concatenate([text.values[:start], v])
    seen = np.arange(len(keys))
    sees = (seen <= at[:, None]) & (seen > at[:, None]-(shape.window or 1 << 30)) | (seen >= start) & (factors is not None)
    out = look(q, keys, values, sees)
    return out/(1+np.exp(-gate)) if shape.gated else out, k


class Step(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)
        self.rng = np.random.default_rng(2)

    def put(self, a):
        tt, (rows, width) = self.cards.tt, a.shape
        x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
        return x.to(self.cards.mesh, line(self.cards, width, rows))

    def get(self, x):
        tt = self.cards.tt
        a = np.asarray(x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(0, 0)).__array__())
        return (a.view('<u2').astype('<u4') << 16).view('<f4').reshape(x.shape[-2], x.shape[-1])

    def fill(self, attention, texts, pages):
        """The cache of the attention gets the keys and values of the first positions of some texts, [(text, how many)], and numbers that no
        row may see behind them."""
        for tensor, what in ((attention.keys.tensor, 'keys'), (attention.values.tensor, 'values')):
            a = np.full(tuple(tensor.shape), 9., 'f')
            for text, n in texts:
                p = np.arange(max(0, n-PAGE_TOKENS) if attention.shape.window else 0, n)
                a[text.slot if attention.shape.window else pages[text.slot][p//PAGE_TOKENS], :, p % PAGE_TOKENS] = getattr(text, what)[p]
            self.cards.tt.copy(self.cards.put(a, self.cards.tt.bfloat8_b), tensor)

    def check(self, shape, most, steps, slots=8, pool=12):
        """steps: lists of (slot, first position, rows)."""
        from rapidtt.nn.attention import Angles, Attention
        from rapidtt.nn.engine import State
        rng, tt = self.rng, self.cards.tt
        heads, kv = shape.heads, shape.kv_heads
        state = State(self.cards, slots, pool, pool*PAGE_TOKENS)
        pages = PagedKVAllocator(pool, slots)
        ends = {}
        for step in steps:
            for slot, start, n in step:
                ends[slot] = max(ends.get(slot, 0), start+n)
        for slot in sorted(ends, reverse=True):             # so that the pages do not stand in order
            pages.allocate_for_slot(slot, ends[slot])
        everywhere(self.cards, pages.page_table_host.ravel(), state.table)
        texts = {slot: Text(rng, slot, kv, end) for slot, end in ends.items()}
        at = 0, 4*heads, 4*(heads+kv), 4*(heads+2*kv)
        factors = unpack(pack(1+.3*rng.standard_normal((2, DIM), 'f'), 'bf16'), 'bf16', (2, DIM)) if shape.norm.scaled else None
        attention = Attention(self.cards, state, 0, shape, EPS, at[:3+shape.gated], factors=factors)
        rows, angles = Rows(self.cards, most), Angles(self.cards, Rope(500000, DIM), slots, 1 << 18)
        for number, step in enumerate(steps):
            self.fill(attention, [(texts[slot], start) for slot, start, _ in step], pages.page_table_host)
            n = sum(run[2] for run in step)
            q, gate = (rng.standard_normal((n, heads, DIM), 'f')*np.exp(rng.standard_normal((n, heads, 1), 'f')) for _ in range(2))
            k, v = (rng.standard_normal((n, kv, DIM), 'f') for _ in range(2))
            # Some queries are close to a key: their weights are far from even.
            first = 0
            for slot, start, count in step:
                for r in range(count):
                    for h in range(0, heads, 3):
                        near = max(0, start-1-int(rng.integers(0, 1500)))
                        if start:
                            key = texts[slot].keys[near, h//(heads//kv)]
                            q[first+r, h] = turn(key[None], [-start-r])[0] if shape.rope else key
                first += count
            q, k, v, gate = (unpack(pack(x.reshape(n, -1), 'bf16'), 'bf16', (n, x.size//n)).reshape(x.shape) for x in (q, k, v, gate))
            x = np.concatenate([a.reshape(n, -1) for a in (q, k, v, gate)[:3+shape.gated]], 1)
            tiles = x.shape[1]//32
            each = -(-tiles//110)
            x = np.pad(x, ((0, rows.tile-n), (0, (-tiles % each)*32)))
            runs = [Run(slot, start, [0]*count) for slot, start, count in step]
            rows.send(runs)
            angles.find(rows)
            def cache():
                return [self.cards.read(t)[0].reshape(-1, kv, PAGE_TOKENS, DIM) for t in (attention.keys.tensor, attention.values.tensor)]
            before, x = cache() if shape.norm.scaled else None, self.put(x)
            if not number or 'RAPIDTT_SIMULATED' not in os.environ:             # it takes long in the simulator
                soil(self.cards, number)
            got = self.get(attention.step(x, rows, angles))[:n].reshape(n, heads, DIM)
            keys, values = cache()
            if before:                                      # a block leaves nothing
                np.testing.assert_array_equal((keys, values), before)
            first, worst = 0, 0
            for slot, start, count in step:
                mine = slice(first, first+count)
                want, new = expect(shape, texts[slot], start, q[mine], k[mine], v[mine], gate[mine], factors)
                off = np.sqrt(np.square(got[mine]-want).mean(-1)/np.square(want).mean(-1))
                worst = max(worst, off.max())
                for p in range(start, start+count if before is None else start):
                    page = slot if shape.window else pages.page_table_host[slot][p//PAGE_TOKENS]
                    texts[slot].keys[p], texts[slot].values[p] = new[p-start], v[first+p-start]
                    np.testing.assert_allclose(keys[page, :, p % PAGE_TOKENS], texts[slot].keys[p], atol=.06)
                    np.testing.assert_allclose(values[page, :, p % PAGE_TOKENS], texts[slot].values[p], atol=.06)
                first += count
            print(f'{heads} heads, {kv} KV, window {shape.window}, {step}: {worst:.4f} off at most', flush=True)
            self.assertLess(worst, .1, step)

    def shapes(self, heads, kv):
        for window, rope in ((WINDOW, Rope(500000, DIM)), (None, None)):
            yield GroupedAttention(heads, DIM, kv, rope, HeadNorm(False, 3.87), True, window)

    def test_angles(self):
        """Every run has cos and sin of its positions, again and again."""
        from rapidtt.nn.attention import Angles
        soil(self.cards)
        angles, rng = Angles(self.cards, Rope(500000, DIM), 8, 1 << 20), self.rng
        for most in 8, 32:
            rows = Rows(self.cards, most)
            for lengths in (1,)*8, (most,), (4, 4), (3, 1, 2), (5, 2):
                runs = [Run(slot, int(rng.integers(0, (1 << 20)-32)), [0]*n) for slot, n in enumerate(lengths)]
                rows.send(runs)
                angles.find(rows)
                got = self.cards.read(angles.tensor)[0].reshape(8, 32, DIM)
                for run, tile in zip(runs, got):
                    n = len(run.tokens)
                    places = next(p for p in (1, 4, 8, 16, 32) if p >= n)
                    angle = np.outer(run.start+np.arange(32) % places, 500000.**-(np.arange(64)/64))
                    np.testing.assert_allclose(tile, np.concatenate([np.cos(angle), np.sin(angle)], 1), atol=2e-7)

    def test_one_row(self):
        for heads, kv in (32, 2), (8, 1):
            for shape in self.shapes(heads, kv):
                self.check(shape, 8, [[(1, 0, 1)], [(1, 1, 1)], [(1, 40, 1)], [(1, 2047, 1)], [(1, 2048, 1)], [(1, 4100, 1)]])

    def test_drafts(self):
        """A run of many rows over the edges of tiles, of the window and of the ring; then again from its middle on."""
        for heads, kv in (16, 1), (8, 1):
            for shape in self.shapes(heads, kv):
                self.check(shape, 32, [[(0, 4085, 16)], [(0, 4093, 16)], [(0, 5, 32)]])

    def test_most(self):
        """Eight runs have a column of cores each, and one of them has nearly all rows: no home has more of them."""
        for heads, kv in (32, 2), (8, 1):
            for shape in self.shapes(heads, kv):
                self.check(shape, 32, [[(0, 2050, 25)]+[(i, 40*i, 1) for i in range(1, 8)]])

    def test_blocks(self):
        """Of a draft model: rows that see each other, with factors behind the norm, and without gates."""
        for heads, kv in (32, 8), (8, 2):
            shape = GroupedAttention(heads, DIM, kv, Rope(500000, DIM), HeadNorm(True), False, WINDOW)
            self.check(shape, 32, [[(0, 5, 16)], [(3, 4090, 16)], [(0, 40, 16), (1, 2500, 16)], [(i, 100+700*i, 8) for i in range(4)],
                                   [(i, 60+300*i, 4) for i in range(8)]])
            self.check(shape, 8, [[(2, 3000, 8)], [(1, 7, 4), (2, 2047, 4)]])

    def test_context(self):
        """What the rows of a step leave for the layers of a draft model."""
        from rapidtt.nn.attention import Angles, Attention
        from rapidtt.nn.context import Context
        from rapidtt.nn.engine import State
        rng, depth, slots = self.rng, 3, 8
        for heads, kv in (32, 8), (8, 2):
            shape = GroupedAttention(heads, DIM, kv, Rope(500000, DIM), HeadNorm(True), False, WINDOW)
            state, factors = State(self.cards, slots, 1, PAGE_TOKENS), 1+.3*rng.standard_normal((depth, 2, DIM), 'f')
            layers = [Attention(self.cards, state, l, shape, EPS, (0, 4*heads, 4*(heads+kv)), factors=f) for l, f in enumerate(factors)]
            context = Context(self.cards, layers, EPS, factors[:, 1], [(8*kv*l, 8*kv*l+4*kv) for l in range(depth)])
            for a in layers:
                self.fill(a, [], None)
            kept = np.full((depth, 2, slots, kv, PAGE_TOKENS, DIM), 9., 'f')
            for most, step in ((8, [(3, 0, 1)]), (8, [(3, 1, 1), (0, 4090, 7)]), (32, [(1, 2040, 16)]), (32, [(i, 4085+i, 4) for i in range(8)])):
                rows, angles = Rows(self.cards, most), Angles(self.cards, shape.rope, slots, 1 << 18)
                runs, n = [Run(slot, start, [0]*count) for slot, start, count in step], sum(count for _, _, count in step)
                rows.send(runs)
                angles.find(rows)
                x = np.zeros((rows.tile, depth, 2, kv, DIM), 'f')
                x[:n] = rng.standard_normal((n, *x.shape[1:]))*np.exp(rng.standard_normal((n, depth, 2, kv, 1)))
                x = unpack(pack(x.reshape(rows.tile, -1), 'bf16'), 'bf16', (rows.tile, x[0].size)).reshape(x.shape)
                context.step(self.put(x.reshape(rows.tile, -1)), rows, angles)
                at = np.concatenate([np.arange(start, start+count) for _, start, count in step])
                slot = np.repeat([s for s, _, _ in step], [count for _, _, count in step])
                for l, a in enumerate(layers):
                    for i, r in enumerate(at):
                        kept[l, 0, slot[i], :, r % PAGE_TOKENS] = turn(rms(x[i:i+1, l, 0])*factors[l, 1], [r])[0]
                        kept[l, 1, slot[i], :, r % PAGE_TOKENS] = x[i, l, 1]
                    for want, tensor in zip(kept[l], (a.keys.tensor, a.values.tensor)):
                        got = self.cards.read(tensor)[0].reshape(want.shape)
                        size = np.abs(want).max(-1, keepdims=True)
                        self.assertLess((np.abs(got-want)/size).max(), 2**-6, (heads, step, l))       # one step of BFP8

    def test_many(self):
        for heads, kv in (32, 2), (16, 1):
            for shape in self.shapes(heads, kv):
                self.check(shape, 8, [[(i, 100+700*i, 1) for i in range(8)], [(5, 31, 5), (2, 3000, 1), (0, 64, 2)]])

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time(self):
        """How long the program takes in a recording, one after the other. The cache is empty: that makes no difference."""
        from rapidtt.nn.attention import Angles, Attention
        from rapidtt.nn.engine import State
        tt, many, pool = self.cards.tt, 20, 40
        pages = PagedKVAllocator(pool, 8)
        pages.allocate_for_slot(0, 33*PAGE_TOKENS)
        for slot in range(1, 8):
            pages.allocate_for_slot(slot, 1)
        for heads, kv in (32, 2), (16, 1), (8, 1):
            for shape in self.shapes(heads, kv):
                state = State(self.cards, 8, pool, pool*PAGE_TOKENS)
                everywhere(self.cards, pages.page_table_host.ravel(), state.table)
                attention = Attention(self.cards, state, 0, shape, EPS, (0, 4*heads, 4*(heads+kv), 4*(heads+2*kv)))
                for most in 8, 32:
                    rows, angles = Rows(self.cards, most), Angles(self.cards, Rope(500000, DIM), 8, 1 << 18)
                    tiles = 8*(heads+kv)
                    each = -(-tiles//110)
                    x = self.put(np.zeros((rows.tile, 32*(tiles+-tiles % each)), 'f'))
                    rows.send([Run(0, 0, [0])])
                    attention.step(x, rows, angles)
                    trace = tt.begin_trace_capture(self.cards.mesh, cq_id=0)
                    for _ in range(many):
                        attention.step(x, rows, angles)
                    tt.end_trace_capture(self.cards.mesh, trace, cq_id=0)
                    steps = [[(0, start, n)] for start in (100, 4000, *(() if shape.window else (32000, 131000))) for n in ((1, 8) if most == 8 else (16,))]
                    for step in steps+[[(i, 1000+100*i, most//8) for i in range(8)]]:
                        runs = [Run(slot, start, [0]*n) for slot, start, n in step]
                        rows.send(runs)
                        angles.find(rows)
                        tt.execute_trace(self.cards.mesh, trace, cq_id=0, blocking=True)
                        start = time.monotonic()
                        for _ in range(3):
                            tt.execute_trace(self.cards.mesh, trace, cq_id=0, blocking=True)
                        name = f'{len(step)} x {step[0][2]} rows at {step[0][1]}'
                        print(f'{heads} heads, {kv} KV, window {shape.window}, table of {most}: {name}: '
                              f'{1e6*(time.monotonic()-start)/3/many:.1f} us', flush=True)
                    tt.release_trace(self.cards.mesh, trace)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_marks(self):
        """When the kernels get where."""
        from rapidtt.nn.attention import Angles, Attention
        from rapidtt.nn.engine import State
        from rapidtt.nn.launch import Marks
        names = {(0, 1): 'a core of the line has sent', (1, 1): 'angles read', (3, 1): 'home, lead: input is there', (3, 2): 'home, lead: turned',
                 (0, 5): 'home: queries on their way', (0, 3): 'lead: keys, values given', (0, 4): 'caster: all queries came',
                 (0, 6): 'member: queries came', (1, 2): 'member: all old rows there', (3, 3): 'member: scan begins', (3, 4): 'member: scan ends',
                 (3, 5): 'member: parts packed', (0, 7): 'member: parts sent', (0, 8): 'end: all parts came', (3, 9): 'compute: done',
                 (1, 3): 'results sent over NoC 1', (0, 9): 'over NoC 0'}
        for heads, kv in (8, 1), (16, 1), (32, 2):
            shape = next(self.shapes(heads, kv))
            attention = Attention(self.cards, State(self.cards, 8, 1, PAGE_TOKENS), 0, shape, EPS, (0, 4*heads, 4*(heads+kv), 4*(heads+2*kv)))
            for step in [(0, 4000, 1)], [(0, 4000, 16)], [(i, 1000+100*i, 1) for i in range(8)], [(i, 1000+100*i, 4) for i in range(8)]:
                rows = Rows(self.cards, 8 if step[0][2]*len(step) <= 8 else 32)
                angles = Angles(self.cards, shape.rope, 8, 1 << 18)
                runs = [Run(slot, start, [0]*n) for slot, start, n in step]
                rows.send(runs)
                angles.find(rows)
                tiles = 8*(heads+kv)
                x = put(self.cards, np.zeros((rows.tile, 32*(tiles+-tiles % -(-tiles//110))), 'f'))
                with Marks(self.cards) as marks:
                    for _ in range(3):
                        attention.step(x, rows, angles)
                    print(f'{heads} heads, {kv} KV: {len(step)} x {step[0][2]} rows. us from the start of a core: the first core, the median, the last')
                    print(marks.table(names), flush=True)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time_of_drafts(self):
        from rapidtt.nn.attention import Angles, Attention
        from rapidtt.nn.context import Context
        from rapidtt.nn.engine import State
        for heads, kv in (32, 8), (16, 4), (8, 2):
            shape = GroupedAttention(heads, DIM, kv, Rope(500000, DIM), HeadNorm(True), False, WINDOW)
            state, ones = State(self.cards, 8, 1, PAGE_TOKENS), np.ones((5, 2, DIM), 'f')
            layers = [Attention(self.cards, state, l, shape, EPS, (0, 4*heads, 4*(heads+kv)), factors=f) for l, f in enumerate(ones)]
            context = Context(self.cards, layers, EPS, ones[:, 1], [(8*kv*l, 8*kv*l+4*kv) for l in range(5)])
            for step in [(0, 3000, 1)], [(0, 3000, 8)], [(0, 3000, 16)], [(i, 1000+100*i, 4) for i in range(8)]:
                most = 8 if step[0][2]*len(step) <= 8 else 32
                rows, angles = Rows(self.cards, most), Angles(self.cards, shape.rope, 8, 1 << 18)
                runs = [Run(slot, start, [0]*n) for slot, start, n in step]
                rows.send(runs)
                angles.find(rows)
                tiles = [4*(heads+2*kv), 40*kv]
                x, y = (put(self.cards, np.zeros((most, 32*(n+-n % -(-n//110))), 'f')) for n in tiles)
                print(f'{heads} heads, {kv} KV: {len(step)} x {step[0][2]} rows: a layer {repeated(self.cards, lambda: layers[0].step(x, rows, angles)):.1f} us, '
                      f'the context of all layers {repeated(self.cards, lambda: context.step(y, rows, angles)):.1f} us', flush=True)


class Chunk(unittest.TestCase):
    """The attention of a chunk, from the projections to what the next matrix gets, and what it leaves in the cache."""
    SHAPES = (32, 2), (16, 1), (8, 1)               # heads of queries, of keys and values, that a card has if there are 1, 2 and 4

    def setUp(self):
        self.cards, self.rng = cards(trace_bytes=64 << 20), np.random.default_rng(4)
        self.addCleanup(self.cards.close)

    def room(self, heads, kv, window, most, ends, pool=8, factors=None):
        """An attention, and what it needs for chunks of `most` rows. ends: {slot: positions that it has pages for}"""
        from rapidtt.nn.attention import Attention, Place
        from rapidtt.nn.engine import State
        block, rope = factors is not None, Rope(500000, DIM)
        norm = HeadNorm(True) if block else HeadNorm(False, 3.87)
        shape = GroupedAttention(heads, DIM, kv, rope if window else None, norm, not block, window)
        state, pages = State(self.cards, 8, pool, pool*PAGE_TOKENS), PagedKVAllocator(pool, 8)
        for slot in sorted(ends, reverse=True):             # so that the pages do not stand in order
            pages.allocate_for_slot(slot, ends[slot])
        everywhere(self.cards, pages.page_table_host.ravel(), state.table)
        attention = Attention(self.cards, state, 0, shape, EPS, (0, 4*heads, 4*(heads+kv), 4*(heads+2*kv)), factors=factors)
        return attention, Rows(self.cards, most), Place(self.cards, rope, most), pages.page_table_host

    def numbers(self, *shape):
        """BF16, of different sizes"""
        a = self.rng.standard_normal(shape, 'f')*np.exp(self.rng.standard_normal((*shape[:-1], 1), 'f'))
        return bf16(a)

    def check(self, heads, kv, window, chunks, most=640, factors=None):
        """chunks: (slot, first position, rows, those of them that the slot has)"""
        rng, tt, c = self.rng, self.cards.tt, self.cards
        given = tt.bfloat8_b if factors is None else tt.bfloat16            # as nets/glimmer.py has the projections of the two
        soil(c)
        ends = {}
        for slot, start, n, _ in chunks:
            ends[slot] = max(ends.get(slot, 0), start+n)
        attention, rows, place, pages = self.room(heads, kv, window, most, ends, factors=factors)
        cache = [held.tensor for held in (attention.keys, attention.values)]
        for tensor in cache:
            tt.copy(c.put(rng.standard_normal(tuple(tensor.shape), 'f'), tt.bfloat8_b), tensor)
        kept = [c.read(t)[0].reshape(-1, kv, PAGE_TOKENS, DIM).copy() for t in cache]
        for slot, start, n, again in chunks:
            run = Run(slot, start, [0]*n, again=again)
            rows.send([run])
            place.send(run)
            place.find()
            at, positions = np.arange(start+again, start+n), np.arange(start, start+most)
            page = np.full(len(at), slot) if window else pages[slot][at//PAGE_TOKENS]
            # The queries, keys, values and gates. In a draft model the keys and values, beside something else
            parts = [self.numbers(most, h, DIM) for h in ([heads, kv, kv, heads] if factors is None else [heads, kv, kv])]
            parts[2] = bf16(rms(parts[2]))                  # a weight in BFP8 is nothing if one beside it is 128 times larger: a large value would show that
            if factors is None:                             # open and shut, as far as the format goes
                parts[3][::7] *= bf16(np.float32(400)/np.abs(parts[3][::7]).max(-1, keepdims=True))
            for h in range(0, heads if start else 0, 3):    # some queries are close to a key: their weights are far from even
                near = start-1-rng.integers(0, min(start, 1500), most)
                key = kept[0][slot if window else pages[slot][near//PAGE_TOKENS], h//(heads//kv), near % PAGE_TOKENS]
                parts[0][:, h] = turn(key, -positions) if window else key
            x = c.put(np.concatenate([a.reshape(most, -1) for a in parts], 1)[None, None], given)
            q, k, v, *gate = np.split(c.read(x)[0].reshape(most, -1, DIM), np.cumsum([a.shape[1] for a in parts])[:-1], 1)
            want = rms(k) if factors is None else rms(k)*factors[1]
            new = [turn(want, positions) if window else want, v]
            if factors is None:
                # What the products leave out makes most of the error. Another mistake would be seen with all bits of keys and values.
                found = c.read(attention.chunk(x, rows, place))[0].reshape(most, heads, DIM)[:n]
                with mock.patch.object(attention, 'loose', (False, False)):
                    exact = c.read(attention._attend(x, rows, place))[0].reshape(most, heads, DIM)[:n]
            else:
                attention.keep(x, (4*heads, 4*(heads+kv)), rows, place)
            # The new rows are where they belong, but for the rounding to BFP8, and nothing else has changed.
            for a, b, tensor in zip(kept, new, cache):
                got = c.read(tensor)[0].reshape(a.shape)
                b = b[again:n]
                off = np.abs(got[page, :, at % PAGE_TOKENS]-b).max(-1)/np.abs(b).max(-1)
                self.assertLess(off.max(), 2**-6)            # one step of BFP8
                a[page, :, at % PAGE_TOKENS] = got[page, :, at % PAGE_TOKENS]
                np.testing.assert_array_equal(got, a)
            if factors is None:
                at, seen = np.arange(start, start+n), np.arange(max(0, start-window) if window else 0, start+n)
                keys, values = (a[slot if window else pages[slot][seen//PAGE_TOKENS], :, seen % PAGE_TOKENS] for a in kept)
                q = rms(q[:n])*attention.shape.norm.queries
                want = look(turn(q, at) if window else q, keys, values, (seen <= at[:, None]) & (seen > at[:, None]-(window or 1 << 30)))
                want = want/(1+np.exp(-gate[0][:n]))
                offs = [np.sqrt(np.square(y-want).mean(-1)/np.square(want).mean(-1)) for y in (exact, found)]
                offs = [(np.sqrt(np.square(off).mean()), off.max()) for off in offs]
                print(f'{heads} heads, {kv} KV, window {window}, {n} of {most} rows from {start} on: ' +
                      ', '.join(f'{name} {mean:.4f} off, {worst:.4f} at most' for name, (mean, worst) in zip(('all bits', 'as it is'), offs)), flush=True)
                for off, limits in zip(offs, ((.028, .14), (.055, .28))):         # 1.2 and 1.5 times what a model with these formats finds
                    self.assertLess(off[0], limits[0], (slot, start, n, again))
                    self.assertLess(off[1], limits[1], (slot, start, n, again))

    def test_parts(self):
        """All pieces of a chunk, some, and very few; over the end of the ring, and of a page that has no neighbour; a chunk that ends within a tile, and
        one with rows that the slot has. In a long one a worker gets several heads of the same rows."""
        chunks = [(1, 0, 640, 0), (0, 3840, 607, 0), (1, 640, 33, 0), (2, 384, 300, 96), (0, 8192-64, 5, 0), (3, 1984, 640, 0)]
        for heads, kv in self.SHAPES:
            for window in WINDOW, None:
                self.check(heads, kv, window, chunks)
            self.check(heads, kv, WINDOW, [(3, 1984, 1900, 0)], 1920)

    def test_drafts(self):
        """Only the keys, with their factors, and the values."""
        factors = unpack(pack(1+.3*self.rng.standard_normal((2, DIM), 'f'), 'bf16'), 'bf16', (2, DIM))
        for heads, kv in (32, 8), (8, 2):
            self.check(heads, kv, WINDOW, [(1, 0, 640, 0), (0, 3840, 607, 0), (2, 384, 300, 96)], factors=factors)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there is no time in the simulator')
    def test_time(self):
        c, tt = self.cards, self.cards.tt
        for heads, kv in self.SHAPES:
            for window, first in (WINDOW, 16320), (None, 0), (None, 16320), (None, 128000):
                for most in 640, 1920:
                    attention, rows, place, _ = self.room(heads, kv, window, most, {0: first+most}, pool=40)
                    run = Run(0, first, [0]*most)
                    rows.send([run])
                    place.send(run)
                    place.find()
                    x = c.put(np.zeros((1, 1, most, DIM*2*(heads+kv)), 'f'), tt.bfloat8_b)
                    keep = repeated(c, lambda: attention.keep(x, attention.at[1:3], rows, place), 20)
                    whole = repeated(c, lambda: attention.chunk(x, rows, place), 20)
                    print(f'{heads} heads, {kv} KV, window {window}, {most} rows from {first} on: {whole:.1f} us, {keep:.1f} of them for keys '
                          'and values', flush=True)


if __name__ == '__main__':
    unittest.main()
