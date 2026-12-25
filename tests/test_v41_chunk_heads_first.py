"""The attention of the first rows of a text (chunk_heads_pool.direct), whose queries see their window and at most 512 records, all of those before them: the
same bits as the general programs have (chunk_heads_pool.append), the answers of NumPy, and how long both take.

    tools/sim 1 -m unittest tests.test_v41_chunk_heads_first
    python3 -B -m tools.measure --cards 1 --minutes 3 --test tests.test_v41_chunk_heads_first
"""
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.v41 import kv_plan, executor, chunk_heads_pool
from tests import kv_formats
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.chunk_heads import mailbox
from rapidtt.v41.chunk_views import View
from rapidtt.v41.chunk_matrix_shapes import HEADS
from rapidtt.spec import HUB, MODEL
from tests import v41_small
from tests.on_cards import cards
from tools import measure

DIM, SLOT = MODEL.attention.head_dim, 3
LAYER = {ratio: next(i for i, l in enumerate(MODEL.layers) if l.mixer.lookup and l.mixer.lookup.ratio == ratio) for ratio in (1, 2)}


def tiles(rows):
    """[tiles, 32, 32] from BF16 tiles of four faces."""
    faces = (rows.astype('I') << 16).view('f').reshape(-1, 2, 2, 16, 16)
    return faces.transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)


class DirectAttention(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)
        kv_plan.configure_paged(8, 1 << 17)
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)
        self.dev = SimpleNamespace(tt=self.cards.tt, cards=[self.cards.mesh])
        self.storage = Storage(self.dev, 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)

    def panel(self, layer, start, live, last, rng):
        """The queries at 32 positions from `start` on, `live` of them, what they see, and the attention of NumPy. The last panel of a block reads its
        window in the ring of all slots, the others from a copy."""
        g = Graph(self.storage, HUB, 32, [])
        self.addCleanup(g.close)
        g.layer = layer
        spec, ratio = kv_plan.plan(layer, 32), MODEL.layers[layer].mixer.lookup.ratio
        ctrl = executor.panel_controls([start], SLOT)
        ctrl[live:, 1], ctrl[live:, 2:4] = kv_plan.SLOTS, 0
        v41_small.write(g.ctrl, ctrl)
        q = (rng.standard_normal((32, HEADS, DIM), 'f')/8).astype('f')
        words = np.zeros((32*HEADS, DIM), 'f')                          # row 16*query+k: columns 32*k.. of all heads, in two faces
        for k in range(HEADS):
            words[k::HEADS] = q[:, :, 32*k:32*k+32].reshape(32, HEADS, 2, 16).transpose(0, 2, 1, 3).reshape(32, -1)
        queries = g.empty(32*HEADS, DIM)
        v41_small.write(queries, words)
        raw = g.empty(HEADS*DIM//32, 512)
        out = View(raw, HEADS*DIM//32, 1024, g.tt.bfloat16, 2048, 0)
        coeff = g.const(np.tile(np.array([1, 0], 'f'), (32, 64)))               # cosines and sines of no rotation
        capacity = kv_plan.plane_rows(spec.capacity)
        records = g.cache(f'attn.global.{spec.source}', capacity, spec.value_words)
        rows = np.arange(max(0, start+32-160), start+32)
        ring = np.zeros(((kv_plan.SLOTS if last else 1)*160, DIM), 'f')
        ring[SLOT*160*last+rows % 160] = self.window[rows]
        window = g.cache(f'attn.window.{layer}', *ring.shape) if last else g.empty(*ring.shape)
        v41_small.write(window, ring)
        selected = g.empty(32, MODEL.index.keep)
        want = np.zeros((HEADS, 32, DIM))
        sinks = g.weights[f'blk.{layer}.attn_sinks.weight'].cpu().to_numpy().view('f').reshape(-1)[:HEADS].astype('d')
        for i in range(live):
            p = start+i
            keys = np.concatenate([self.window[max(0, p-127):p+1], self.records[:(p+1)//ratio]]).astype('d')
            x = q[i].astype('d') @ keys.T * DIM**-.5
            peak = np.maximum(x.max(1), sinks)
            e = np.exp(x-peak[:, None])
            want[:, i] = e @ keys / (e.sum(1)+np.exp(sinks-peak))[:, None]
        return (g, queries, window, records, selected, coeff, out), raw, want

    def programs(self, ratio, start, live):
        """The general ones and the other one, for 128 rows of a block: ([(function, tensors, program)...] of each), the outputs, and what NumPy has."""
        rng, layer = np.random.default_rng(1223), LAYER[ratio]
        near = lambda n: rng.standard_normal((n, DIM), 'f')
        self.window, codes = kv_formats.official_fp8(near(1024)), kv_formats.encode(near(1024))
        self.records = kv_formats.decode(codes)
        self.graph = g = Graph(self.storage, HUB, 32, [])
        self.addCleanup(g.close)
        g.layer = layer
        pages = np.full(kv_plan.page_table_shape(), 0xffffffff, 'I')
        pages[SLOT] = np.arange(pages.shape[1]) % kv_plan.TOTAL_PHYS_PAGES
        v41_small.write(kv_plan.page_table(g), pages)
        g.weights[f'blk.{layer}.attn_sinks.weight'] = g.const(np.linspace(-1, 2, 64, dtype='f')[None])
        spec = kv_plan.plan(layer, 32)
        plane = g.cache(f'attn.global.{spec.source}', kv_plan.plane_rows(spec.capacity), spec.value_words)
        rows = np.zeros(tuple(plane.shape), 'I')
        rows[:len(codes)] = codes
        v41_small.write(plane, rows)
        terms, raw, want = zip(*(self.panel(layer, start+32*i, max(0, min(32, live-32*i)), i == 3, rng) for i in range(4)))
        chunk_heads_pool.direct(terms)
        direct, general = terms[0][0].ops.pop(), []
        for some in terms[:2], terms[2:]:
            chunk_heads_pool.append(some, g.const(np.zeros((1, 16), 'I')))
            general.append(some[0][0].ops.pop())
        return general, [direct], raw, want

    def test_answers(self):
        for ratio, start, live in (1, 0, 128), (1, 384, 128), (1, 384, 70), (2, 896, 128):
            with self.subTest(ratio=ratio, start=start, live=live):
                general, direct, raw, want = self.programs(ratio, start, live)
                answers = []
                for ops in general, direct:
                    for x in raw:
                        v41_small.write(x, np.full(tuple(x.shape), 0x7fc07fc0, 'I'))
                    for fn, tensors, desc in ops:
                        fn(tensors, desc)
                    self.assertFalse(v41_small.read(mailbox(self.graph)).any())     # what the next program counts from
                    answers.append([v41_small.read(x, '<u2').copy() for x in raw])
                for i, (one, other, w) in enumerate(zip(*answers, want)):
                    np.testing.assert_array_equal(other, one)
                    got = tiles(other.reshape(-1, 1024)).reshape(HEADS, DIM//32, 32, 32).transpose(0, 2, 1, 3).reshape(HEADS, 32, DIM)
                    there = max(0, min(32, live-32*i))
                    self.assertFalse(got[:, there:].any())
                    np.testing.assert_allclose(got[:, :there], w[:, :there], atol=.02)

    def test_times(self):
        general, direct, *_ = self.programs(1, 384, 128)

        def run(ops):
            for fn, tensors, desc in ops:
                fn(tensors, desc)
        measure.program(self.cards, 'attention of the rows 384..512, the general programs', lambda: run(general))
        measure.program(self.cards, 'attention of the rows 384..512, that of the first rows', lambda: run(direct))


if __name__ == '__main__':
    unittest.main()
