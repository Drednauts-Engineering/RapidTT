"""What n-gram rows add to the residual streams (nn/ngrams.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_ngrams

How long a chunk takes: python3 -B -m tools.measure --cards 1 --test tests.test_nn_ngrams.Speed"""
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from tools import measure                       # before the cards: it notes which line sends which program
from tests import qwen4_reference as reference
from tests.on_cards import cards, soil
from tests.test_nn_gated import bf16, off

HIDDEN, WIDTH = 512, 512


class Step(unittest.TestCase):
    """The products with key and value come from NumPy here: nn/matrix.py has tests of its own."""
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)
        soil(self.cards)

    def tensor(self, a, type, memory):
        tt, (rows, width) = self.cards.tt, a.shape
        x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), type, layout=tt.TILE_LAYOUT, tile=tt.Tile((self.tile, 32)))
        return x.to(self.cards.mesh, memory)

    def streams(self, h):
        """As nn/gated.py has them, [rows, 4, hidden] and the factors of the last read behind them."""
        from rapidtt.nn.rows import line
        tt, flat = self.cards.tt, line(self.cards, HIDDEN, self.tile)
        tall = tt.ShardSpec(flat.shard_spec.grid, (5*self.tile, 32), tt.ShardOrientation.ROW_MAJOR)
        a = np.concatenate([*h.swapaxes(0, 1), np.full((self.tile, HIDDEN), 7)])
        return self.tensor(a, tt.float32, tt.MemoryConfig(flat.memory_layout, tt.BufferType.L1, tall))

    def get(self, x):
        tt = self.cards.tt
        shard = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(0, 0))
        return np.asarray(shard.__array__()).view('<f4').reshape(5, self.tile, HIDDEN)

    def test_runs(self):
        """Sequences go on behind any row of their last step, or begin again, in steps of all sizes."""
        from rapidtt.nn.ngrams import NGramLayer
        from rapidtt.nn.rows import Rows, Run, line
        from rapidtt.nn.weights import Weights, Writer
        rng, n = np.random.default_rng(0), 4*HIDDEN
        w = {name: 1+.2*rng.standard_normal((1, n), 'f') for name in ('key_norm', 'query_norm', 'conv_norm')}
        w.update(taps=rng.standard_normal((4, n), 'f')/2, key=rng.standard_normal((WIDTH, n), 'f')/WIDTH**.5,
                 value=2*rng.standard_normal((WIDTH, HIDDEN), 'f')/WIDTH**.5)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        out = Writer(folder, {})
        for name, a in w.items():
            out.add('ngram.'+name, a, 'fp32')
        out.close()

        class State:
            slots, keep = 3, staticmethod(lambda name, tensor: tensor)
        layer = NGramLayer.__new__(NGramLayer)
        layer.setup(self.cards, Weights(folder), 'ngram', HIDDEN, 3, State, 'ngram.1', 1e-6)
        tables = {}
        # What was computed for each slot so far: the position, and what the convolution saw of the rows before every row
        past, end = {slot: {0: np.zeros((9, n))} for slot in range(3)}, dict.fromkeys(range(3), 0)
        steps = [(8, [(0, 0, 5), (2, 0, 3)]), (8, [(2, 1, 1), (0, 5, 1), (1, 0, 2)]), (1, [(0, 6, 1)]), (32, [(0, 7, 20), (1, 1, 12)]),
                 (8, [(1, 9, 4), (0, 8, 4)]), (8, [(0, 0, 1), (1, 13, 7)])]
        for most, runs in steps:
            if most not in tables:
                tables[most] = Rows(self.cards, most)
            rows = tables[most]
            self.tile, used = rows.tile, sum(count for _, _, count in runs)
            rows.send([Run(slot, start, [0]*count) for slot, start, count in runs])
            h = rng.standard_normal((self.tile, 4, HIDDEN), 'f')*np.exp(rng.standard_normal((self.tile, 4, 1), 'f'))
            e = rng.standard_normal((self.tile, WIDTH), 'f')
            key, value = bf16(e @ w['key']), bf16(e @ w['value'])
            products = self.tensor(np.concatenate([key, value], 1), self.cards.tt.bfloat16, line(self.cards, n+HIDDEN, self.tile))
            s = self.streams(h)
            layer.add(s, products, rows, 0, n//32)
            got, at = self.get(s), 0
            self.assertTrue((got[4] == 7).all(), 'the factors of the read are gone')
            for slot, start, count in runs:
                mine = slice(at, at+count)
                before, want = past[slot][start] if start else np.zeros((9, n)), []
                for r in range(at, at+count):               # one by one, to know what each row leaves
                    y, before = added(h[r:r+1].astype('d'), key[r:r+1], value[r:r+1], w, before)
                    want.append(h[r]+y[0])
                    past[slot][start+r-at+1] = before
                error = off(got[:4, mine].swapaxes(0, 1)-h[mine], np.array(want)-h[mine])
                print(f'{most} rows, slot {slot} at {start}, {count} rows: {error:.1e}', flush=True)
                self.assertLess(error, 5e-3)
                at += count


def added(h, key, value, w, past):
    """reference.ngrams() behind the products with key and value."""
    both = np.concatenate([key, value], 1).astype('d')
    n = key.shape[1]
    pick = dict(w, key=np.eye(both.shape[1])[:, :n], value=np.eye(both.shape[1])[:, n:])
    return reference.ngrams(h, both, pick, past)


class Layer(unittest.TestCase):
    """The whole layer, with random weights."""
    def layer(self, hidden, width, widths, slots=3):
        """And its weights as the cards have them."""
        from rapidtt.nn.ngrams import NGramLayer
        from rapidtt.nn.weights import Weights, Writer
        rng, n = np.random.default_rng(1), 4*hidden
        w = {name: 1+.2*rng.standard_normal((1, n), 'f') for name in ('key_norm', 'query_norm', 'conv_norm')}
        w.update(taps=rng.standard_normal((4, n), 'f')/2, key=rng.standard_normal((width, n), 'f')/width**.5,
                 value=2*rng.standard_normal((width, hidden), 'f')/width**.5)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        out = Writer(folder, {})
        for name, a in w.items():
            out.add('ngram.'+name, a, 'bfp8' if name in ('key', 'value') else 'fp32')
        out.close()
        weights, state = Weights(folder), type('State', (), dict(slots=slots, keep=staticmethod(lambda name, tensor: tensor)))
        return NGramLayer(self.cards, weights, 'ngram', hidden, width, 3, state, 'ngram.1', widths), {
            name: weights.values('ngram.'+name).astype('d') for name in w}


def given(rows, bits):
    """What NGramLayer.feed() wants: of a chunk each host asks for the rows of its cards."""
    def some(first, out):
        out[:len(bits[first:][:len(out)])] = bits[first:][:len(out)]
    return some if rows.chunk else bits


class Chunk(Step, Layer):
    """Chunks and steps that go on from each other. Every card has its part of the rows of a chunk."""
    test_runs = None

    def check(self, steps):
        """steps: (rows of the program, slot, position, rows)"""
        from rapidtt.nn.rows import Rows, Run
        c, rng, tables = self.cards, np.random.default_rng(1), {}
        layer, w = self.layer(HIDDEN, WIDTH, {most for most, *_ in steps})
        past = [{0: np.zeros((9, 4*HIDDEN))} for _ in range(3)]     # of each slot, what the convolution sees before a position
        for most, slot, start, count in steps:
            rows = tables[most] = tables.get(most) or Rows(c, most)
            rows.send([Run(slot, start, [0]*count, [0]*(start+count))])
            self.tile = rows.tile
            height = most if rows.chunk else rows.tile
            h = bf16(rng.standard_normal((height, 4, HIDDEN), 'f')*np.exp(rng.standard_normal((height, 4, 1), 'f')))
            e = bf16(rng.standard_normal((count, WIDTH), 'f'))
            layer.feed(rows, given(rows, (e.view('<u4') >> 16).astype('<u2')))
            if rows.chunk:
                s = c.put(h.swapaxes(0, 1)[None], c.tt.bfloat16, split=2)
                layer.chunk(s, rows)
                got = np.concatenate([part[0] for part in c.read(s)], 1).swapaxes(0, 1)
            else:
                s = self.streams(h)
                layer.step(s, rows)
                got = self.get(s)[:4].swapaxes(0, 1)
            before, more = past[slot][start], []
            for r in range(count):                          # one by one, to know what each row leaves
                y, before = reference.ngrams(h[r:r+1].astype('d'), e[r:r+1].astype('d'), w, before)
                more.append(y[0])
                past[slot][start+r+1] = before
            error = off(got[:count]-h[:count], np.array(more))
            print(f'{most} rows, slot {slot} at {start}, {count} rows: {error:.1e}', flush=True)
            self.assertLess(error, 1.5e-2)                  # the streams are in BF16

    def test_chunks(self):
        self.check([(128, 1, 0, 128), (128, 2, 0, 64),
                    (128, 1, 128, 36), (8, 1, 164, 5),      # the last rows are in two tiles, and on four cards on two of them
                    (32, 2, 64, 26), (32, 2, 90, 20), (128, 2, 96, 128),        # it goes on behind some row of a step
                    (128, 2, 224, 4), (32, 2, 228, 20),     # fewer rows than the convolution sees
                    (128, 0, 0, 128), (32, 0, 96, 12), (32, 0, 108, 20),        # at the beginning of the last tile of a chunk, and behind a row of it
                    (128, 0, 128, 75), (8, 0, 199, 2),
                    (32, 1, 169, 23), (128, 1, 192, 90), (128, 1, 256, 30), (8, 1, 256, 4)])

    def test_tall(self):
        """More rows of tiles than lines of cores."""
        self.check([(640, 0, 0, 640), (640, 0, 640, 300), (32, 0, 940, 12)])


class Speed(Layer):
    """The layer of Qwen4, a chunk of 2,048 rows on every card."""
    def test_times(self, hidden=2048, width=2048):
        from rapidtt.nn.rows import Rows, Run
        self.cards = c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)
        for each in 2048, 512:
            most, rng = each*c.n, np.random.default_rng(0)
            layer, _ = self.layer(hidden, width, [most], 1)
            rows, s = Rows(c, most), c.put(rng.standard_normal((1, 4, each, hidden), 'f'), c.tt.bfloat16)
            rows.send([Run(0, 0, [0]*most, [0]*most)])
            layer.feed(rows, given(rows, (rng.standard_normal((most, width), 'f').view('<u4') >> 16).astype('<u2')))
            tiles = 5*hidden*width//1024
            measure.program(c, f'n-grams: a chunk of {each} rows on a card', lambda: layer.chunk(s, rows), times=32, warm=3,
                            reads=2*each*(9*hidden+width)+1088*tiles, writes=2*each*4*hidden, macs=each*5*hidden*width, fidelity='HiFi3')


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulated card does not stop there')
class Again(Layer):
    """Chunks that go on behind another one, again and again on one card. With a reply for each of the 432 short writes of the first line of cores the NoC of a card stopped for good
    here, on four cards of four, after 5 s to 2 minutes (docs/engine.md, 5). Chunks that begin a text did not do that in 13 minutes."""
    def go_on(self, each, seconds=100., together=8):
        from rapidtt.nn.cards import Recording
        from rapidtt.nn.rows import Rows, Run
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        most, rng, hidden = each*c.n, np.random.default_rng(0), 2048
        layer, _ = self.layer(hidden, hidden, [most], 1)
        tables, s = [Rows(c, most) for _ in range(2)], c.put(rng.standard_normal((1, 4, each, hidden), 'f'), c.tt.bfloat16)
        for i, rows in enumerate(tables):
            rows.send([Run(0, i*most, [0]*most, [0]*(i+1)*most)])
        layer.feed(tables[0], given(tables[0], (rng.standard_normal((most, hidden), 'f').view('<u4') >> 16).astype('<u2')))
        layer.chunk(s, tables[0])                           # compiles the programs, and the slot keeps the rows before the second table
        c.tt.synchronize_device(c.mesh)
        run = Recording(c, lambda: [layer.chunk(s, rows) for _ in range(together//2) for rows in tables])
        begin, n = time.monotonic(), 0
        while time.monotonic() < begin+seconds:
            for _ in range(16):
                run.run()
            c.tt.synchronize_device(c.mesh)             # it says so if a card does not answer any more
            n += 16*together
        print(f'{n} chunks of {each} rows on a card, {1e6*(time.monotonic()-begin)/n:.0f} us each', flush=True)

    def test_large(self):
        self.go_on(2048)

    def test_small(self):
        self.go_on(128)


if __name__ == '__main__':
    unittest.main()
