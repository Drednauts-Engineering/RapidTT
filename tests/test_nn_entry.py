"""The streams that the draft layer of Qwen4 begins with (nn/entry.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_entry.Streams

How long they take behind a chunk: python3 -B -m tools.measure --cards 1 --test tests.test_nn_entry.Speed"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn.rows import Rows, Run
from tests import qwen4_reference as reference, test_nn_next
from tests.on_cards import cards, soil
from tests.test_nn_gated import bf16, matrices, off
from tools import measure

TOKENS, SLOTS = 96, 3


class Model(unittest.TestCase):
    """A part of the model with weights of its own, of this size."""
    HIDDEN, RANK, trace = 512, 64, 0
    put = test_nn_next.Next.put

    def setUp(self):
        from rapidtt.nn.engine import State
        from rapidtt.nn.entry import Entry
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.gated_chunk import GatedChunk
        from rapidtt.nn.weights import Weights, Writer
        self.cards = cards(trace_bytes=self.trace)
        self.addCleanup(self.cards.close)
        soil(self.cards)
        rng, HIDDEN, RANK = np.random.default_rng(3), self.HIDDEN, self.RANK
        self.rng = rng
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        w = {f'{i}.{name}': (a, dict(norm='fp32', inject='bf16').get(name, 'bfp8')) for i in range(2)
             for name, a in matrices(rng, HIDDEN, RANK, not i).items()}
        w |= {'embed': (rng.standard_normal((TOKENS, HIDDEN), 'f'), 'bf16'), 'draft.embed_norm': (1+.2*rng.standard_normal((1, HIDDEN), 'f'), 'fp32'),
              'draft.hidden_norm': (1+.2*rng.standard_normal((1, 4*HIDDEN), 'f'), 'fp32'),
              **{f'draft.{m}': (rng.standard_normal((HIDDEN, HIDDEN), 'f')/HIDDEN**.5, 'bfp8') for m in ('embed', 'hidden')}}
        out = Writer(folder, {})
        for name, (a, format) in w.items():
            out.add(name, a, format)
        out.close()
        weights = Weights(folder)
        self.w = {name: weights.values(name).astype('d') for name in w}
        self.net = GatedStreams(self.cards, HIDDEN, RANK)
        self.reads = [self.net.read(weights, str(i)) for i in range(2)]
        self.entry = Entry(self.cards, weights, 'draft', HIDDEN, State(self.cards, SLOTS, 4, 4096))
        self.gates = GatedChunk(self.cards, HIDDEN)
        self.of_chunk = [self.gates.read(weights, str(i)) for i in range(2)]
        self.kept = {}

    def chunk(self, rows, start, count, slot, format='bfloat8_b'):
        """What a chunk has at its end: its rows, the streams before the last y, this y, in BFP8 as the experts of Qwen4 give it, and the tokens
        behind the rows. The numbers of all."""
        c, most = self.cards, rows.most
        put = lambda a: c.put(a[None, None], c.tt.bfloat16, split=2)
        first, second = (bf16(self.rng.standard_normal((most, self.HIDDEN), 'f')*np.exp(self.rng.standard_normal((most, 1), 'f'))) for _ in 'ab')
        room, tokens = self.gates.room(most//c.n), self.rng.integers(0, TOKENS, most)
        rows.send([Run(slot, start, [0]*count)])
        self.gates.begin(room, put(first), self.of_chunk[0])
        w = {m: self.w[f'0.{m}'] for m in ('norm', 'down', 'up', 'inject')}
        h = np.stack([first]*4, 1).astype('d')
        h = reference.write(h, second, reference.read(h, w)[1])
        return room, c.tt.typecast(put(second), getattr(c.tt, format)), c.put(tokens[None].astype('<u4'), c.tt.uint32, layout=c.tt.ROW_MAJOR_LAYOUT), h, tokens


class Streams(Model):
    def get(self, s):
        """The streams [rows of the tile, 4, hidden]."""
        tt = self.cards.tt
        a = np.asarray(s.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(0, 0)).__array__()).view('<f4')
        return a.reshape(5, -1, self.HIDDEN)[:4].swapaxes(0, 1).astype('d')

    def streams(self, tile):
        """Some that are not the same, read last."""
        first, second = (bf16(self.rng.standard_normal((tile, self.HIDDEN), 'f')*np.exp(self.rng.standard_normal((tile, 1), 'f'))) for _ in 'ab')
        s, _ = self.net.begin(self.put(first), self.reads[0])
        self.net.pass_on(s, self.put(second), self.reads[1])
        return s

    def want(self, n, tokens):
        """n: the normed streams of the row before each."""
        e = reference.rms(self.w['embed'][tokens], self.w['draft.embed_norm'][0]) @ self.w['draft.embed']
        return n @ self.w['draft.hidden']+e[:, None]

    def normed(self, h):
        return reference.rms(h.reshape(len(h), -1), self.w['draft.hidden_norm'][0]).reshape(h.shape)

    def test_rows(self):
        tables = {most: Rows(self.cards, most) for most in (1, 8, 16, 32)}
        for most, how, *runs in ((8, 'step', (0, 0, 3), (2, 0, 4)), (32, 'step', (2, 4, 20), (1, 0, 9)), (1, 'step', (0, 3, 1)), (8, 'last', (0, 4, 1), (2, 24, 1), (1, 9, 1)),
                                 (8, 'again', (0, 4, 1), (2, 24, 1), (1, 9, 1)), (32, 'step', (0, 2, 32)), (8, 'step', (2, 11, 2), (1, 9, 6)), (16, 'step', (1, 15, 7), (2, 13, 4)),
                                 (32, 'last', *((slot, p, 1) for slot, p in ((0, 34), (1, 15), (2, 13))))):
            rows, tokens, at, n = tables[most], [], 0, sum(count for _, _, count in runs)
            for slot, start, count in runs:
                tokens.append(self.rng.integers(0, TOKENS, count))
            rows.send([Run(slot, start, t.tolist()) for (slot, start, _), t in zip(runs, tokens)])
            tokens = np.concatenate(tokens)
            s = self.streams(rows.tile) if how != 'last' else None
            mine = self.normed(self.get(s)) if s is not None else None
            before = np.zeros((n, 4, self.HIDDEN))
            for slot, start, count in runs:
                for i, p in enumerate(range(start, start+count)):
                    if how == 'again':
                        before[at] = mine[at]
                    elif p:
                        before[at] = mine[at-1] if i else self.kept[slot, p-1]
                    if how == 'step':
                        self.kept[slot, p] = mine[at]
                    at += 1
            got = self.get(getattr(self.entry, how)(*([] if s is None else [s]), rows))[:n]
            want = self.want(before, tokens)
            error = [off(g, w) for g, w in zip(got, want)]
            print(f'{how}, {most} rows, runs {runs}: {max(error):.1e} at most', flush=True)
            self.assertLess(max(error), 1e-2)

    def test_chunks(self):
        """The streams of the rows of a chunk, what the draft layer reads of them, and a row that goes on behind it."""
        c, step = self.cards, Rows(self.cards, 1)
        for most, slot, start, count, format in (128, 1, 0, 128, 'bfloat16'), (128, 2, 64, 70, 'bfloat8_b'), (256, 0, 32, 225, 'bfloat8_b'):
            rows = Rows(c, most)
            room, y, after, h, tokens = self.chunk(rows, start, count, slot, format)
            n = self.normed(h)
            want = self.want(n, tokens)
            room, e = self.entry.chunk(room, y, after, rows)
            read = replace(self.of_chunk[1], inject=None)
            self.gates.pass_on(room, e, read)
            streams, x = (c.read(c.gather(t, 2))[0] for t in (room.streams, room.x))
            w = {m: self.w[f'1.{m}'] for m in ('norm', 'down', 'up')}
            error = [off(g, w_) for g, w_ in zip((streams[0].swapaxes(0, 1), x.reshape(most, -1)), (want, reference.read(want, w)))]
            tile = (count-1)//32*32
            for at in sorted({tile, tile+1, (tile+count)//2, count}, reverse=True):         # the sequence goes on there
                last, = tokens_ = self.rng.integers(0, TOKENS, 1)
                step.send([Run(slot, start+at, [int(last)])])
                error.append(off(self.get(self.entry.last(step))[0], self.want(n[at-1:at], tokens_)[0]))
            print(f'a chunk, {count} of {most} rows, slot {slot}: streams, x and the row behind it, or behind some row of its last tile',
                  *(f'{e:.1e}' for e in error), flush=True)
            self.assertLess(max(error), 1e-2)


class Speed(Model):
    """Of the size of Qwen4."""
    HIDDEN, RANK, trace = 2048, 256, 32 << 20

    def test_times(self):
        """What they need at least: the streams three times, y, the tokens and the matrix, and the products with it."""
        for most in 2048, 512:
            rows = Rows(self.cards, most)
            room, y, after, *_ = self.chunk(rows, 0, most, 0)
            read, values = replace(self.of_chunk[1], inject=None), most*self.HIDDEN
            measure.program(self.cards, f'the streams of the draft layer behind a chunk of {most} rows',
                            lambda: self.gates.pass_on(*self.entry.chunk(room, y, after, rows), read), times=24, warm=4,
                            reads=2*(3*4+2)*values, writes=2*3*4*values, macs=4*most*self.HIDDEN**2, fidelity='HiFi3')


if __name__ == '__main__':
    unittest.main()
