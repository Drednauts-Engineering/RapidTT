"""The gated streams of a chunk (nn/gated_chunk.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_gated_chunk.Chunk.test_small

How long a write and a read take: python3 -B -m tools.measure --cards 1 --test tests.test_nn_gated_chunk.Speed"""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools import measure                       # before the cards: it notes which line sends which program
from tests import qwen4_reference as reference
from tests.on_cards import cards, soil
from tests.test_nn_gated import bf16, matrices, off


def loaded(test, net, made):
    """Reads with these weights."""
    from rapidtt.nn.weights import Weights, Writer
    form = dict(norm='fp32', down='bfp8', up='bfp8', inject='bf16')
    folder = Path(test.enterContext(tempfile.TemporaryDirectory()))/'set'
    out = Writer(folder, {})
    for i, w in enumerate(made):
        for name, a in w.items():
            out.add(f'{i}.{name}', a, form[name])
    out.close()
    weights = Weights(folder)
    return [net.read(weights, str(i)) for i in range(len(made))]


class Chunk(unittest.TestCase):
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)
        soil(self.cards)

    def check(self, hidden, rank, rows, form='bfloat16', gives='bf16'):
        """All that a chunk does with the streams: begin, write and read, only write, only read, look at others, and peek and write two. form: of y, gives:
        that of x"""
        from rapidtt.nn.gated_chunk import GatedChunk
        c, rng, net = self.cards, np.random.default_rng(0), GatedChunk(self.cards, hidden)
        net.gives, made = gives, [matrices(rng, hidden, rank, i < 3) for i in range(4)]
        reads, room = loaded(self, net, made), net.room(rows)

        def update():
            y = c.put((rng.standard_normal((rows, hidden), 'f')*np.exp(rng.standard_normal((rows, 1), 'f')))[None, None], getattr(c.tt, form))
            return c.read(y)[0].reshape(rows, hidden), y

        def compare(what, w=None, x=None, seen=None):
            """The streams, and x if there was a read, of h or of what it has `seen`. Gives what they take then."""
            seen = h if seen is None else seen
            want, take = (None, None) if w is None else reference.read(seen, w) if 'inject' in w else (reference.read(seen, w), None)
            error = [off(c.read(room.streams)[0][0].swapaxes(0, 1), h)]
            if w is not None:
                error.append(off(c.read(x or room.x)[0].reshape(rows, hidden), want))
            print(f'{hidden} x {rows}, {what}: streams, x', *(f'{e:.1e}' for e in error), flush=True)
            self.assertLess(error[0], 6e-3)
            self.assertLess(max(error), 1.2e-2 if net.gives == 'bfp8' else 6e-3)
            return take
        y, there = update()
        h = np.stack([y]*4, 1).astype('d')
        net.begin(room, there, reads[0])
        take = compare('begin', made[0])
        y, there = update()
        h = reference.write(h, y, take)
        net.pass_on(room, there, reads[1])
        take = compare('write and read', made[1])
        y, there = update()
        h = reference.write(h, y, take)
        net.pass_on(room, there, None)
        compare('write', None)
        net.pass_on(room, None, reads[2])
        take = compare('read', made[2])
        compare('look', made[3], net.look(room.streams, reads[3])[0])
        for i, read in (0, 1), (2, None):                       # the streams take the first y with the second one
            (y, first), (z, second) = update(), update()
            seen = reference.write(h, y, take)
            net.peek(room, first, reads[i])
            more = compare('peek', made[i], seen=seen)
            h = reference.write(seen, z, more)
            net.pass_on(room, second, None if read is None else reads[read], before=first)
            take = compare('write two', None if read is None else made[read])
        net.pass_on(room, None, reads[0])
        take = compare('read', made[0])
        y, there = update()
        h = reference.write(h, y, take)
        net.pass_on(room, there, reads[3])
        compare('write and the last read', made[3])

    def test_small(self):
        self.check(512, 64, 96)

    def test_rows(self):
        """Fewer rows of tiles than lines and more of them, and rows that do not fill a tile."""
        self.check(512, 64, 17*32+5)
        self.check(512, 64, 20)

    def test_bfp8(self):
        """y or x"""
        self.check(512, 64, 96, 'bfloat8_b')
        self.check(512, 64, 96, gives='bfp8')

    def test_qwen4(self):
        self.check(2048, 256, 2048)


class Speed(unittest.TestCase):
    """A write and a read of the size of Qwen4."""
    def setUp(self, hidden=2048, rank=256):
        from rapidtt.nn.gated_chunk import GatedChunk
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        self.hidden, self.rank, self.rng, self.net = hidden, rank, np.random.default_rng(0), GatedChunk(self.cards, hidden)
        self.read, = loaded(self, self.net, [matrices(self.rng, hidden, rank)])

    def ready(self, rows, kind='a write'):
        """And a read. y is in BFP8, as a chunk has it."""
        c, net = self.cards, self.net
        room, y = net.room(rows), c.put(bf16(self.rng.standard_normal((1, 1, rows, self.hidden), 'f')), c.tt.bfloat8_b)
        net.begin(room, y, self.read)
        return {'a write': lambda: net.pass_on(room, y, self.read), 'a peek': lambda: net.peek(room, y, self.read),
                'a write of two': lambda: net.pass_on(room, y, self.read, before=y)}[kind]

    def test_many(self, rows=2048):
        """Do the streams, x and what they take get the same bits every time? A row that was left out once in some hundred programs did not show in the
        few comparisons with NumPy."""
        c, tt, net = self.cards, self.cards.tt, self.net
        y, room = c.put(bf16(self.rng.standard_normal((1, 1, rows, self.hidden), 'f')), tt.bfloat16), net.room(rows)
        times, first, wrong = 2 if 'RAPIDTT_SIMULATED' in os.environ else 1000, None, []
        for i in range(times):
            net.begin(room, y, self.read), net.pass_on(room, y, self.read), net.peek(room, y, self.read), net.pass_on(room, y, self.read, before=y)
            made = [room.streams, room.x, room.take, room.later]
            first = first or [tt.clone(t) for t in made]
            if any(c.read(tt.sum(tt.ne(a, b)))[0].any() for a, b in zip(made, first)):
                wrong.append(i)
        print(f'{len(wrong)} of {times} runs are not as the first one: {wrong[:20]}', flush=True)
        self.assertEqual(wrong, [])

    def test_times(self):
        """What they need at least: the streams, once or twice, y, x and the weights, and the products with these."""
        for rows in 4096, 2048, 512:
            values, tiles = rows*self.hidden, 4*self.hidden*self.rank//1024
            for kind, ys, written in ('a write', 1, 1), ('a peek', 1, 0), ('a write of two', 2, 1):
                measure.program(self.cards, f'gated: {kind} and a read of {rows} rows', self.ready(rows, kind), times=48, warm=4,
                                reads=4*values*2+ys*values*17//16+2*tiles*1088, writes=4*written*values*2+values*17//16,
                                macs=2*rows*4*self.hidden*self.rank, fidelity='HiFi2')

    def test_stages(self):
        """How far the processors of all cores are, by their clocks, when they are at the marks of nn_gated_chunk*.cpp."""
        from base64 import b64encode
        from zlib import compress
        from rapidtt.nn.launch import Marks
        for rows in 2048, 512:
            with Marks(self.cards) as marks:
                run = self.ready(rows)
                for _ in range(3):
                    run()
                print(f'{rows} rows: marks', b64encode(compress(self.cards.read(marks.words)[0].astype('<u4').tobytes())).decode(), flush=True)


if __name__ == '__main__':
    unittest.main()
