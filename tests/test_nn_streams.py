"""The residual streams of a step (nn/streams.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_streams"""
import os
import unittest

import numpy as np

from rapidtt.nn.streams import teams
from tests.nn_time import us
from tests.on_cards import cards, count

EPS = 1e-5


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def bfp8(x):
    """16 numbers side by side have the exponent of the largest one."""
    groups = x.reshape(-1, 16)
    step = np.ldexp(1, np.frexp(np.abs(groups).max(1, keepdims=True))[1]-7)
    return (np.clip(np.rint(groups/step), -127, 127)*step).reshape(x.shape)


def norm(x, scale):
    return x/np.sqrt(np.square(x).mean(-1, keepdims=True)+EPS)*scale


class Plan(unittest.TestCase):
    def test_teams(self):
        """Cores that take a row of tiles together, and how many such teams: Nano on four cards, two and one, the norm behind its experts, Flash."""
        for tall, columns, *want in ((16, 96, 6, 16), (32, 96, 3, 32), (64, 96, 3, 36), (32, 24, 3, 32), (64, 24, 3, 36), (16, 176, 6, 16),
                                     (2, 8, 1, 2)):
            self.assertEqual(teams(tall, columns//8, 110), tuple(want))


class Step(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)

    def put(self, a):
        from rapidtt.nn.rows import line
        tt, (rows, width) = self.cards.tt, a.shape
        x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
        return x.to(self.cards.mesh, line(self.cards, width, rows))

    def get(self, x):
        tt = self.cards.tt
        shard = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer().get_shard(tt.MeshCoordinate(0, 0))
        a = np.asarray(shard.__array__())
        a = a.view('<f4') if x.dtype == tt.float32 else (a.view('<u2').astype('<u4') << 16).view('<f4')
        return a.reshape(x.shape[-2], x.shape[-1])

    def test_widths_and_rows(self):
        from rapidtt.nn.streams import Read, Streams
        rng = np.random.default_rng(0)
        # Nano has a tile of a stream on a core, Flash has two. The experts of Nano read 24 tiles: the root adds up 16 at a time.
        for width in 3072, 5632, 768:
            net = Streams(self.cards, width, eps=EPS)
            scales = [1+.1*rng.standard_normal(width, 'f') for _ in range(3)]
            on_card = [net.scale(s) for s in scales]
            for rows in 8, 32:
                first, update = (bf16(rng.standard_normal((rows, width), 'f')*np.exp(rng.standard_normal((rows, 1), 'f'))) for _ in range(2))
                shares, stay, put = rng.random((3, 3), 'f'), rng.random(3, 'f'), rng.random(3, 'f')
                s, lines = net.begin(self.put(first), [Read(*r) for r in zip(shares[:2], on_card)])
                want = np.stack([first]*3)
                lines += net.pass_on(s, self.put(update), stay, put, [Read(shares[2], on_card[2])])
                after = want*stay[:, None, None]+update*put[:, None, None]
                np.testing.assert_allclose(self.get(s).reshape(after.shape), after, atol=1e-5)
                for x, state, share, scale in zip(lines, (want, want, after), shares, scales):
                    exact = norm(np.einsum('s,srd->rd', share, state), scale)
                    self.assertGreater((self.get(x) == bf16(exact)).mean(), .999, (width, rows))      # FP32 inside, rounded once

    @unittest.skipIf(count() == 1, 'one card has nothing to add up')
    def test_reduce(self):
        """The same bits, whether the sum over the cards is a program of its own or not, for the rows that are there. In a trace, for the sums are counted."""
        from rapidtt.nn.cards import Recording
        from rapidtt.nn.rows import Rows, Run
        from rapidtt.nn.streams import Read, Streams
        cards, rng = self.cards, np.random.default_rng(5)
        for width, tile in (3072, 8), (768, 8), (2048, 8), (3072, 32), (768, 32):
            net, rows = Streams(cards, width, eps=EPS), Rows(cards, tile)
            scales = [net.scale(1+.1*rng.standard_normal(width, 'f')) for _ in range(2)]
            read, part = Read([.5, .2, .9], scales[0]), Read([1, 0, 0], scales[1])
            reads = [read, part] if (width, tile) == (3072, 8) else [read]
            first, update = (self.put(bf16(rng.standard_normal((tile, width), 'f'))) for _ in range(2))
            for n in ((1, 5, 8) if tile == 8 else (16, 32)):
                rows.send([Run(0, 3, [1]*n)])
                found = []
                for reduce in False, True:
                    s, _ = net.begin(first, [read])

                    def step(s=s, reduce=reduce):       # norm() gives another line every time, and the sum is made in its place
                        def of(y):
                            return y if reduce else cards.sum(y, rows)
                        lines = net.pass_on(s, of(net.norm(update, part)), [.9]*3, [.1]*3, reads, rows=rows, reduce=reduce)
                        made[:] = [*lines, net.norm(of(net.norm(update, part)), read, rows, reduce)]
                    made = []
                    step()
                    recording = Recording(cards, step)
                    for _ in range(3):
                        recording.run(blocking=True)
                    found.append([self.get(x)[:n] for x in made]+[self.get(s).reshape(3, tile, width)[:, :n]])
                    recording.close()
                for a, b in zip(*found):
                    np.testing.assert_array_equal(a, b, f'{width} columns, {n} rows')
                self.assertGreater(np.abs(found[0][0]).max(), .1)

    @unittest.skipIf(count() == 1, 'one card has nothing to add up')
    def test_letter(self):
        """Flash lends the last mover to a letter. All three counts of the sum must still agree after replay, including on that core."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from rapidtt.nn import push
        from rapidtt.nn.cards import Recording
        from rapidtt.nn.rows import everywhere
        from rapidtt.nn.streams import Read, Streams
        cards, width, rng = self.cards, 5632, np.random.default_rng(127)
        net, cores = Streams(cards, width), cards.grid.x*cards.grid.y
        first, y = (self.put(bf16(rng.standard_normal((8, width), 'f'))) for _ in range(2))
        read = Read([.5, .2, .9], net.scale(np.ones(width, 'f')))
        # Send to sixteen ordinary cores: the simulator has no senders in the memory.
        room, letter = everywhere(cards, 16), [3, 6, 123, 456]
        where = [cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % cards.grid.x, i//cards.grid.x)) for i in range(16)]
        mail = SimpleNamespace(address=room.buffer_address(), senders=[xy.x | xy.y << 16 for xy in where])

        def expect():
            with patch.object(cards, 'ahead', SimpleNamespace(mail=mail)):
                push.ask(cards, letter, room)

        def step():
            s, _ = net.begin(first, [read])
            return net.pass_on(s, net.norm(y, read), [.9]*3, [.1]*3, [read, read], reduce=True, expect=expect)

        want = step()
        before = [a.reshape(cores, -1)[:, 64:73:4].copy() for a in cards.read(cards.exchange.area)]
        recording = Recording(cards, step)
        for _ in range(2):
            recording.run(blocking=True)
        recording.close()
        for old, now, got in zip(before, cards.read(cards.exchange.area), cards.read(room)):
            np.testing.assert_array_equal(now.reshape(cores, -1)[:, 64:73:4]-old, 2)
            np.testing.assert_array_equal(got.reshape(cores, -1)[:16, :4], [letter]*16)
        s, _ = net.begin(first, [read])
        plain = net.pass_on(s, net.norm(y, read), [.9]*3, [.1]*3, [read, read], reduce=True)
        for a, b in zip(want, plain):
            np.testing.assert_array_equal(self.get(a), self.get(b))

    def test_chunk(self):
        from rapidtt.nn.streams import Read, Streams
        rng, tt = np.random.default_rng(0), self.cards.tt
        # Six cores for a row of tiles; eight, with two or three eights of columns each; one; three for two rows
        for width, rows, formats in ((3072, 64, ('bfp8', 'bf16', 'bfp8')), (5632, 96, ('bf16', 'bfp8', 'bf16')), (256, 2048, ('bfp8', 'bfp8', 'bfp8')),
                                     (768, 2048, ('bf16', 'bf16', 'bfp8'))):
            net = Streams(self.cards, width, eps=EPS)
            scales = [bf16(1+.1*rng.standard_normal(width, 'f')) for _ in range(3)]
            on_card = [net.scale(s) for s in scales]
            first, update = (bf16(rng.standard_normal((rows, width), 'f')*np.exp(rng.standard_normal((rows, 1), 'f'))) for _ in range(2))
            shares, stay, put = rng.random((3, 3), 'f'), rng.random(3, 'f'), rng.random(3, 'f')
            reads = [Read(*r) for r in zip(shares, on_card, formats)]
            a, b = (self.cards.put(x[None, None], tt.bfloat16) for x in (first, update))
            s, lines = net.begin(a, reads[:2])
            want = np.stack([first]*3)
            lines += net.pass_on(s, b, stay, put, reads[2:])
            after = bf16(want*stay[:, None, None]+update*put[:, None, None])
            self.assertGreater((self.cards.read(s)[0][0] == after).mean(), .999, width)
            for x, state, share, scale, format in zip(lines, (want, want, after), shares, scales, formats):
                exact = norm(np.einsum('s,srd->rd', share, state), scale)
                off, least = (np.sqrt(np.square(y-exact).mean()/np.square(exact).mean()) for y in (self.cards.read(x)[0][0, 0], bfp8(exact)))
                self.assertLess(off, 4e-3 if format == 'bf16' else 1.1*least, (width, format))
            np.testing.assert_array_equal(self.cards.read(net.norm(a, reads[0])), self.cards.read(lines[0]))       # but for the streams the same
            self.assertEqual(net.pass_on(s, b, stay, put, []), [])          # nobody reads

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'it takes time')
    def test_time(self):
        from rapidtt.nn.streams import Read, Streams
        for width in 3072, 5632:
            net = Streams(self.cards, width)
            scale = net.scale(np.ones(width, 'f'))
            for rows in 8, 32:
                y = self.put(np.random.default_rng(0).standard_normal((rows, width), 'f'))
                s, _ = net.begin(y, [Read([1, 1, 1], scale)])
                for reads in 1, 2:
                    took = us(self.cards, lambda: net.pass_on(s, y, [.9]*3, [.1]*3, [Read([.5]*3, scale)]*reads))
                    print(f'streams: width {width}, {rows} rows, {reads} reads: {took:.2f} us', flush=True)
            for rows in 2048, 1024, 512:
                y = self.cards.put(np.zeros((1, 1, rows, width), 'f'), self.cards.tt.bfloat16)
                s, _ = net.begin(y, [Read([1, 1, 1], scale)])
                for formats in (), ('bfp8',), ('bfp8', 'bf16'):
                    took = us(self.cards, lambda: net.pass_on(s, y, [.9]*3, [.1]*3, [Read([.5]*3, scale, f) for f in formats]), times=10)
                    print(f'streams: width {width}, a chunk of {rows} rows, reads {formats}: {took:.0f} us', flush=True)
        net = Streams(self.cards, 768)
        y, read = self.cards.put(np.zeros((1, 1, 1024, 768), 'f'), self.cards.tt.bfloat16), Read([1, 0, 0], net.scale(np.ones(768, 'f')), 'bfp8')
        print(f'streams: width 768, the norm of 1024 rows: {us(self.cards, lambda: net.norm(y, read), times=10):.0f} us', flush=True)


if __name__ == '__main__':
    unittest.main()
