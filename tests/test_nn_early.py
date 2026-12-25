"""What the experts of a block read before its mixer has written (nn/early.py): tools/sim 1|2 -m unittest tests.test_nn_early"""
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.nn import push
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.early import Early
from rapidtt.nn.launch import Apart, together
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.moe import Experts, Router
from rapidtt.nn.rows import Rows, Run, everywhere
from rapidtt.nn.streams import Read, Streams
from rapidtt.nn.weights import Part, pack
from tests.on_cards import soil
from tests.test_nn_matrix import on_host
from tests.test_nn_moe import BIASED, Cards, Random, bf16
from tests.test_nn_speed import Random as Tiles


class Cores(unittest.TestCase):
    def test_apart(self):
        """What it takes and what it leaves have no core in common, and the kernels count the cores as it does (nn_column.hpp)."""
        for count, others in (42, 6), (42, 12), (42, 0), (49, 48), (66, 10), (70, 40), (110, 0), (96, 0):
            both = Apart.beside(count, others, 110, 11)
            taken = set()
            for apart, n in (both, count), *([(Apart.block(others, 110, 11), others)] if others else []):
                some = apart.cores[:n]
                self.assertEqual(some, [apart.first+i//apart.share*apart.period+i % apart.share for i in range(n)])
                self.assertEqual([(i-apart.first)//apart.period*apart.share+(i-apart.first) % apart.period for i in some], [*range(n)])
                taken |= {*some}
            self.assertEqual(len(taken), count+others)
            self.assertLess(max(taken), 110)
        self.assertIsNone(Apart.beside(49, 96, 110, 11))


class Look(Cards):
    def test_table_and_input(self):
        rng, tt = self.rng, self.cards.tt
        for format, hidden, width in ('bfp8', 5632, 1536), ('bf16', 1536, 768):
            s = replace(BIASED, hidden=hidden, width=width)
            w, bias = Random(rng), rng.standard_normal((1, s.experts)).astype('f')*.2
            w.add('mlp.router', (s.hidden, s.experts), 'bf16')
            w.add('mlp.into', (s.hidden, s.io), format)
            w.have['mlp.bias'] = pack(bias, 'fp32')[None], 'fp32', bias.shape
            early = Early(self.cards, w, 'mlp', Router(self.cards, w, 'mlp', s))
            w.part = lambda name, split, i, n: Part(w.shape(name), w.tiles(name))
            into = Matrix(self.cards, w, Block('mlp.into', None), loose=True)
            places = rng.integers(0, 1 << 32, (s.experts, 2), dtype='<u4')
            experts = SimpleNamespace(places=self.cards.put(places.reshape(1, -1), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
            for most, live in (1, 1), (8, 5), (16, 13), (32, 32):
                rows, x = Rows(self.cards, most), bf16(rng.standard_normal((32 if most > 8 else 8, s.hidden), 'f'))
                rows.send(self.runs(live))
                line = self.put(x)
                chosen, z, _ = early.step(line, rows, experts)
                table = self.read(chosen)
                self.right_table(s, x, dict(router=w.value('mlp.router'), bias=bias), rows, table, places)
                # Same experts, in the same order, with the same weights. Ignore unused space behind the table.
                for a, b in zip(table, self.read(early.router.step(line, rows, experts))):
                    end = 4+int(a[0, 0])*(4+most)
                    np.testing.assert_array_equal(a[:, :end], b[:, :end])
                if most > 8:
                    for a, b in zip(self.read(z), self.read(into.step(line))):
                        np.testing.assert_array_equal(a, b)
                for got in self.read(z):
                    want = x[:live] @ w.value('mlp.into')
                    off = np.sqrt(np.square(got[:live]-want).mean()/np.square(want).mean())
                    print(f'{most} rows, the input through {format}: off by {off:.1e}')
                    self.assertLess(off, .005)
            # Even the empty table waits for both senders, so the two multicasts on NoC 0 cannot meet.
            rows.send([Run(0, 0, [])])
            chosen, empty, _ = early.step(line, rows, experts)
            self.assertTrue((self.read(chosen)[0][:, 0] == 0).all())
            np.testing.assert_array_equal(self.read(z)[0], self.read(empty)[0])

    def test_divided(self):
        """On several cards each makes only its own part of the input of the experts, and gets the others with the sum that comes between them: the same bits as with the whole matrix, there and in
        what the experts give. The sum and the streams are as without them."""
        cards, rng = self.cards, self.rng
        if cards.n == 1:
            self.skipTest('one card')
        s, w = replace(BIASED, hidden=3072, width=768, experts=64, inner=128*cards.n), Random(rng)
        for name, shape, format in (('mlp.router', (s.hidden, s.experts), 'bfp8'), ('mlp.into', (s.hidden, s.io), 'bfp8'), ('mlp.bias', (1, s.experts), 'fp32'),
                                    ('e.up', (s.experts*s.io, s.inner), 'mxfp4'), ('e.down', (s.experts*s.inner, s.io), 'mxfp4')):
            w.add(name, shape, format)
        w.have['mlp.bias'][0][:] = 0
        streams, router, experts = Streams(cards, s.hidden), Router(cards, w, 'mlp', s), Experts(cards, w, 'e', s)
        whole, divided = Early(cards, w, 'mlp', router), Early(cards, w, 'mlp', router, streams)
        self.assertEqual((divided.into.outputs, divided.part), (24//cards.n, (2+24/cards.n)/26))
        read = Read((.5, .25, .125), streams.scale(np.ones(s.hidden, 'f')))
        for most, live in (1, 1), (8, 5), (8, 8), (16, 13), (32, 32):
            rows, tall = Rows(cards, most), 32 if most > 8 else 8
            rows.send(self.runs(live))
            line, y = (self.put(bf16(rng.standard_normal((tall, s.hidden), 'f'))) for _ in range(2))
            sums = []
            for early in whole, divided:
                state, _ = streams.begin(y, [read])
                chosen, z, _ = early.step(line, rows, experts)
                part = self.put(bf16(np.where(np.arange(s.hidden) % 3 == 0, 1.5, -.25)[None].repeat(tall, 0).astype('f')))
                x, = streams.pass_on(state, part, (1., .5, .25), (1., 1., 1.), [read], rows=rows, reduce=True, beside=None if early is whole else z)
                sums.append([np.stack(self.read(a))[:, :live] for a in (part, x, experts.step(z, chosen, rows))])
                if early is whole:
                    want = np.stack(self.read(z))[:, :live]
                else:
                    words = np.stack(cards.read(z.memory)).reshape(cards.n, 110, cards.n*z.each, tall*16).astype('<u4')
                    tiles = np.stack([words[:, z.first+i % z.own//z.each, i//z.own*z.each+i % z.own % z.each] for i in range(24)], 1)          # [cards, tiles, words]
                    values = (np.ascontiguousarray(tiles).view('<u2').astype('<u4') << 16).view('<f4').reshape(cards.n, 24, -1, 2, min(tall, 16), 16)
                    got = values.transpose(0, 2, 4, 1, 3, 5).reshape(cards.n, tall, s.io)[:, :live]
                    np.testing.assert_array_equal(got, want, f'{most} rows')
            for a, b in zip(*sums):
                np.testing.assert_array_equal(a, b, f'{most} rows')
            self.assertTrue(np.any(sums[0][2]))

    def beside(self, heads, width, n, forms):
        """The router with the recurrence beside it gives the same as one after the other: heads of a card, columns of the input of the experts that it makes, and the cards of the model. forms: rows of
        the step -> (cores of the recurrence, the first column of the router, its columns), [(rows of each run, position)]"""
        from rapidtt.nets.mistral5 import Block as Layer
        from tests.test_nn_delta import OnCards, matrices
        cards, rng, tt = self.cards, self.rng, self.cards.tt
        shape = replace(OnCards.shapes(self)['nano'], heads=heads*cards.n)
        delta = OnCards.net(self, shape, matrices(shape, rng), slots=2*max(len(lengths) for _, steps in forms.values() for lengths, _ in steps))
        s, w = replace(BIASED, hidden=3072, width=width), Random(rng)
        w.add('mlp.router', (s.hidden, s.experts), 'bfp8')
        w.add('mlp.into', (s.hidden, s.io), 'bfp8')
        w.add('mlp.bias', (1, s.experts), 'fp32')
        early = Early(cards, w, 'mlp', Router(cards, w, 'mlp', s))
        experts = SimpleNamespace(places=cards.put(rng.integers(0, 1 << 32, (1, 2*s.experts), dtype='<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
        layer = SimpleNamespace(mixer=delta, chosen=SimpleNamespace(early=early), cards=SimpleNamespace(n=n))
        for most, (cores, steps) in forms.items():
            rows, tall = Rows(cards, most), 32 if most > 8 else 8
            count, apart = Layer._apart(layer, rows)
            free = Apart.block(count, apart.all, apart.period)
            self.assertEqual((count, apart.first, apart.share), cores)
            self.assertFalse(set(free.cores) & set(apart.cores))
            twin = max(len(lengths) for lengths, _ in steps)            # the same runs again, with the same past, in other slots
            for lengths, step in steps:
                x = self.put(bf16(rng.standard_normal((tall, s.hidden), 'f')))
                p = self.put(bf16(rng.standard_normal((tall, delta.mix.width), 'f')))
                rows.send([Run(i, step, [0]*n) for i, n in enumerate(lengths)])
                y = delta.recur(p, rows)
                table, z, _ = early.step(x, rows, experts)
                rows.send([Run(i+twin, step, [0]*n) for i, n in enumerate(lengths)])
                with together(cards):
                    found, line, told = early.step(x, rows, experts, apart, delta.of(free, rows))
                    other = delta.recur(p, rows, free, told)
                np.testing.assert_array_equal(self.read(line), self.read(z))
                for a, b in zip(self.read(other), self.read(y)):
                    np.testing.assert_array_equal(a[:sum(lengths)], b[:sum(lengths)])
                for a, b in zip(self.read(found), self.read(table)):
                    end = 4+int(b[0, 0])*(4+rows.most)
                    np.testing.assert_array_equal(a[:, :end], b[:, :end])

    def test_five_lanes(self):
        """A card of a pair: the remaining three runs and the next step are exact with the router beside them."""
        self.beside(12, 768, 2, {8: ((60, 6, 5), [([4], 0), ([4], 4), ([4], 8), ([1]*8, 0), ([1]*8, 1)])})

    def test_many_rows(self):
        """A card of four, which makes a quarter of the input of the experts: with 16 and 32 rows, too, there is room for the recurrence beside the router. Eleven runs and eight go side by side, and
        the others behind them."""
        self.beside(6, 192, 4, {8: ((48, 7, 4), [([1]*8, 0), ([5, 3], 1)]), 16: ((66, 7, 4), [([2]*8, 0), ([2]*8, 2), ([1]*16, 0)]), 32: ((48, 5, 6), [([4]*8, 0), ([4]*8, 4), ([1]*32, 0), ([7, 1, 12, 5, 3], 1)])})

    def test_brought(self):
        """The memory brings the matrices of both before the program (nn_push.hpp: Letter). There is no such processor in the simulator, so the host does here what its senders
        do with the letter: the same bits as if the cores read them."""
        cards, rng, tt = self.cards, self.rng, self.cards.tt
        s = replace(BIASED, hidden=3072, width=768)
        w, bias = Random(rng), rng.standard_normal((1, s.experts)).astype('f')*.2
        w.add('mlp.router', (s.hidden, s.experts), 'bfp8')
        w.add('mlp.into', (s.hidden, s.io), 'bfp8')
        w.have['mlp.bias'] = pack(bias, 'fp32')[None], 'fp32', bias.shape
        early = Early(cards, w, 'mlp', Router(cards, w, 'mlp', s))
        experts = SimpleNamespace(places=cards.put(rng.integers(0, 1 << 32, (1, 2*s.experts), dtype='<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
        letters, flag, wide = everywhere(cards, 64), everywhere(cards, 16), cards.grid.x
        xy = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide)) for i in range(110)]
        ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), [c.x | c.y << 16 for c in xy[:16]], flag, None), wake=lambda *_, **__: [], give=lambda: [], needed=lambda matrix: 9)
        self.addCleanup(setattr, cards, 'ahead', None)
        pages = [self.read(m) for m in (early.router.matrix, early.into.matrix)]
        for most, live, others in (1, 1, 6), (8, 5, 48), (8, 8, 0), (32, 20, 0):
            with self.subTest(rows=most, live=live):
                rows, x = Rows(cards, most), self.put(bf16(rng.standard_normal((32 if most > 8 else 8, s.hidden), 'f')))
                rows.send(self.runs(live))
                apart = early.cores(rows, others)
                cards.ahead = None
                want = [self.read(t) for t in early.step(x, rows, experts, apart)[:2]]
                cards.ahead = ahead
                everywhere(cards, np.zeros(64, '<u4'), letters)
                early.expect(rows, others)
                self.assertTrue(apart == early.apart or not others)
                apart = early.apart
                of = [*apart.cores[24:40], *apart.cores[:24]]           # the cores of the router's columns, and those of the input
                where = [xy[i].y << 6 | xy[i].x for i in of]
                for letter in self.read(letters):
                    self.assertTrue((letter[:16] == letter[0]).all() and not letter[16:].any())
                    lines = letter[0, :36].reshape(-1, 4)
                    self.assertTrue((lines[:, 0] == 2+16*9).all())
                    self.assertEqual(lines[0, 1:].tolist(), [40, early.area.buffer_address(), flag.buffer_address()+4])
                    self.assertEqual(lines[1, 1:].tolist(), [early.router.matrix.buffer_address(), early.into.matrix.buffer_address(), 16])
                    self.assertEqual(lines[2:, 1:].ravel()[:20].tolist(), [a | b << 16 for a, b in zip(where[::2], where[1::2])])
                areas = []
                for router, into in zip(*pages):
                    area = rng.integers(0, 1 << 32, (110, 12*8704//4), '<u4')
                    for i, core in enumerate(of):
                        area[core] = (router[13*i:][:12] if i < 16 else into[13*(i-16):][:12]).reshape(-1)
                    areas.append(area)
                soil(cards, most)                                       # nothing of what was read before may help
                cards.fill(early.area, *areas)
                counted = np.zeros((110, 16), '<u4')
                counted[of, 1] = 12
                cards.fill(flag, counted)
                got = [self.read(t) for t in early.step(x, rows, experts)[:2]]
                for a, b in zip(*(t[0] for t in (got, want))):
                    end = 4+int(b[0, 0])*(4+most)
                    np.testing.assert_array_equal(a[:, :end], b[:, :end])
                np.testing.assert_array_equal(got[1], want[1])
                self.assertFalse(np.any(self.read(flag)), 'the pages are counted from there on')
                self.assertTrue(np.any(want[1]))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there are no cores in the memory')
    def test_brought_on_cards(self):
        """The same from the memory of cards, in a trace of three layers, each with a product from the ring before the router and one behind it."""
        cards, rng, tt = self.cards, self.rng, self.cards.tt
        s = replace(BIASED, hidden=3072, width=768, inner=1024*cards.n)
        w, bias = Random(rng), rng.standard_normal((1, s.experts)).astype('f')*.2
        for name, shape, format in (('mlp.router', (s.hidden, s.experts), 'bfp8'), ('mlp.into', (s.hidden, s.io), 'bfp8'), ('experts.up', (s.experts*s.io, s.inner), 'mxfp4'),
                                    ('experts.down', (s.experts*s.inner, s.io), 'mxfp4')):
            w.add(name, shape, format)
        w.have['mlp.bias'] = pack(bias, 'fp32')[None], 'fp32', bias.shape
        early, experts = Early(cards, w, 'mlp', Router(cards, w, 'mlp', s)), Experts(cards, w, 'experts', s)
        layers = [[Matrix(cards, Tiles({name: (96, 32, 'bfp8')}), Block(name, None), deep=True, cores=96) for name in ('mix', 'up')] for _ in range(3)]
        order = [m for layer in layers for m in layer]
        few = Ahead(cards, [(m, 100.) for m in order[:3]], room=140 << 10, experts=experts)
        self.assertFalse(few.mail, 'all of a step fits: nobody would read the last letters')
        few.close()
        del few                                         # it has the L1 of the senders
        ring = Ahead(cards, [(m, 100.) for m in order], room=140 << 10, experts=experts)
        self.assertTrue(ring.mail, 'the memory does not bring them')
        for most, live, others in (1, 1, 6), (8, 8, 48), (8, 3, 0), (32, 20, 0):
            with self.subTest(rows=most, live=live):
                rows, x = Rows(cards, most), self.put(np.zeros((32 if most > 8 else 8, s.hidden), 'f'))
                rows.send([Run(i % 8, 100*i, [1]) for i in range(live)])
                brought, read = [], []

                def step():
                    ring.begin()
                    for mix, up in layers:
                        brought.clear()                 # one after the other in the same place
                        experts.behind = up
                        mix.beside(x, lambda: early.expect(rows, others, mix))
                        self.assertIsNotNone(early.area)
                        chosen, z, _ = early.step(x, rows, experts)
                        up.step(x)
                        brought[:] = chosen, z, experts.step(z, chosen, rows)

                def plain():
                    mail, ring.mail = ring.mail, None
                    chosen, z, _ = early.step(x, rows, experts)
                    read[:] = chosen, z, experts.step(z, chosen, rows)
                    ring.mail = mail
                step(), plain()
                both = [Recording(cards, f) for f in (step, plain)]
                for _ in range(20):
                    tt.copy_host_to_device_tensor(on_host(cards, [bf16(rng.standard_normal((x.shape[-2], s.hidden), 'f'))]*cards.n), x)
                    for recording in both:
                        recording.run(blocking=True)
                    got, want = ([self.read(t) for t in some] for some in (brought, read))
                    for a, b in zip(got[0], want[0]):
                        end = 4+int(b[0, 0])*(4+most)
                        np.testing.assert_array_equal(a[:, :end], b[:, :end])
                    np.testing.assert_array_equal(got[1], want[1])
                    np.testing.assert_array_equal(got[2], want[2])
                    self.assertTrue(np.any(want[2][0]))
                for recording in both:
                    recording.close()
        ring.close()


if __name__ == '__main__':
    unittest.main()
