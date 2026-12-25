"""Programs of Mistral 5 by themselves, with random weights: how long they take, and when their kernels get where.

    bin/rapidtt python -m tests.on_cards tests.test_mistral5_parts"""
from types import SimpleNamespace

import numpy as np

from rapidtt.nn.early import Early
from rapidtt.nn.launch import Marks
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.moe import Experts, Router, Shape
from rapidtt.nn.rows import Rows
from rapidtt.nn.streams import Read, Streams
from rapidtt.nn.weights import Part, pack
from tests import test_nn_moe as moe

ROUTES = {(0, 1): 'x asked for', (0, 2): 'x there', (1, 2): 'bias there', (0, 3): 'matrix there, NoC 0', (1, 3): 'matrix there, NoC 1',
          (0, 4): 'scores there', (0, 5): 'best 10 found, NoC 0', (1, 5): 'best 10 found, NoC 1', (0, 6): 'offers sent',
          (0, 8): 'root: places there', (0, 9): 'root: choice there', (0, 10): 'root: entries', (0, 11): 'root: shares there',
          (0, 12): 'root: table', (0, 13): 'root: table sent'}

EXPERTS = {(0, 8): 'z sent', (0, 1): 'units known, NoC 0', (0, 2): 'z there', (0, 3): 'first weights, NoC 0', (1, 3): 'first weights, NoC 1',
           (4, 1): 'h of the first unit', (0, 4): 'all weights, NoC 0', (1, 4): 'all weights, NoC 1', (4, 2): 'the first unit', (4, 4): 'h of the last unit',
           (4, 5): 'the last unit', (0, 5): 'sums there', (0, 6): 'sums sent, NoC 0', (1, 6): 'sums sent, NoC 1', (1, 7): 'sums of all there',
           (2, 3): 'unpacker ready for them', (4, 3): 'line'}

STREAMS = {(4, 1): 'streams written', (0, 1): 'squares there', (0, 2): 'squares sent', (0, 8): 'root: squares of all', (4, 3): 'root: 1/rms',
           (0, 9): 'root: 1/rms ready', (0, 3): '1/rms there', (4, 2): 'line'}


class Parts(moe.Speed):
    def test_router(self):
        nano = Shape(hidden=3072, experts=512, chosen=10, inner=64, width=768, gated=False, activation='relu2', score='sigmoid', bias='score',
                     scale=3.16)
        for name, s in ('Nano', nano), ('Qwen4', Shape(hidden=2048, experts=256, chosen=8, inner=64, shared=True)):
            weights, have = self.weights(s)
            router = Router(self.cards, weights, 'layers.0.moe', s)
            places = self.rng.integers(0, 1 << 32, (s.experts+s.shared, 2), dtype='<u4')
            tt = self.cards.tt
            experts = SimpleNamespace(places=self.cards.put(places.reshape(1, -1), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
            for most in 1, 8, 32:
                rows, a = Rows(self.cards, most), moe.bf16(self.rng.standard_normal((32 if most > 8 else 8, s.hidden), 'f'))
                x = self.put(a)
                rows.send(self.runs(most))
                us, chosen = self.timed(lambda: router.step(x, rows, experts))
                self.right_table(s, a, have, rows, self.read(chosen), places)
                print(f'router of {name}, {most} rows: {us:.1f} us')
                with Marks(self.cards) as marks:
                    router.step(x, rows, experts)
                    tt.synchronize_device(self.cards.mesh)
                    print(marks.table(ROUTES), flush=True)

    def test_early(self):
        """The router and the input of the experts: one after the other, and in one program."""
        nano = Shape(hidden=3072, experts=512, chosen=10, inner=64, width=768, gated=False, activation='relu2', score='sigmoid', bias='score',
                     scale=3.16)
        w, bias, tt = moe.Random(self.rng), self.rng.standard_normal((1, 512)).astype('f')*.2, self.cards.tt
        w.add('mlp.router', (3072, 512), 'bf16')
        w.add('mlp.into', (3072, 768), 'bfp8')
        w.have['mlp.bias'] = pack(bias, 'fp32')[None], 'fp32', bias.shape
        w.part = lambda name, split, i, n: Part(w.shape(name), w.tiles(name))
        early, matrix = Early(self.cards, w, 'mlp', Router(self.cards, w, 'mlp', nano)), Matrix(self.cards, w, Block('mlp.into', None))
        experts = SimpleNamespace(places=self.cards.put(np.zeros((1, 1024), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
        for most in 1, 8, 32:
            rows = Rows(self.cards, most)
            x = self.put(moe.bf16(self.rng.standard_normal((32 if most > 8 else 8, 3072), 'f')))
            rows.send(self.runs(most))
            for name, run in (('router', lambda: early.router.step(x, rows, experts)), ('input, nn/dense.py', lambda: matrix.step(x)),
                              ('input, nn/early.py', lambda: early.into.step(x, early.cores(rows))), ('both', lambda: early.step(x, rows, experts)[1])):
                print(f'{most} rows, {name}: {self.timed(run)[0]:.1f} us', flush=True)

    def test_look(self):
        """Real widths and a real post for Flash. Small experts: the post, not bringing them, is part of this program."""
        from hashlib import sha256
        from rapidtt.nets.mistral5 import Chosen
        from rapidtt.nn.rows import Run
        from rapidtt.nn.tiers import Homes
        cards, tt = self.cards, self.cards.tt
        if cards.n != 1:
            self.skipTest('one card with a place for every expert')
        for name, hidden, width, sizes in ('Flash', 5632, 1536, (8, 16, 32)), ('Nano', 3072, 768, (1, 16)):
            s = Shape(hidden, 512, 10, 64, width, False, 'relu2', 'sigmoid', 'logit' if name == 'Flash' else 'score', 3.16)
            w = moe.Random(self.rng)
            w.add('mlp.router', (s.hidden, s.experts), 'bfp8')
            w.add('mlp.into', (s.hidden, s.io), 'bfp8')
            w.add('mlp.bias', (1, 512), 'fp32')
            w.part = lambda name, split, i, n: Part(w.shape(name), w.tiles(name))
            router = Router(cards, w, 'mlp', s)
            if name == 'Flash':
                homes = Homes(cards, [list(range(192))], 640, 320)
                self.addCleanup(homes.close)
                w.add('mlp.up', (512*width, 64), 'mxfp4')
                w.add('mlp.down', (512*64, width), 'mxfp4')
                experts = Experts(cards, w, 'mlp', s, homes=homes)
                homes.ready()
            else:
                experts = SimpleNamespace(places=cards.put(np.zeros((1, 1024), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
            early, into = Early(cards, w, 'mlp', router), Matrix(cards, w, Block('mlp.into', None), loose=True)
            layer = SimpleNamespace(early=early, into=into, router=router, experts=experts)
            for most in sizes:
                rows = Rows(cards, most)
                rows.send([Run(i, 0, [1]*max(1, most//8)) for i in range(min(most, 8))])
                x = self.put(moe.bf16(self.rng.standard_normal((rows.tile, hidden), 'f')))

                def run():
                    return Chosen.look(layer, x, rows)

                us, (table, z) = self.timed(run, times=32, again=1)
                t = self.read(table)[0]
                used = t[:, 4:4+int(t[0, 0])*(4+most)]
                self.assertTrue((used == used[0]).all())
                values = used[0].reshape(-1, 4+most)[:, 1:]        # all but the addresses: compare across builds
                given = self.read(z)[0]
                print(f'{name} {most}: {us:.2f} us, experts {len(values)}, table {sha256(values.tobytes()).hexdigest()}, z {sha256(given.tobytes()).hexdigest()}')
                if most > 8:
                    np.testing.assert_array_equal(given, self.read(into.step(x))[0])
                with Marks(cards) as marks:
                    run()
                clocks = cards.read(marks.words)[0].reshape(-1, 5, 16).astype(np.int64)
                columns = clocks[:, 0, 6] > 0
                for what, selected in [('router', columns), ('root', clocks[:, 0, 13] > 0), ('cast', slice(-1, None)),
                                       ('into', (clocks[:, 0, 4] > 0) & ~columns)]:
                    some = clocks[selected]
                    start = np.where(some[:, :2, 0], some[:, :2, 0], 1 << 32).min(1)
                    times = (some-start[:, None, None])/1350
                    print(what, len(some), ' '.join(f'{p}.{i}={times[:, p, i].max():.2f}' for p in (0, 1) for i in range(1, 16)
                                                    if some[:, p, i].any()), flush=True)
            if name == 'Flash':
                homes.close()

    def test_stages(self):
        """Where the time of the experts goes, for what a card of four and of two has of Mistral 5 Nano."""
        for inner in 1024, 2048:
            s = Shape(hidden=768, experts=320, chosen=10, inner=inner, gated=False, activation='relu2')
            w = moe.Random(self.rng)
            w.add('experts.up', (s.experts*s.io, inner), 'mxfp4')
            w.add('experts.down', (s.experts*inner, s.io), 'mxfp4')
            experts = Experts(self.cards, w, 'experts', s)
            for most in 1, 8:
                rows, z = Rows(self.cards, most), self.put(moe.bf16(self.rng.standard_normal((8, s.io), 'f')))
                ids = self.rng.permutation(s.experts)[:10*most].reshape(-1, 10)
                table = self.table(s, experts, most, ids, self.rng.random((most, 10), 'f')+.1, None)
                print(f'experts, inner {inner}, {most} rows: {self.timed(lambda: experts.step(z, table, rows))[0]:.1f} us')
                with Marks(self.cards) as marks:
                    for _ in range(2):                          # the first one finds its kernels in no cache
                        experts.step(z, table, rows)
                        self.cards.tt.synchronize_device(self.cards.mesh)
                    print(marks.table(EXPERTS), flush=True)

    def test_streams(self):
        """Where the time of the residual streams goes, those of Nano and of Flash."""
        for width in 3072, 5632:
            net = Streams(self.cards, width)
            scale = net.scale(np.ones(width, 'f'))
            for rows in 8, 32:
                y = self.put(moe.bf16(self.rng.standard_normal((rows, width), 'f')))
                reads = [Read((.2, .3, .5), scale)]*2
                s, _ = net.begin(y, reads[:1])
                for n in 1, 2:
                    def run():
                        return net.pass_on(s, y, (.5, .5, .5), (.5, .5, .5), reads[:n])
                    print(f'streams, {width} columns, {rows} rows, {n} read: {self.timed(run)[0]:.2f} us')
                    with Marks(self.cards) as marks:
                        for _ in range(2):
                            run()
                            self.cards.tt.synchronize_device(self.cards.mesh)
                        print(marks.table(STREAMS), flush=True)

    test_experts = test_nano = None
