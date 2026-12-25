"""The gated residual streams of a step (nn/gated.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_gated"""
from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tests import qwen4_reference as reference
from tests.noc_tree import COLUMNS, HEIGHT, TOP, WIDTH
from tests.on_cards import cards, soil
from tools import measure


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def matrices(rng, hidden, rank, inject=True):
    """Random ones that leave the gates between 0 and 1."""
    n = 4*hidden
    w = dict(norm=1+.2*rng.standard_normal((1, n), 'f'), down=rng.standard_normal((n, rank), 'f')/np.sqrt(n),
             up=2*rng.standard_normal((rank, n), 'f')/np.sqrt(rank))
    if inject:
        w['inject'] = rng.standard_normal((n, 4), 'f')/np.sqrt(n)
    return w


def off(got, want):
    """The error, as a part of the size of what is wanted."""
    return np.sqrt(np.square(got-want).mean()/np.square(want).mean())


def resident(cards, read):
    """One read fills the ring exactly. Each replay sees the very same weights, already there. Count the answers on eight cores instead of at the banks."""
    from tests.nn_ring import Filled, SENT, XY
    ring = Filled(cards, [read], 8*8704)
    turn = ring.turn(read)
    ring.words[:, SENT//4] = 1 << 31
    for bank in range(8):
        there = cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(bank, 0))
        ring.words[bank::8, XY//4:XY//4+2] = there.x, there.y
    cards.fill(ring.l1, ring.image.view('<u4'))
    ring.turn = lambda _: turn


class Step(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=16 << 20, ring=64 << 10)
        self.addCleanup(self.cards.close)
        soil(self.cards)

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

    def check(self, hidden, rank, heights, reads=3):
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.weights import Weights, Writer
        rng, form = np.random.default_rng(0), dict(norm='fp32', down='bfp8', up='bfp8', inject='bf16')
        made = [matrices(rng, hidden, rank, i < reads-1) for i in range(reads)]
        with tempfile.TemporaryDirectory() as folder:
            out = Writer(Path(folder)/'set', {})
            for i, w in enumerate(made):
                for name, a in w.items():
                    out.add(f'{i}.{name}', a, form[name])
            out.close()
            weights, net = Weights(Path(folder)/'set'), GatedStreams(self.cards, hidden, rank)
            on_card = [net.read(weights, str(i)) for i in range(reads)]
            made = [{name: weights.values(f'{i}.{name}') for name in w} for i, w in enumerate(made)]        # as the formats have them
        for rows in heights:
            sizes = np.exp(rng.standard_normal((reads, rows, 1), 'f'))
            first, *updates = bf16(rng.standard_normal((reads, rows, hidden), 'f')*sizes)
            h, take = np.stack([first]*4, 1).astype('d'), None
            for i, w in enumerate(made):
                if i == 1:
                    h, x = reference.write(h, updates[i-1], take), net.pass_on(s, self.put(updates[i-1]), on_card[i])
                elif i:                                     # in two programs
                    h, x = reference.write(h, updates[i-1], take), net.pass_on(s, self.put(updates[i-1]), None)
                    x = net.pass_on(s, None, on_card[i])
                else:
                    s, x = net.begin(self.put(first), on_card[0])
                want, take = reference.read(h, w) if 'inject' in w else (reference.read(h, w), None)
                streams = self.get(s).reshape(5, rows, hidden)[:4].swapaxes(0, 1)
                error = off(streams, h), off(self.get(x), want)
                if take is None:                            # 1/rms of the streams is behind them
                    behind = self.get(s).reshape(5, rows, hidden)[4].reshape(rows, hidden//32, 2, 8, 2).transpose(2, 4, 0, 1, 3)
                    inverse = 1/np.sqrt(np.square(h).mean(-1)+1e-6)
                    self.assertLess(off(behind, inverse.T.reshape(2, 2, rows, 1, 1)), 1e-3)
                print(f'hidden {hidden} rank {rank} rows {rows} read {i}: streams {error[0]:.2e}, x {error[1]:.2e}', flush=True)
                self.assertLess(max(error), 3e-3)

    def test_small(self):
        self.check(512, 64, (8, 32))

    def test_qwen4(self):
        self.check(2048, 256, (8,), 2)

    def test_ring(self):
        """The same bits with weights from the ring that the memory fills (nn/ahead.py), between those of another product. The host fills it here."""
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.matrix import Block, Matrix
        from rapidtt.nn.weights import Weights, Writer
        from tests.nn_ring import Filled, remember
        remember(self.cards)
        for hidden, rank, blocks in (512, 64, 3), (2048, 256, 11):
            rng, folder = np.random.default_rng(1), Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
            out = Writer(folder, {})
            for i in range(3):
                for name, a in matrices(rng, hidden, rank, i < 2).items():
                    out.add(f'{i}.{name}', a, dict(norm='fp32', inject='bf16').get(name, 'bfp8'))
            out.add('other', rng.standard_normal((hidden, hidden), 'f')/hidden**.5, 'bfp8')
            out.close()
            weights, net = Weights(folder), GatedStreams(self.cards, hidden, rank)
            reads, other = [net.read(weights, str(i)) for i in range(3)], Matrix(self.cards, weights, Block('other', None), deep=True)

            order = [reads[0], other, reads[1], reads[2]]

            def step(ys, batch=None):
                got, (s, x) = [], net.begin(self.put(ys[0]), reads[0], rows=batch)
                ways = (lambda: x, lambda: other.step(x), lambda: net.pass_on(s, self.put(ys[1]), reads[1], rows=batch),
                        lambda: net.pass_on(s, self.put(ys[2]), reads[2], rows=batch))
                for m, made in zip(order, ways):
                    got.append(self.get(made()))
                    if m.ring:
                        m.ring.check(self)
                return [*got, self.get(s)]
            for rows in 8, 32:
                ys = bf16(rng.standard_normal((3, rows, hidden), 'f'))
                want = step(ys)

                def shorter():
                    used = 1 if rows == 8 else 16
                    got = step(ys, SimpleNamespace(most=used))
                    for a, b in zip(want, got):
                        np.testing.assert_array_equal(a.reshape(-1, rows, hidden)[:, :used], b.reshape(-1, rows, hidden)[:, :used])
                        if used == 1:
                            np.testing.assert_array_equal(b.reshape(-1, rows, hidden)[:, 4:], 0)
                if self.cards.n == 1:
                    shorter()
                # All reads from the ring, or only the one between two that read directly. The host fills a whole matrix at a time, zeros too.
                for pushed, room in (order, blocks*8704), (order[1:3], 8*8704):
                    ring = Filled(self.cards, pushed, room, rng.integers(0, room//16, len(pushed)).tolist())
                    if self.cards.n == 1 and rows == 8:
                        shorter()
                    for _ in range(2):
                        for name, a, b in zip(('x', 'the product', 'x', 'x', 'the streams'), want, step(ys)):
                            np.testing.assert_array_equal(a, b, f'{hidden}, {rows} rows: {name}')
                    print(f'hidden {hidden}, {rows} rows: {len(pushed)} matrices from {ring.ring.size} bytes, {ring.ring.more} blocks of zeros', flush=True)
                    for m in pushed:
                        m.ring = None

    def test_sum(self):
        """Adding y in the same program gives the very same bits. Other sums, some wider than the line, see the right number too."""
        if self.cards.n == 1:
            self.skipTest('nothing to add')
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.rows import Rows, Run
        from rapidtt.nn.weights import Weights, Writer
        from tests.nn_ring import remember
        from tests.test_nn_sum import Sum
        c = self.cards
        remember(c)
        sums = Sum()
        sums.cards, sums.rng = c, np.random.default_rng(0)
        net = GatedStreams(c, 2048, 256)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        out = Writer(folder, {})
        for name, a in matrices(sums.rng, 2048, 256).items():
            out.add('0.'+name, a, dict(norm='fp32', inject='bf16').get(name, 'bfp8'))
        out.close()
        read = net.read(Weights(folder), '0')
        for ring in False, True:
            if ring:
                resident(c, read)
            for most, sizes in (1, (1,)), (8, (1, 8, 3)), (16, (16,)), (32, (32,)):
                rows = Rows(c, most)
                y = self.put(bf16(sums.rng.standard_normal((rows.tile, 2048), 'f')))
                left, _ = net.begin(y, read)
                right, _ = net.begin(y, read)
                for live in sizes:
                    rows.send([Run(0, 0, list(range(live)))])
                    a = sums.parts(rows.tile, 2048)
                    orig, total = sums.put(a), c.sum(sums.put(a), rows)
                    one = net.pass_on(left, total, read, rows=rows)
                    two = net.pass_on(right, orig, read, rows=rows, reduce=True)
                    print(f'{live} rows, ring {ring}: sum, streams, line', flush=True)
                    np.testing.assert_array_equal(self.get(total), self.get(orig))
                    np.testing.assert_array_equal(self.get(left), self.get(right))
                    np.testing.assert_array_equal(self.get(one)[:most], self.get(two)[:most])
                    self.assertTrue(np.isfinite(self.get(c.sum(sums.put(sums.parts(8, 3456))))).all())

    def test_sum_times(self):
        """One program or two: the sum of the cards and a read from a full ring."""
        if self.cards.n == 1:
            self.skipTest('nothing to add')
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.launch import Marks
        from rapidtt.nn.rows import Rows, Run
        from rapidtt.nn.weights import Weights, Writer
        from tests.nn_ring import remember
        c, rng = self.cards, np.random.default_rng(0)
        remember(c)
        tt, mesh, net = c.tt, c.mesh, GatedStreams(c, 2048, 256)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        out = Writer(folder, {})
        for name, a in matrices(rng, 2048, 256).items():
            out.add('0.'+name, a, dict(norm='fp32', inject='bf16').get(name, 'bfp8'))
        out.close()
        read = net.read(Weights(folder), '0')
        resident(c, read)
        y = self.put(np.zeros((8, 2048), 'f'))            # the sum must stay finite over all replays
        rows = Rows(c, 8)
        s, _ = net.begin(self.put(bf16(rng.standard_normal((8, 2048), 'f'))), read)
        for live in 1, 8:
            rows.send([Run(0, 0, list(range(live)))])
            for fused in False, True:
                def step():
                    for _ in range(12):
                        if not fused:
                            c.sum(y, rows)
                        net.pass_on(s, y, read, rows=rows, reduce=fused)
                step()
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                step()
                tt.end_trace_capture(mesh, trace, cq_id=0)
                measure.step(c, f'sum and read, {live} rows, ring, fused={fused}', lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False))
                tt.release_trace(mesh, trace)
            with Marks(c) as marks:
                step()
                print(f'{live} rows, ring, with sum here: first core, middle, last one\n{marks.table(MARKS)}', flush=True)

    def test_times(self):
        """A write and a read of the size of Qwen4, many times in a trace, with weights in 8 and in 4 bits."""
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.weights import Weights, Writer
        from tests.nn_ring import remember
        remember(self.cards)
        tt, mesh, rng, net = self.cards.tt, self.cards.mesh, np.random.default_rng(0), GatedStreams(self.cards, 2048, 256)
        w = matrices(rng, 2048, 256)
        for format, l1 in (('bfp8', False), ('bfp8', True), ('bfp4', False)):
            folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
            out = Writer(folder, {})
            for name, a in w.items():
                out.add('0.'+name, a, dict(norm='fp32', inject='bf16').get(name, format))
            out.close()
            read = net.read(Weights(folder), '0')
            if l1:
                resident(self.cards, read)
            for rows in ((1, 8, 16, 32) if format == 'bfp8' else (8, 32)):
                y = self.put(bf16(rng.standard_normal((8 if rows <= 8 else 32, 2048), 'f')))
                batch = SimpleNamespace(most=rows) if rows in (1, 16) else None

                def step():
                    s, _ = net.begin(y, read, rows=batch)
                    for _ in range(20):
                        net.pass_on(s, y, read, rows=batch)
                step()
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                step()
                tt.end_trace_capture(mesh, trace, cq_id=0)
                measure.step(self.cards, f'read and write, {rows} rows, {format}, {"ring" if l1 else "direct"}',
                             lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False))
                tt.release_trace(mesh, trace)

    def test_marks(self):
        """When the cores get where, with the size of Qwen4."""
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.launch import Marks
        from rapidtt.nn.weights import Weights, Writer
        from tests.nn_ring import remember
        remember(self.cards)
        rng, net = np.random.default_rng(0), GatedStreams(self.cards, 2048, 256)
        w = matrices(rng, 2048, 256)
        format = 'bfp8'
        for rows, l1 in (1, True), (8, True), (16, True), (32, True), (1, False), (8, False), (32, False):
            batch = SimpleNamespace(most=rows) if rows in (1, 16) else None
            y = self.put(bf16(rng.standard_normal((8 if rows <= 8 else 32, 2048), 'f')))
            folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
            out = Writer(folder, {})
            for name, a in w.items():
                out.add('0.'+name, a, dict(norm='fp32', inject='bf16').get(name, format))
            out.close()
            read = net.read(Weights(folder), '0')
            if l1:
                resident(self.cards, read)
            with Marks(self.cards) as marks:
                s, _ = net.begin(y, read, rows=batch)
                for _ in range(8):
                    net.pass_on(s, y, read, rows=batch)
                print(f'{rows} rows, {format}, {"ring" if l1 else "direct"}: the first core, the middle, the last one\n{marks.table(MARKS)}', flush=True)


# The doors of the eight banks for NoC 0 and for NoC 1. Which of the two ways a card has them depends on its firmware (TT-Metal,
# soc_descriptors/blackhole_140_arch.yaml: worker_endpoint, relocated_worker_endpoint).
DOORS = ((((0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6)),
          ((0, 1), (0, 10), (0, 4), (0, 7), (9, 1), (9, 10), (9, 4), (9, 7))),
         (((0, 0), (0, 10), (0, 4), (0, 7), (9, 11), (9, 3), (9, 8), (9, 6)),
          ((0, 11), (0, 3), (0, 8), (0, 6), (9, 0), (9, 2), (9, 9), (9, 5))))


def links(noc, door, core):
    """What an answer passes on its way: on NoC 0 to the right and then down, on NoC 1 up and then to the left."""
    (x, y), step, out = door, -1 if noc else 1, []
    for axis in ('yx' if noc else 'xy'):
        while (x if axis == 'x' else y) != core[axis == 'y']:
            out.append((noc, axis, x, y))
            x, y = ((x+step) % WIDTH, y) if axis == 'x' else (x, (y+step) % HEIGHT)
    return out


class Plan(unittest.TestCase):
    """Without cards: the way of the weights of Qwen4 to the line cores."""
    def setUp(self):
        from rapidtt.nn.gated import GatedStreams
        self.place, ways = GatedStreams.plan(SimpleNamespace(parts=64, pages=4, cards=SimpleNamespace(grid=SimpleNamespace(x=11))))
        self.nocs = ways >> 3

    def test_places(self):
        self.assertEqual(sorted(self.place.reshape(-1)), list(range(512)))
        for p in range(8):                                  # what the cores ask for together
            self.assertEqual(np.bincount(self.place[:, p] % 8).tolist(), [8]*8)

    def test_links(self):
        """No link has to carry so much that the memory waits, whichever columns of cores a card lacks. A link that is shared does four
        fifths of 86.4 GB/s (measured)."""
        page, most = 8*1088, []
        for doors in DOORS:
            for columns in COLUMNS[:11], COLUMNS[3:], tuple(c for c in COLUMNS if c not in (2, 7, 12)):
                load = Counter()
                for (c, p), place in np.ndenumerate(self.place):
                    noc = self.nocs[c, p]
                    load.update(links(noc, doors[noc][place % 8], (columns[c % 11], TOP+c//11)))
                most.append(max(load.values())*page/86.4e3)
        self.assertLess(max(most)/.8, 512*page/487e3)


# (processor, number of the mark) in kernels/nn_gated*: what has happened. The processors: NoC 0, NoC 1, unpacker, math, packer
MARKS = {
    (0, 2): 'line: sum sent', (1, 3): 'line: sum handed to the router', (4, 13): 'line: pack of sum issued',
    (0, 1): 'line: squares packed', (2, 11): 'line: first neighbour here', (0, 11): 'root: all squares here', (0, 12): 'root: 1/rms sent',
    (0, 3): 'line: 1/rms here', (4, 2): 'line: normed', (3, 6): 'line: scales issued', (0, 9): 'line: down here, NoC 0', (1, 9): 'line: down here, NoC 1',
    (0, 4): 'line: products packed', (2, 12): 'collector: sums issued', (1, 2): 'collector: sums packed', (2, 10): 'column: sums issued', (1, 15): 'column: given',
    (0, 13): 'root: all columns sent', (0, 7): 'line: columns here', (0, 6): 'line: takes given', (0, 14): 'root: take sent',
    (1, 1): 'line: scales, inject here', (0, 10): 'line: up here, NoC 0', (1, 10): 'line: up here, NoC 1',
    (2, 8): 'line: products with up issued', (2, 7): 'line: up inputs ready', (0, 8): 'line: end'}


if __name__ == '__main__':
    unittest.main()
