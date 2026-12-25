"""The sum of a line over the cards (nn/exchange.py) against NumPy: tools/sim 2 -m unittest tests.test_nn_sum"""
import os
import time
import unittest

import numpy as np

from tools import measure                       # before the cards: it notes which line sends which program
from rapidtt.nn.launch import Launch
from rapidtt.nn.rows import Rows, Run, line
from tests.on_cards import cards

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


def bf16(x):
    """The nearest value in BF16, of two the one further from 0: so do the cards."""
    return (np.ascontiguousarray(x, '<f4').view('<u4')+0x8000 & 0xffff0000).view('<f4')


class Sum(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        if self.cards.n == 1:
            self.skipTest('nothing to add up')
        self.rng = np.random.default_rng(self.cards.n)

    def parts(self, rows, width):
        """[cards, rows, width], of all sizes."""
        x = self.rng.standard_normal((self.cards.n, rows, width), 'f')
        return bf16(x*np.exp(2*self.rng.standard_normal((self.cards.n, rows, 1), 'f')))

    def host(self, a, format=None):
        tt, rows, width = self.cards.tt, *a.shape[1:]
        return tt.from_host_shards([tt.Tensor(p[None, None], format or tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
                                    for p in np.ascontiguousarray(a)], tt.MeshShape(*self.cards.shape))

    def put(self, a):
        return self.host(a).to(self.cards.mesh, line(self.cards, a.shape[2], a.shape[1]))

    def test_card_order(self):
        """Read our own part first, but add by card number: in FP32 the 1 is lost and the 2 is not."""
        if self.cards.n != 4:
            self.skipTest('at least three terms')
        rows = Rows(self.cards, 1)
        rows.send([Run(0, 0, [0])])
        parts = np.zeros((4, 8, 2048), 'f')
        parts[:, 0] = np.array([2**27, 1, -2**27, 2], 'f')[:, None]
        np.testing.assert_array_equal(self.get(self.cards.sum(self.put(parts), rows)), self.want(parts, 1))

    def test_letter(self):
        """The FP32 sum after the experts of Flash lends a mover to the next product. All cores still count it on each processor, also on replay."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from rapidtt.nn import push
        from rapidtt.nn.rows import everywhere
        cards, width = self.cards, 1536
        rows, parts = Rows(cards, 1), self.parts(8, width)
        rows.send([Run(0, 0, [0])])
        x = self.host(parts, cards.tt.float32).to(cards.mesh, line(cards, width, 8))
        # Stand in for the senders in the memory with the first sixteen cores.
        room, letter = everywhere(cards, 16), [3, 6, 123, 456]
        where = [cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % cards.grid.x, i//cards.grid.x)) for i in range(16)]
        mail = SimpleNamespace(address=room.buffer_address(), senders=[xy.x | xy.y << 16 for xy in where])

        def expect():
            with patch.object(cards, 'ahead', SimpleNamespace(mail=mail)):
                push.ask(cards, letter, room)

        def step():
            return cards.exchange.sum(x, rows, expect)

        np.testing.assert_array_equal(self.get(step()), self.get(cards.sum(x, rows)))
        cores = cards.grid.x*cards.grid.y
        before = [a.reshape(cores, -1)[:, 64:73:4].copy() for a in cards.read(cards.exchange.area)]
        replay = self.record(step)
        replay(), replay()
        for old, now, got in zip(before, cards.read(cards.exchange.area), cards.read(room)):
            np.testing.assert_array_equal(now.reshape(cores, -1)[:, 64:73:4]-old, 2)
            np.testing.assert_array_equal(got.reshape(cores, -1)[:16, :4], [letter]*16)

    def test_parts_in_fp32(self):
        """The sum is rounded once: it is the same however the cards have divided the numbers. They are multiples of 2**-18, as those of the experts."""
        for most, live in (1, 1), (8, 8), (8, 3), (32, 32), (32, 12):
            for width in 1536, 96:
                with self.subTest(rows=most, live=live, width=width):
                    rows, tile = Rows(self.cards, most), 8 if most <= 8 else 32
                    rows.send([Run(0, 0, range(live))])
                    whole = np.round(self.rng.standard_normal((tile, width))*np.exp(self.rng.uniform(-6, 2, (tile, width)))*2**18)
                    got = []
                    for _ in range(2):
                        parts = np.round(self.rng.uniform(-8, 8, (self.cards.n-1, tile, width))*2**18)
                        parts = np.concatenate([parts, (whole-parts.sum(0))[None]])*2**-18
                        x = self.host(parts.astype('f'), self.cards.tt.float32).to(self.cards.mesh, line(self.cards, width, tile))
                        got.append(self.get(self.cards.sum(x, rows)))
                    want = bf16((whole*2**-18).astype('f'))
                    want[live:] = 0
                    for y in got:
                        np.testing.assert_array_equal(y, np.broadcast_to(want, y.shape))

    def get(self, x):
        """[cards of this host, rows, width]"""
        tt, c = self.cards.tt, self.cards
        parts = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer()
        shards = [np.asarray(parts.get_shard(tt.MeshCoordinate(*divmod(i, c.shape[1]))).__array__())
                  for i in range(c.first, c.first+c.per_host)]
        return np.stack([(s.view('<u2').astype('<u4') << 16).view('<f4').reshape(x.shape[-2], x.shape[-1]) for s in shards])

    def want(self, a, n=None):
        x = a[0]
        for part in a[1:]:
            x = x+part
        x = bf16(x)
        x[n:] = 0 if n is not None else x[n:]
        return np.broadcast_to(x, (self.cards.per_host, *x.shape))

    def record(self, f):
        """A trace of f."""
        tt, mesh = self.cards.tt, self.cards.mesh
        tid = tt.begin_trace_capture(mesh, cq_id=0)
        f()
        tt.end_trace_capture(mesh, tid, cq_id=0)
        self.addCleanup(tt.release_trace, mesh, tid)
        return lambda: tt.execute_trace(mesh, tid, cq_id=0, blocking=True)

    def delay(self, late):
        """A program that takes 30 us on card `late`, and nothing on the others."""
        p, area = Launch(self.cards), self.cards.exchange.area
        p.move('../../tests/nn_delay', p.all, 0, common=[area.buffer_address()], late=late, clocks=40000)
        p.run(area, area)

    def test_all_rows(self):
        for rows in 8, 32:
            for width in 2048, 6656, 96:                    # a tile on a core, two, and only a few cores
                with self.subTest(rows=rows, width=width):
                    a = self.parts(rows, width)
                    x = self.put(a)
                    y = self.cards.sum(x)
                    self.assertEqual(y.buffer_address(), x.buffer_address())
                    np.testing.assert_array_equal(self.get(y), self.want(a))

    def test_one_after_the_other(self):
        """In a trace, every time with other numbers, while the cards wait for each other."""
        many = 6 if SIMULATED else 50
        for rows, width in (8, 2048), (32, 2048), (8, 96):
            with self.subTest(rows=rows, width=width):
                lines = [self.put(self.parts(rows, width)) for _ in range(many)]

                def step():
                    for i, x in enumerate(lines):
                        self.cards.sum(x)
                        if i % 3 != 2:                      # two sums follow each other, the third one behind a card that is late
                            continue
                        self.delay(i//3 % self.cards.n)
                step()
                replay = self.record(step)
                for _ in range(2):
                    a = [self.parts(rows, width) for _ in lines]
                    for x, part in zip(lines, a):
                        self.cards.tt.copy_host_to_device_tensor(self.host(part), x)
                    replay()
                    for x, part in zip(lines, a):
                        np.testing.assert_array_equal(self.get(x), self.want(part))

    def test_only_the_rows_that_are_there(self):
        """The number of rows is in the table, and another one in every step. What was recorded reads it again."""
        width = 2048
        for most, counts in (1, (1, 1)), (8, (1, 8, 3, 6, 2, 5, 7, 4)), (32, (9, 32, 16, 17)):
            with self.subTest(most=most):
                rows, tile = Rows(self.cards, most), 8 if most <= 8 else 32
                lines = [self.put(self.parts(tile, width)) for _ in range(2)]

                def step():
                    for x in lines:
                        self.cards.sum(x, rows)
                rows.send([Run(0, 0, range(counts[0]))])
                step()
                replay = self.record(step)
                for n in counts:
                    a = [self.parts(tile, width) for _ in lines]
                    for x, part in zip(lines, a):
                        self.cards.tt.copy_host_to_device_tensor(self.host(part), x)
                    rows.send([Run(0, 0, range(n))])
                    replay()
                    for x, part in zip(lines, a):
                        np.testing.assert_array_equal(self.get(x), self.want(part, n), f'{n} rows')

    def test_time(self):
        """Of a sum in a trace with many, the border between two programs included. In the simulator it means nothing."""
        many, again = (2, 1) if SIMULATED else (50, 20)
        tables = {}
        for width, most, n in ((2048, 1, 1), (2048, 8, 1), (2048, 8, 8), (3072, 8, 8), (6656, 8, 1), (6656, 8, 8), (2048, 32, 32),
                               (6656, 32, 32)):
            tile = 8 if most <= 8 else 32
            if most not in tables:
                tables[most] = Rows(self.cards, most)
            rows, x = tables[most], self.put(np.zeros((self.cards.n, tile, width), 'f'))
            rows.send([Run(0, 0, range(n))])
            self.cards.sum(x, rows)
            replay = self.record(lambda: [self.cards.sum(x, rows) for _ in range(many)])
            replay()
            start = time.monotonic()
            for _ in range(again):
                replay()
            print(f'{self.cards.n} cards, {n} rows of {width} ({most} at most): {1e6*(time.monotonic()-start)/many/again:.2f} us')

    def test_chunk(self):
        """The rows of a chunk, tiles in GDDR."""
        rows, width = (256, 512) if SIMULATED else (2048, 2048)
        a = self.parts(rows, width)
        got, want = self.get(self.cards.sum(self.of_chunk(a))), a.astype('f8').sum(0)
        off = np.sqrt(np.square(got-want).mean((1, 2))/np.square(want).mean())
        print(f'{self.cards.n} cards, a chunk of {rows} x {width}: off by', *(f'{e:.1e}' for e in off), flush=True)
        self.assertLess(off.max(), 5e-3)

    def of_chunk(self, a):
        """[cards, rows, width], a part on each card."""
        tt = self.cards.tt
        return tt.from_host_shards([tt.Tensor(p[None, None], tt.bfloat16, layout=tt.TILE_LAYOUT) for p in np.ascontiguousarray(a)],
                                   tt.MeshShape(*self.cards.shape)).to(self.cards.mesh, tt.DRAM_MEMORY_CONFIG)

    def test_time_of_chunk(self):
        """What a card has to send to a neighbour at least: two get the part of each other. Four get two halves of the parts of three others."""
        for rows in 2048, 512:
            for width in 2048, 6656:
                x, size = self.of_chunk(np.zeros((self.cards.n, rows, width), 'f')), rows*width*2
                measure.program(self.cards, f'{self.cards.n} cards, the sum of a chunk of {rows} x {width}', lambda: self.cards.sum(x), times=24, warm=4,
                                reads=2*size, writes=size, links=size if self.cards.n == 2 else size*3/4)


if __name__ == '__main__':
    unittest.main()
