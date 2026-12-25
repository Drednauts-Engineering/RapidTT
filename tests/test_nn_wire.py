"""Chunks between the cards (nn/wire.py): every tile comes to its place, on every card, and how long that takes.

    tools/sim 4 -m unittest tests.test_nn_wire          and 2, 0x2, 0x4
    and on the four cards of two hosts: tests.test_nn_wire"""
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from tools import measure                       # before the cards: it notes which line sends which program
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.wire import Wire
from tests.on_cards import cards, soil
from tests.test_nn_speed import Random

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


class Chunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = cards(trace_bytes=64 << 20)             # to open them takes longer than most tests
        cls.addClassCleanup(cls.cards.close)
        cls.cards.wired = True
        if cls.cards.n == 1:
            raise unittest.SkipTest('one card')

    def put(self, a, format):
        """[cards, rows, columns], another array on each card."""
        c, tt = self.cards, self.cards.tt
        x = c.put(np.asarray(a, 'f')[:, None], format, split=0)
        return tt.reshape(x, (1, 1, *a.shape[1:]))

    def get(self, x):
        """The same of the cards of this host."""
        return np.stack([a.reshape(tuple(x.shape)[-2:]) for a in self.cards.read(x)])

    def mine(self, a):
        return a[self.cards.first:self.cards.first+self.cards.per_host]

    def test_every_tile(self):
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(3)
        soil(c)
        narrow = Wire(c, 3), Wire(c, 8)                                     # that leave some rows of cores to others
        for tall, wide, format in (1, 3, tt.bfloat16), (5, 26, tt.bfloat16), (3, 13, tt.bfloat8_b), (2, 5, tt.float32):
            with self.subTest(rows=tall, columns=wide, format=format.name):
                # Whole numbers up to 63, and one of them in every group: BFP8 has them as they are
                whole = rng.integers(-63, 64, (32*n*tall, 32*n*wide)).astype('f')
                whole[..., ::16] = 63
                rows = whole.reshape(n, 32*tall, -1)                        # of each card
                columns = np.moveaxis(whole.reshape(len(whole), n, -1), 1, 0)
                x = self.put(rows, format)
                for wire in c.wire, *narrow:
                    np.testing.assert_array_equal(self.get(wire.gather(x)), self.mine(np.stack([whole]*n)))
                y = c.columns(x, [(0, wide, n, 0)], wide)
                np.testing.assert_array_equal(self.get(y), self.mine(columns))
                np.testing.assert_array_equal(self.get(c.rows(y)), self.mine(rows))
                parts = rng.integers(-15, 16, (n, *whole.shape)).astype('f')
                parts[..., ::16] = 15
                total = parts.sum(0).reshape(rows.shape)
                np.testing.assert_allclose(self.get(c.share(self.put(parts, format))), self.mine(total), atol=.51 if format == tt.bfloat8_b else 0)

    @unittest.skipIf(SIMULATED, 'too much for a simulator')
    def test_models(self):
        """The same for chunks as large as those of the models: Qwen4, Nano, Flash and Glimmer."""
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(9)
        narrow = Wire(c, 3), Wire(c, 8)
        for tall, wide, format in ((2048, 64, tt.bfloat8_b), (2048, 64, tt.bfloat16), (512, 64, tt.bfloat8_b), (2048, 96, tt.bfloat8_b),
                                   (2048, 176, tt.bfloat8_b), (1920, 208, tt.bfloat8_b)):
            with self.subTest(rows=tall, columns=wide, format=format.name):
                whole = rng.integers(-15, 16, (tall, 32*wide)).astype('f')
                whole[..., ::16] = 15
                rows, columns = whole.reshape(n, tall//n, -1), np.moveaxis(whole.reshape(tall, n, -1), 1, 0)
                x = self.put(rows, format)
                for wire in c.wire, *narrow:
                    np.testing.assert_array_equal(self.get(wire.gather(x)), self.mine(np.stack([whole]*n)))
                y = c.columns(x, [(0, wide//n, n, 0)], wide//n)
                np.testing.assert_array_equal(self.get(y), self.mine(columns))
                np.testing.assert_array_equal(self.get(c.rows(y)), self.mine(rows))
                np.testing.assert_array_equal(self.get(c.share(self.put(np.stack([whole]*n), format))), self.mine(n*rows))

    def test_few(self):
        """So few packets that some lanes have none, or none to pass on, and the last one is not full."""
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(8)
        for wide in 1, 2, 3, 5, 7:
            with self.subTest(columns=wide):
                rows = rng.integers(-99, 100, (n, 32, 32*wide)).astype('f')
                np.testing.assert_array_equal(self.get(c.gather(self.put(rows, tt.bfloat16), 2)), self.mine(np.stack([np.concatenate(rows)]*n)))

    def test_ranges(self):
        """As for an attention: queries for all heads, and fewer keys and values, which several cards share. Behind them zeros or what was there."""
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(4)
        tall, q, kv, two = 2, 4, 3, 2                                       # tiles
        a = rng.integers(-99, 100, (n, 32*tall, 32*(n*q+2*two*kv+1))).astype('f')
        x = c.columns(self.put(a, tt.bfloat16), [(0, q, n, 1), (n*q, kv, two, 1+q), (n*q+two*kv, kv, two, 1+q+kv)], 1+q+2*kv)
        got, all = self.get(x), np.concatenate(a)
        for card, b in zip(range(c.first, c.first+c.per_host), got):
            k = card*two//n
            starts = 32*(card*q), 32*(n*q+k*kv), 32*(n*q+(two+k)*kv)
            want = np.concatenate([all[:, s:s+32*w] for s, w in zip(starts, (q, kv, kv))], 1)
            np.testing.assert_array_equal(b[:, 32:], want)

    def test_little_room(self):
        """With little L1 a transfer is several programs."""
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(5)
        whole = rng.integers(-99, 100, (32*n*5, 32*n*40)).astype('f')
        rows = whole.reshape(n, 32*5, -1)
        columns = np.moveaxis(whole.reshape(len(whole), n, -1), 1, 0)
        x = self.put(rows, tt.bfloat16)
        with patch.object(Wire, 'free', lambda self: (n-1)*c.exchange.packet):       # a packet from each other card on every core
            np.testing.assert_array_equal(self.get(c.gather(x, 2)), self.mine(np.stack([whole]*n)))
            y = c.columns(x, [(0, 40, n, 0)], 40)
            np.testing.assert_array_equal(self.get(y), self.mine(columns))
            np.testing.assert_array_equal(self.get(c.rows(y)), self.mine(rows))
            np.testing.assert_array_equal(self.get(c.share(self.put(np.stack([whole]*n), tt.bfloat16))), self.mine(n*rows))

    def there_and_back(self, ahead):
        """Rows to columns and back, to all cards and back to one, each time from what the last one has left, and right behind a product: what is lost
        once stays lost."""
        c, tt, n, rng = self.cards, self.cards.tt, self.cards.n, np.random.default_rng(6)
        tall, wide, format, times = (1, 8*n, 'bfp4', 2) if SIMULATED else (20//n, 272, 'bfp4', 300)
        product = Matrix(c, Random(dict(a=(wide, wide, format))), [Block('a', None)], loose=True, chunks='bfp8')
        deep = Matrix(c, Random(dict(b=(32, 208, format))), [Block('b', None)], deep=True)
        ring = Ahead(c, [(deep, 13)]*2) if ahead else None
        x = self.put(rng.standard_normal((n, 32*tall, 32*wide), 'f'), tt.bfloat8_b)
        z, before = c.put(np.zeros((1, 1, 32*tall, 32*wide), 'f'), tt.bfloat8_b), self.get(x)

        def step():
            y = x
            for _ in range(1 if SIMULATED else 5):
                product.chunk(z)
                y = c.columns(y, [(0, wide//n, n, 0)], wide//n)
                product.chunk(z)
                y = c.rows(y)
                product.chunk(z)
                y = c.gather(y, 2)
                y = tt.multiply(c.share(y), 1/n, dtype=tt.bfloat8_b)            # so many times the same
            tt.copy(y, x)
        step()
        recording, start = Recording(c, step), time.monotonic()
        for _ in range(times):
            recording.run(blocking=True)
        print(f'{20*times} transfers {"with the ring " if c.ahead else ""}in {time.monotonic()-start:.2f} s', flush=True)
        recording.close()
        np.testing.assert_array_equal(self.get(x), before)
        if c.ahead:
            ring.close()
            c.ahead = None

    def test_there_and_back(self):
        self.there_and_back(False)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_beside_the_ring(self):
        """The memory has pushed weights into the L1 of the cores, and waits for room (nn/ahead.py)."""
        self.there_and_back(True)

    @unittest.skipIf(SIMULATED, 'a simulator has no time')
    def test_time(self):
        """In the sizes of the models: the chunks of Glimmer, whose cards have rows of their own, the streams of Nano and Qwen4, and a large one. The
        bytes over a link, in one direction: with four cards those of two cards go over each, but of what goes to all of them a half is passed on."""
        c, tt, n = self.cards, self.cards.tt, self.cards.n
        sizes = {tt.bfloat16: 2048, tt.bfloat8_b: 1088}
        q, kv, two = 128//n, 16//max(n, 4), min(n, 4)
        heads = [(0, q, n, 0), (128, kv, two, q), (128+kv*two, kv, two, q+kv), (144, q, n, q+2*kv)]

        def zeros(rows, columns, format):
            return c.put(np.zeros((1, 1, rows, 32*columns), 'f'), format)

        def time(name, x, f, tiles, over=2):
            measure.program(c, f'{n} cards, {name} in {x.dtype.name}', lambda: f(x), times=48, warm=4, links=tiles*sizes[x.dtype]*(1 if n == 2 else over))
        for rows in 640, 1920:
            own = rows//32//n
            time(f'columns {rows} x 273', zeros(rows//n, 273, tt.bfloat8_b), lambda x: c.columns(x, heads, 2*(q+kv)), own*2*(q+kv))
            time(f'rows {rows} x 128', zeros(rows, q, tt.bfloat8_b), c.rows, own*q)
        for rows, columns, format in ((2048, 64, tt.bfloat8_b), (2048, 64, tt.bfloat16), (1024, 96, tt.bfloat8_b), (512, 64, tt.bfloat8_b),
                                      (1920, 208, tt.bfloat8_b), (1920, 208, tt.bfloat16)):
            own = rows//32//n*columns
            time(f'gather {rows} x {columns}', zeros(rows//n, columns, format), lambda x: c.gather(x, 2), own, 1.5)
            time(f'share {rows} x {columns}', zeros(rows, columns, format), c.share, own)
        time('columns 1920 x 208', zeros(1920//n, 208, tt.bfloat16), lambda x: c.columns(x, [(0, 208//n, n, 0)], 208//n), 60//n*208//n)


if __name__ == '__main__':
    unittest.main()
