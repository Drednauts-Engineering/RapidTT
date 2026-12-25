"""Whether what goes from card to card (nn/wire.py) comes through beside a busy memory: the products and the transfers of a layer of Glimmer's
chunks in their real sizes, without its attention and its norms. First each program alone, which says where cards stand still, then all behind each
other in a recording, hundreds of times. Also while the cores in the memory have filled their ring and wait (nn/ahead.py).

    On cards it takes the four of two hosts.
    tools/sim 4 -m unittest tests.test_wire_stands                          and 2: small, and a few times"""
import os
import time
import unittest

import numpy as np

from rapidtt.nets.glimmer import Glimmer
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.matrix import Block, Matrix
from tests import nn_glimmer
from tests.on_cards import cards
from tests.test_nn_room import Zeros

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ


class Stands(unittest.TestCase):
    def setUp(self):
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        if c.n == 1:
            self.skipTest('one card')
        c.wired = True

    def layer(self, rows, times, ahead=False):
        c, tt, m = self.cards, self.cards.tt, nn_glimmer.small() if SIMULATED else nn_glimmer.OFFICIAL
        n, mixer, weights = c.n, m.layers[0].mixer, Zeros(nn_glimmer.shapes(m, 'bfp4'))
        kv, usual = min(n, mixer.kv_heads), dict(loose=True, chunks='bfp8')
        four = [Block('layers.0.mixer.q'), Block('layers.0.mixer.k', parts=kv), Block('layers.0.mixer.v', parts=kv), Block('layers.0.mixer.gate')]
        project, mine = (Matrix(c, weights, four, whole=whole, **usual) for whole in (True, False))
        out, down = (Matrix(c, weights, Block(name, 'inputs'), whole=True, **usual) for name in ('layers.0.mixer.out', 'layers.0.ffn.down'))
        up = Matrix(c, weights, ['layers.0.ffn.gate', 'layers.0.ffn.up'], act='swiglu', whole=True, **usual)
        wide = mixer.head_dim//32
        heads = [(project.at[b.name], wide*(mixer.kv_heads//kv if b.parts else mixer.heads//n), kv if b.parts else n, mine.at[b.name]) for b in four]

        if ahead:                                           # it is closed with the cards, and these have room for one only
            Ahead(c, [(Matrix(c, weights, blocks, act=act, deep=True), us) for blocks, act, us in (
                (Block('layers.0.mixer.out', 'inputs'), None, 90), (['layers.0.ffn.gate', 'layers.0.ffn.up'], 'swiglu', 40),
                (Block('layers.0.ffn.down', 'inputs'), None, 13))])
            self.assertTrue(c.ahead)
            print(f'{c.wire.free()} bytes of L1 for what comes', flush=True)

        def zeros(rows, columns):
            return c.put(np.zeros((1, 1, rows, columns), 'f'), tt.bfloat8_b)
        x, found, part = zeros(rows//n, m.hidden), zeros(rows, mixer.heads//n*mixer.head_dim), zeros(rows, m.hidden)
        # What stands between two products waits for the first of them, as in a chunk
        steps = [('project', lambda _: project.chunk(x)), ('columns', lambda y: c.columns(y, heads, mine.width//32)),
                 ('rows', lambda _: c.rows(found)), ('out', out.chunk), ('up', up.chunk), ('down', down.chunk),
                 ('share', lambda _: c.share(part)), ('gather', lambda y: c.gather(y, 2))]
        for turn in range(2):
            y = None
            for name, f in steps:
                y = f(y)
                tt.synchronize_device(c.mesh)
                print(f'{rows} rows, turn {turn}: {name} has come through', flush=True)

        def all_of_them():
            y = None
            for _, f in steps:
                y = f(y)
        recording = Recording(c, all_of_them)
        start = time.monotonic()
        for i in range(times):
            recording.run(blocking=i % 50 == 49 or i+1 == times)            # 50 of them wait in the queue
            if i % 200 == 199:
                print(f'{rows} rows{", beside the ring" if ahead else ""}: {i+1} times in {time.monotonic()-start:.2f} s', flush=True)
        recording.close()

    def test_short(self):
        self.layer(32*4 if SIMULATED else min(Glimmer.chunks), 2 if SIMULATED else 2000)

    def test_long(self):
        self.layer(32*12 if SIMULATED else max(Glimmer.chunks), 2 if SIMULATED else 1000)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_short_beside_the_ring(self):
        self.layer(min(Glimmer.chunks), 2000, True)

    @unittest.skipIf(SIMULATED, 'the simulator reads all weights')
    def test_long_beside_the_ring(self):
        self.layer(max(Glimmer.chunks), 1000, True)


if __name__ == '__main__':
    unittest.main()
