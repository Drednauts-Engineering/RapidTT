"""Replay the race between the first unit of a sparse expert, pushed by the DRISCs, and the second, read by the core itself.
The second can arrive first. Its tiles must not release the first to the unpacker. A trace can expose this even when the same
programs before recording always give the right answer. Run after changes to the senders, the ring or the sparse expert readers:

    bin/rapidtt python -m tests.on_cards tests.test_nn_expert_push
"""
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.mistral5 import Block, TIMES
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.delta import Delta
from rapidtt.nn.early import Early
from rapidtt.nn.launch import Launch
from rapidtt.nn.matrix import Matrix
from rapidtt.nn.moe import Experts, Router
from rapidtt.nn.rows import Rows, Run, everywhere
from rapidtt.nn.weights import pack
from tests import on_cards
from tests.test_nn_moe import Cards, NANO, Random
from tests.test_nn_speed import Random as Tiles


def routed(cards, rng):
    """Nano on one of two cards. Each input row is 32 times a different unit vector. Four rows take 28 experts, eight take 64.
    In each row about 11% of the inner values of an expert are positive, so the movers fetch just these rows of down."""
    s = replace(NANO, hidden=3072, experts=512, chosen=10, inner=2048)
    w = Random(rng)
    w.add('mlp.router', (s.hidden, s.experts), 'bfp8')
    w.add('mlp.into', (s.hidden, s.io), 'bfp8')
    w.add('mlp.bias', (1, s.experts), 'fp32')
    w.add('e.up', (s.experts*s.io, s.inner), 'mxfp4')
    w.add('e.down', (s.experts*s.inner, s.io), 'mxfp4')
    scores = np.zeros((s.hidden, s.experts), 'f')
    for i, start in enumerate((0, 6, 12, 18, 28, 38, 48, 54)):
        scores[i, start:start+s.chosen] = np.arange(s.chosen, 0, -1)/64
    for name, a in ('mlp.router', scores), ('mlp.into', np.eye(s.hidden, s.io, dtype='f')):
        tiles = w.tiles(name)
        tiles[:] = pack(a, 'bfp8').reshape(tiles.shape)
    w.have['mlp.bias'][0][:] = 0
    live = rng.random((s.experts, 8, s.inner)) < .11
    values = np.pad(np.where(live, 1., -1.).astype('f'), ((0, 0), (0, 24), (0, 0)))
    up = w.tiles('e.up')[::s.io//32]                    # the first 32 inputs of each expert
    up[:] = pack(values.reshape(-1, s.inner)/32, 'mxfp4').reshape(up.shape)
    return Experts(cards, w, 'e', s), Early(cards, w, 'mlp', Router(cards, w, 'mlp', s))


def pair(cards, tiles):
    """A linear layer without an FFN and a sparse one with experts. Only the parts that Block.events needs to plan the ring."""
    linear, sparse = Block.__new__(Block), Block.__new__(Block)
    linear.cards = sparse.cards = SimpleNamespace(n=2)
    linear.reads, sparse.reads = [None], [None, None]
    linear.up = linear.chosen = None
    linear.mixer = Delta.__new__(Delta)
    linear.mixer.mix = Matrix(cards, tiles, ['mix', 'alpha'], deep=True, cores=96)
    linear.mixer.out = Matrix(cards, tiles, 'out', deep=True)
    sparse.mixer = SimpleNamespace(index=Matrix(cards, tiles, 'index', cores=84), mix=Matrix(cards, tiles, 'qkv', deep=True, cores=96, padding=.2),
                                   out=Matrix(cards, tiles, 'proj', deep=True))
    sparse.mixer.leaves = sparse.mixer.mix              # as Lookup has it: the memory brings the matrices of the router during the attention
    sparse.chosen = SimpleNamespace(homes=None, early=SimpleNamespace(part=1.))
    sparse.up = Matrix(cards, tiles, 'up', act='relu2', deep=True, cores=96)
    sparse.down = Matrix(cards, tiles, [['down'], ['combine']], deep=True, loose=True)
    return linear, sparse


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'no DRISCs in the simulator')
class PushedExperts(Cards):
    def setUp(self):
        if on_cards.count() != 1:
            self.skipTest('one card')
        self.cards = on_cards.cards(trace_bytes=64 << 20, ring=64 << 10)
        self.addCleanup(self.cards.close)
        on_cards.soil(self.cards)

    def test_replay(self):
        """Keep the real projection traffic and both letters (router and experts). Use the measured delays of the two-card sums,
        recurrence and attention. In the last pair compare the experts to direct reads, and all six outputs to before recording."""
        cards, rng = self.cards, np.random.default_rng(765)
        scratch = everywhere(cards, 16)
        experts, early = routed(cards, rng)
        self.assertTrue(experts.sparse)
        tiles = Tiles(dict(mix=(96, 288, 'bfp4'), alpha=(96, 4, 'bf16'), out=(24, 96, 'bfp8'), index=(96, 4, 'bf16'), qkv=(96, 80, 'bfp8'),
                           proj=(64, 96, 'bfp8'), up=(96, 64, 'bfp8'), down=(64, 96, 'bfp8'), combine=(12, 96, 'bfp8')))
        lines = {k: self.put(rng.standard_normal((8, k*32), 'f')) for k in (96, 64, 24, 12)}
        x = self.put(32*np.eye(8, 3072, dtype='f'))
        pairs = [pair(cards, tiles) for _ in range(9)]
        us = TIMES[2][8]
        events = [us['first'], *(e for blocks in pairs for b in blocks for e in b.events(us, 8, experts.brought))]
        ring = Ahead(cards, events, 140 << 10, experts=experts)
        self.assertIsNotNone(ring.mail)
        for n, count in (4, 28), (8, 64):
            rows, result = Rows(cards, 8), {}
            rows.send([Run(0, 200, [1]*4)] if n == 4 else [Run(i, 200, [1]) for i in range(8)])

            def delay(us, reading=0):
                p = Launch(cards)
                p.move('nn_bench', p.all[-1:], common=[int(1350*(us-.68))], kind=6, rounds=1)
                if reading:
                    ring.wake(p, rows, (), 0, once=int(1350*reading))
                p.run(rows.table, scratch)

            def step():
                result.clear()
                ring.begin()
                for linear, sparse in pairs:
                    d, m, experts.behind = linear.mixer, sparse.mixer, sparse.up
                    first = d.mix.step(lines[96])
                    delay(24.94 if n == 4 else 23.23, 11 if n == 4 else 14)
                    d.out.step(lines[24])
                    delay(6.8)
                    m.index.step(lines[96])
                    m.mix.beside(lines[96], lambda: early.expect(rows, behind=m.mix))
                    self.assertIsNotNone(early.area)
                    delay(3.74 if n == 4 else 4.79)
                    delay(18.28 if n == 4 else 20.99, 2 if n == 4 else 5)
                    proj = m.out.step(lines[64])
                    chosen, z, _ = early.step(x, rows, experts)
                    self.assertIsNotNone(experts.area)
                    delay(6.1)
                    up = sparse.up.step(lines[96])
                    y = experts.step(z, chosen, rows)
                    delay(4.92 if n == 4 else 5.59)
                    down = sparse.down.step(lines[64], lines[12])
                    delay(6.4)
                    result.update(mix=first, proj=proj, z=z, up=up, experts=y, down=down)

            def read(t):
                return self.read(t)[0][:n].copy().view('<u4')

            with patch.object(cards, 'ahead', None):
                chosen, z, _ = early.step(x, rows, experts)
                self.assertEqual(self.read(chosen)[0][0, 0], count)
                want = read(experts.step(z, chosen, rows))
                del chosen, z
            self.assertTrue(np.isfinite(want.view('<f4')).all() and np.any(want))
            step()
            before = {name: read(t) for name, t in result.items()}
            np.testing.assert_array_equal(before['experts'], want, err_msg=f'{n} rows, before recording vs direct reads')
            trace = Recording(cards, step)
            try:
                for i in range(1, 26):
                    trace.run(blocking=True)
                    if i in (1, 2, 3, 4, 8, 16, 25):
                        for name, t in result.items():
                            np.testing.assert_array_equal(read(t), before[name], err_msg=f'{n} rows, replay {i}, {name}')
            finally:
                trace.close()
