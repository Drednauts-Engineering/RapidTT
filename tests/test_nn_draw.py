"""What the cards tell the host of the logits (nn/draw.py): against NumPy, tools/sim 2 -m unittest tests.test_nn_draw, and what the host makes of it."""
import os
import time
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.host_sampler import VOCAB, HostSampler, SamplingParams
from rapidtt.nn import draw
from rapidtt.nn.engine import Program, StepEngine
from rapidtt.nn.rows import Rows, Run, line
from rapidtt.spec.model import SoftCap
from tests.nn_fake import told as told_of
from tests.on_cards import cards, soil
from tests.test_nn_matrix import here

WORDS = 4416                        # 138 tiles: on 2 x 11 cores of one card 7 on each, and none on the last ones


def heard(words):
    """All but the sum: how many words, what was left out, the largest number, and the words in any order. words: [16]"""
    return *words[[0, 2]].tolist(), *sorted(words[3:3+(words[0] & 0xffff)].tolist())


def on_line(cards, parts):
    """A line in FP32. parts: [rows, columns] for every card."""
    tt, tile = cards.tt, cards.tt.Tile((len(parts[0]), 32))
    parts = [tt.Tensor(np.ascontiguousarray(p, '<f4')[None, None], tt.float32, layout=tt.TILE_LAYOUT, tile=tile) for p in parts]
    return tt.from_host_shards(parts, tt.MeshShape(*cards.shape)).to(cards.mesh, line(cards, parts[0].shape[-1], parts[0].shape[-2]))


def logits(rng, rows):
    y = rng.standard_normal((rows, WORDS), 'f')*2.2
    for i, row in enumerate(y):
        likely = rng.choice(WORDS, 3+4*i)
        row[likely] = rng.exponential(3, len(likely))+9
    y[1] = -30-np.abs(y[1])                         # all of them negative
    y[2, 256:320] = 11+rng.integers(0, 9, 64)/16    # more than a core can name, and equal ones among them
    y[3] = 3                                        # all are the same
    y[4, WORDS-1] = 40                              # the last word of all
    return y


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class Tell(unittest.TestCase):
    def setUp(self):
        self.cards = c = cards()
        self.addCleanup(c.close)
        soil(c)
        self.addCleanup(setattr, c, 'grid', c.grid)
        c.grid = c.tt.CoreCoord(c.grid.x, 2)

    def test_tell(self):
        c = self.cards
        for most, cap in (1, None), (8, None), (16, None), (32, None), (8, SoftCap(1.1, 20.)), (16, SoftCap(1.1, 20.)):
            with self.subTest(most, cap=cap):
                rng, rows = np.random.default_rng(most), Rows(c, most)
                words = -(-WORDS//32//c.n)*32
                y = logits(rng, rows.tile)
                heats = np.float32([1/.7, 1, 2.5, 1, .8, 0, 1e4, 1]*4)[:most]
                rows.send([Run(i, 0, [5], heat=h) for i, h in enumerate(heats)])
                parts = [np.pad(y, ((0, 0), (0, words*c.n-WORDS)))[:, i*words:][:, :words] for i in range(c.n)]
                y_ = on_line(c, parts)
                rest = draw.room(c, y_)
                told, (_, each, cores) = c.read(draw.tell(c, y_, rows, words, WORDS, rest, cap)), draw.shape(y_)
                full = 0
                for i, got in zip(here(c), told):
                    got = got.reshape(rows.tile, cores, draw.TOLD)[:most]
                    want = np.array([told_of(y[r, i*words:min((i+1)*words, WORDS)], heats[r], each, cores,
                                             cap and (cap.scale/cap.limit, cap.limit)) for r in range(most)])
                    self.assertEqual([[heard(w) for w in row] for row in got], [[heard(w) for w in row] for row in want])
                    full += np.count_nonzero(want[:, :, 0] >> 16 != 0x7f80)
                    got, want = (a[:, :, 1].copy().view('<f4') for a in (got, want))
                    off = np.abs(got-want)/np.maximum(want, 1e-28)
                    print(f'{most} rows, card {i}, cap {cap}: the sums are off by {off.max():.1e} at most, by row {off.max(1).round(5)}', flush=True)
                    worst = np.unravel_index(off.argmax(), off.shape)
                    self.assertLess(off.max(), 3e-4 if cap else 2e-4, f'row {worst[0]}, core {worst[1]}: {got[worst]} for {want[worst]}')
                self.assertGreater(full, 0 if most > 2 else -1, 'no core had more words than it can name')
                for i, got in zip(here(c), c.read(rest)):
                    for r in range(most):
                        np.testing.assert_array_equal(draw.row_of(got, rows.tile, r)[:words], parts[i][r])

    def test_weights(self):
        """Of words that are more and more unlikely, one number for all words of a core."""
        c, rows = self.cards, Rows(self.cards, 8)
        words = -(-WORDS//32//c.n)*32
        _, each, cores = draw.shape(on_line(c, [np.zeros((8, words), 'f')]*c.n))
        y = np.repeat(np.arange(cores), 32*each)[None, :words]*-np.float32([.25, 1, 2, 4, 6, 8, 1, 1])[:, None]
        heats = np.float32([1, 1, 1, 1, 1, 1, .5, 50])
        rows.send([Run(i, 0, [5], heat=h) for i, h in enumerate(heats)])
        x = on_line(c, [y]*c.n)
        told = c.read(draw.tell(c, x, rows, words, WORDS, draw.room(c, x)))[0].reshape(8, cores, draw.TOLD)
        many = np.array([min(32*each, max(0, words-32*each*i)) for i in range(cores)])
        for r in range(8):
            d = (y[r, ::32*each]*heats[r])[:cores]
            got = told[r, :, 1].copy().view('<f4')/np.maximum(many, 1)
            print(f'd {d.round(2)}\n  is {np.array2string(got, precision=4)}\n  of {np.array2string(got/np.exp(d.astype(float)), precision=5)}', flush=True)
            np.testing.assert_allclose(got[many > 0], np.exp(d.astype(float))[many > 0], 2e-4, 1e-30)


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class Time(unittest.TestCase):
    """Of the parts of a step whose tokens are drawn. They are the same as from the whole rows."""
    def test_time(self):
        c, rng = cards(trace_bytes=16 << 20), np.random.default_rng(5)
        self.addCleanup(c.close)
        for n in 1, 8, 16, 32:
            self.steps(c, rng, n, 1 if os.environ.get('RAPIDTT_SIMULATED') else 200)            # there is no time in the simulator

    def steps(self, c, rng, n, times):
        rows, words = Rows(c, n), -(-VOCAB//(32*c.n))*32
        y = np.zeros((rows.tile, words*c.n), 'f')
        y[:, :VOCAB] = np.round(rng.standard_normal((rows.tile, VOCAB))*16)/8
        for row in y:
            row[rng.integers(0, VOCAB, 40)] = 12+np.round(rng.exponential(3, 40)*8)/8
        x = on_line(c, np.split(y, c.n, 1))
        rest, samplers = draw.room(c, x), [[HostSampler(SamplingParams(top_p=.95, seed=i)) for i in range(n)] for _ in range(2)]
        e = NS(cards=c, vocab=VOCAB, words=words, net=NS(cap=None, order=None), landed=None)
        e.programs = {(n, 'told'): Program(c, lambda: (StepEngine.to_hosts(e, draw.tell(c, x, rows, words, VOCAB, rest)),)),
                      (n, 'rest'): Program(c, lambda: (StepEngine.to_hosts(e, rest),))}
        for step in Program.compile, Program.record:
            for p in e.programs.values():
                step(p)
        told, whole = e.programs.values()
        e.drawing = draw.Told(told.answer.arrays[0], c.hosts, draw.shape(x), words), n
        rows.send([Run(i, 0, [5], heat=1.) for i in range(n)])
        room, spent, missed = np.empty((1, VOCAB), 'f'), {k: [] for k in ('told', 'drawn', 'whole')}, []

        def clock(name, f):
            start = time.monotonic()
            out = f()
            spent[name].append(1e6*(time.monotonic()-start))
            return out

        def look(i):
            e.landed = None
            missed.append(i)
            return clock('whole', lambda: StepEngine.logits(e, [i], room))[0]
        for _ in range(times):
            clock('told', lambda: (told.replay(), told.read()))
            got = clock('drawn', lambda: [s.follow([], lambda _, options, u, i=i: StepEngine.draw(e, i, options, u), lambda _, i=i: look(i))[0]
                                          for i, s in enumerate(samplers[0])])
            self.assertEqual(got, [s.follow([], lambda *_: None, lambda _, i=i: y[i, :VOCAB])[0] for i, s in enumerate(samplers[1])])
        look(0)
        np.testing.assert_array_equal(room[0], y[0, :VOCAB])
        on_cards = [1e6*np.median([sum(p.time())/1e3 for _ in range(times)]) for p in (told, whole)]
        print(f'{n} rows of {VOCAB} words on {c.n} cards: {on_cards[0]:.0f} us on the cards, {np.median(spent["told"]):.0f} until the host has it, '
              f'{np.median(spent["drawn"]):.0f} to draw. {len(missed)-1} of {n*times} rows were needed, each {np.median(spent["whole"]):.0f} us, '
              f'{on_cards[1]:.0f} on the cards', flush=True)
        for p in e.programs.values():
            p.close()
        for t in x, rest:
            t.deallocate(True)


class Host(unittest.TestCase):
    def test_draw(self):
        """The token of the whole row, or none. That is rare. The logits are multiples of 1/8, so that BF16 has their differences as they are. mixed: the words do not stand in their order on the cards."""
        rng, n = np.random.default_rng(1), 60
        for cards, cap, mixed in (1, None, False), (4, None, False), (4, None, True), (2, SoftCap(1.1, 20.), True):
            tiles = -(-VOCAB//32//cards)
            each = -(-tiles//110)
            form = 8, each, -(-tiles//each)
            words, limit = 32*tiles, cap and (cap.scale/cap.limit, cap.limit)
            arrays = [np.zeros((1, 1, 8, draw.TOLD*form[2]), '<u4') for _ in range(cards)]
            order = NS(words=32*rng.permutation(cards*tiles).reshape(cards, tiles)) if mixed else None
            self.assertTrue(not mixed or 32*cards*tiles == VOCAB)
            places = (order.words[..., None]+np.arange(32)).reshape(-1) if mixed else np.arange(VOCAB)
            told = draw.Told(arrays, 1, form, words, cap, order)
            for params, missed in ((dict(temperature=0), 0), (dict(top_p=.95), 6), (dict(temperature=.7, top_p=.9), 1), (dict(), 8),
                                   (dict(temperature=.6, top_p=.95, top_k=20), 1), (dict(top_k=40), 6), (dict(min_p=.05), 0),
                                   (dict(temperature=1.4, top_p=.5, top_k=3, min_p=.01), 0), (dict(temperature=1e-7), 0)):
                with self.subTest(cards=cards, cap=cap, mixed=mixed, **params):
                    p = SamplingParams(seed=7, **params)
                    one, other = HostSampler(p), HostSampler(p)
                    rows = []               # that are asked for
                    for i in range(n):
                        x = rng.standard_normal(VOCAB, 'f')*2+rng.uniform(-3, 3)
                        likely = rng.integers(0, VOCAB, rng.integers(1, 60))
                        x[likely] = rng.exponential(3, len(likely))+12
                        x = np.round(x*8)/8
                        heat = 1e4 if p.greedy else min(1/p.temperature, 1e6)
                        for c, a in enumerate(arrays):
                            a[0, 0, i % 8] = told_of(x[places[c*words:(c+1)*words]], heat, *form[1:], limit).ravel()
                        whole = (limit[1]*np.tanh(limit[0]*x) if cap else x).astype('f')

                        def row(at):
                            rows.append(at)
                            return whole
                        got, _ = one.follow([], lambda _, options, u: told.draw(i % 8, options, u), row)
                        want, _ = other.follow([], lambda *_: None, lambda _: whole)
                        self.assertEqual(got, want, f'row {i}')
                    self.assertLessEqual(len(rows), missed)


if __name__ == '__main__':
    unittest.main()
