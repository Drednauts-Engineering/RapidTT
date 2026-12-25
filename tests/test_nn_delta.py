"""The linear attention (nn/delta.py) against NumPy: tools/sim 1 -m unittest tests.test_nn_delta.Steps

How long the recurrence takes: bin/rapidtt python -m tests.on_cards tests.test_nn_delta.Speed"""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools import measure                       # before the cards: it notes which line sends which program
from tests import qwen4_reference as reference


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def off(got, want):
    """The error of each row, as a part of the size of what is wanted."""
    return np.sqrt(np.square(got-want).mean(-1)/np.square(want).mean(-1))


def matrices(s, rng, a=(-3, 1), bias=(-5, -1)):
    """Random weights. a, bias: between which numbers those of the decay are. The projections leave the numbers of a normed input as they are."""
    columns = dict(q=s.q, k=s.k, v=s.v, z=s.out, a=s.values, b=s.values*s.updates)
    return dict({m: bf16(rng.standard_normal((s.hidden, n), 'f')/np.sqrt(s.hidden)) for m, n in columns.items()},
                out=bf16(rng.standard_normal((s.out, s.hidden), 'f')/np.sqrt(s.out)),
                taps=bf16(rng.standard_normal((4, s.channels), 'f')*.3+np.array([0, 0, .2, 1], 'f')[:, None]),
                decay=np.stack([rng.uniform(*a, s.values), rng.uniform(*bias, s.values)]).astype('f'),
                norm=1+.1*rng.standard_normal((1, s.out), 'f'))


def recurrence(s, p, w, state):
    """reference.delta() without the projections, ten times as fast: thousands of rows take minutes there."""
    group = np.arange(s.values)//s.fans
    mixed = reference.silu(reference.convolve(p[:, :s.channels], state['past'], w['taps']))
    state['past'] = reference.history(p[:, :s.channels], state['past'])[-(s.taps-1):]
    q, k, v = np.split(mixed, np.cumsum([s.q, s.k]), 1)
    z, a, b = np.split(p[:, s.channels:], np.cumsum([s.out, s.values]), 1)
    q = reference.unit(q.reshape(-1, s.heads, s.key))[:, group]/np.sqrt(s.key)
    k = reference.unit(k.reshape(-1, s.heads, s.updates, s.key))[:, group]
    v, beta = v.reshape(-1, s.values, s.updates, s.value), reference.sigmoid(b).reshape(-1, s.values, s.updates, 1)
    keep = np.exp(np.maximum(-np.exp(w['decay'][0])*reference.softplus(a+w['decay'][1]), -np.inf if s.floor is None else s.floor))
    S, out = state['s'].copy(), np.empty((len(p), s.values, s.value))
    more = np.empty_like(S)                                     # no new memory for every token, and no threads of a BLAS
    for t in range(len(p)):
        S *= keep[t, :, None, None]
        for u in range(s.updates):
            error = (v[t, :, u]-np.einsum('hkv,hk->hv', S, k[t, :, u]))*beta[t, :, u]
            S += np.einsum('hk,hv->hkv', k[t, :, u], error, out=more)
        out[t] = np.einsum('hkv,hk->hv', S, q[t])
    state['s'] = S
    scale, z = w['norm'].reshape(-1, s.value), z.reshape(out.shape)
    gate = reference.sigmoid(z) if s.gate == 'sigmoid' else reference.silu(z)
    out = reference.rms(out, scale, s.eps)*gate if s.norm_first else reference.rms(out*gate, scale, s.eps)
    return out.reshape(len(p), -1)


class Sequences:
    """What the reference has for each slot: the state after the tokens that were accepted, and the last step."""
    def __init__(self, shape, weights, projections=True):
        """projections: False for the recurrence alone. Then a row is what the projections give."""
        w = {k: np.asarray(v, 'd') for k, v in weights.items()}
        w['in'] = np.concatenate([w[m] for m in 'qkvzab'], 1)
        self.shape, self.weights, self.slots, self.last = shape, w, {}, {}
        self.width, self.compute = (shape.hidden, reference.delta) if projections else (w['in'].shape[1], recurrence)

    def _run(self, state, p):
        state = {k: v.copy() for k, v in state.items()}
        return self.compute(self.shape, np.asarray(p, 'd'), self.weights, state), state

    def accept(self, slot, count):
        """So many rows of the last step count. Returns the position behind them."""
        at, state = self.slots[slot]
        self.slots[slot] = at+count, self._run(state, self.last[slot][:count])[1]
        return at+count

    def step(self, slot, p, fresh=False):
        """What the recurrence gives for these projections."""
        if fresh:
            self.slots[slot] = 0, reference.fresh_delta(self.shape)
        self.last[slot] = p
        return self._run(self.slots[slot][1], p)[0]


class OnCards(unittest.TestCase):
    def setUp(self):
        from tests.on_cards import cards, soil
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        soil(self.cards)

    def net(self, shape, weights, slots=8):
        from rapidtt.nn.delta import Delta
        from rapidtt.nn.engine import State
        from rapidtt.nn.weights import Weights, Writer
        with tempfile.TemporaryDirectory() as folder:
            out = Writer(Path(folder)/'set', {})
            for name, a in weights.items():
                out.add(f'layers.0.mixer.{name}', a, 'fp32' if name in ('decay', 'norm') else 'bf16')
            out.close()
            return Delta(self.cards, Weights(Path(folder)/'set'), 'layers.0.mixer', shape, State(self.cards, slots, 16, 4096))

    def host(self, net, p, tall):
        """The projections p [rows, columns] as the cards have them: q, k, v and z divided, a and b on all."""
        s, n, lines = net.shape, self.cards.n, np.zeros((self.cards.n, tall, net.mix.width), 'f')
        for name, a in zip('qkvzab', np.split(p, np.cumsum([s.q, s.k, s.v, s.out, s.values]), 1)):
            for i in range(n):
                x, at = a if name in 'ab' else np.split(a, n, 1)[i], 32*net.at[name]
                lines[i, :len(x), at:at+x.shape[1]] = x
        return self.lines(lines)

    def lines(self, lines):
        """[cards, rows, columns] in BF16 on the host. Up to 32 rows are in tiles of this height."""
        tt = self.cards.tt
        shards = [tt.Tensor(a[None, None].copy(), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((min(a.shape[0], 32), 32))) for a in lines]
        return tt.from_host_shards(shards, tt.MeshShape(*self.cards.shape))

    def read(self, y):
        """A line: [cards, rows, columns]"""
        tt = self.cards.tt
        if y.dtype != tt.bfloat16:
            y = tt.typecast(y, tt.bfloat16)
        parts = y.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer()
        shards = [np.asarray(parts.get_shard(tt.MeshCoordinate(*divmod(i, self.cards.shape[1]))).__array__()) for i in range(self.cards.n)]
        return np.stack([(a.view('<u2').astype('<u4') << 16).view('<f4').reshape(y.shape[-2], y.shape[-1]) for a in shards])

    def shapes(self):
        from rapidtt.nn.delta import Shape
        qwen = Shape(hidden=64, heads=4, fans=2)
        nano = Shape(hidden=64, heads=8, value=64, updates=3, gate='silu', norm_first=False, eps=1e-5)
        flash = Shape(hidden=64, heads=8, value=64, updates=3, gate='silu', norm_first=False, eps=1e-5, floor=-20)
        return dict(qwen=qwen, nano=nano, flash=flash)


class Reference(unittest.TestCase):
    def test_recurrence(self):
        """The fast one is right."""
        for name, s in OnCards.shapes(None).items():
            rng = np.random.default_rng(0)
            truth = Sequences(s, matrices(s, rng), False)
            w = dict(truth.weights, out=np.eye(s.out)) | {'in': np.eye(truth.width)}
            slow, fast = reference.fresh_delta(s), reference.fresh_delta(s)
            for rows in 40, 5:
                p = rng.standard_normal((rows, truth.width))
                np.testing.assert_allclose(recurrence(s, p, w, fast), reference.delta(s, p, w, slow), 1e-9, 1e-12, err_msg=name)
                for key in slow:
                    np.testing.assert_allclose(fast[key], slow[key], 1e-9, 1e-12, err_msg=name)


class Program:
    """A step or a chunk of a net, recorded: run(runs, p) computes these rows for the inputs p [rows, columns]."""
    def __init__(self, test, net, most, projections=False):
        from rapidtt.nn.rows import Rows, Run, line
        self.test, self.net, self.projections, self.rows = test, net, projections, Rows(test.cards, most)
        tt, mesh, tall, s = test.cards.tt, test.cards.mesh, most if most > 32 else self.rows.tile, net.shape
        self.tall, self.width = tall, s.hidden if projections else net.mix.width
        columns = s.hidden if projections else s.channels+s.out+s.values*(1+s.updates)
        self.x = self.host(np.zeros((most, columns), 'f')).to(mesh, tt.DRAM_MEMORY_CONFIG if most > 32 else line(test.cards, self.width, tall))
        run = (net.chunk if most > 32 else net.step) if projections else net.recur
        self.rows.send([Run(0, 0, [0]*most)])
        run(self.x, self.rows)
        self.trace = tt.begin_trace_capture(mesh, cq_id=0)
        self.out = run(self.x, self.rows)
        tt.end_trace_capture(mesh, self.trace, cq_id=0)

    def host(self, p):
        if not self.projections:
            return self.test.host(self.net, p, self.tall)
        return self.test.lines(np.broadcast_to(np.pad(p, ((0, self.tall-len(p)), (0, 0))), (self.test.cards.n, self.tall, p.shape[1])))

    def run(self, runs, p):
        tt, s = self.test.cards.tt, self.net.shape
        self.rows.send(runs)
        tt.copy_host_to_device_tensor(self.host(p), self.x)
        tt.execute_trace(self.test.cards.mesh, self.trace, cq_id=0, blocking=True)
        got = self.test.read(self.out)[:, :len(p)]
        return got[..., :s.hidden].sum(0) if self.projections else np.concatenate(got, 1)

    def close(self):
        self.test.cards.tt.release_trace(self.test.cards.mesh, self.trace)


class Steps(OnCards):
    def play(self, s, weights, most, steps, rng, tokens=None, longest=32, restart=.1, projections=False, slots=8):
        """Steps of up to `most` rows, a number or several that take turns, with random runs of random slots, each behind some row of the one before
        it, recorded once and replayed. Returns the errors of all rows. tokens(rng, rows): the inputs. projections: False for the recurrence alone."""
        from rapidtt.nn.rows import Run
        net, truth, errors = self.net(s, weights), Sequences(s, weights, projections), []
        tokens = tokens or (lambda rng, rows: rng.standard_normal((rows, truth.width), 'f'))
        programs = {n: Program(self, net, n, projections) for n in np.atleast_1d(most).tolist()}
        for _ in range(steps):
            free = int(rng.choice(list(programs)))
            program, runs, want = programs[free], [], []
            for slot in rng.permutation(slots):
                m = min(int(rng.integers(1, longest+1)), free)
                if not m or runs and rng.random() < .15:
                    break
                fresh = slot not in truth.slots or rng.random() < restart
                start = 0 if fresh else truth.accept(slot, int(rng.integers(1, len(truth.last[slot])+1)))
                p = bf16(tokens(rng, m))
                want.append((p, truth.step(slot, p, fresh)))
                runs.append(Run(int(slot), start, [0]*m))
                free -= m
            p, y = (np.concatenate(a) for a in zip(*want))
            errors.append(off(program.run(runs, p), y))
        for program in programs.values():
            program.close()
        return np.concatenate(errors)

    def prompt(self, s, weights, plan, rng, projections=False, most=96):
        """plan: [(slot, rows, how many of the rows before them were accepted)]. More than 32 rows are a chunk, one of `most`. Of these all are accepted, or
        up to 32 fewer: the end of any row of the last tile, and its beginning. Returns the errors of all rows."""
        from rapidtt.nn.rows import Run
        net, truth, errors = self.net(s, weights), Sequences(s, weights, projections), []
        programs = {n: Program(self, net, n, projections) for n in (32, most)}
        for slot, m, before in plan:
            start = truth.accept(slot, before) if before else 0
            p = bf16(rng.standard_normal((m, truth.width), 'f'))
            y = truth.step(slot, p, not before)
            errors.append(off(programs[32 if m <= 32 else most].run([Run(slot, start, [0]*m)], p), y))
        for program in programs.values():
            program.close()
        return np.concatenate(errors)

    def check(self, name, errors, most=4e-3, mean=2.5e-3):
        """The rounding of the result to BF16 alone makes an error of 0.17 %, that to BFP8 one of 0.7 to 0.85 %."""
        print(f'{name}: {len(errors)} rows, error {100*errors.mean():.3f} %, at most {100*errors.max():.3f} %', flush=True)
        self.assertLess(errors.mean(), mean, name)
        self.assertLess(errors.max(), most, name)

    def test_long(self):
        """A state takes the kept rows only now and then, so one row a step has to go on for longer than that."""
        rng = np.random.default_rng(5)
        for name, most, steps, longest in ('qwen', 1, 40, 1), ('nano', 1, 24, 1), ('nano', 8, 12, 2), ('qwen', 8, 14, 8):
            s = self.shapes()[name]
            self.check(f'{name}, {steps} steps of {most} rows', self.play(s, matrices(s, rng), most, steps, rng, longest=longest, restart=0, slots=2))

    def test_fold_among_shorter_runs(self):
        """With 16 heads per card this mix of short writes and long reads could stop a card. Read the new pages back at the next step."""
        from rapidtt.nn.rows import Run
        rng = np.random.default_rng(17)
        s = replace(self.shapes()['qwen'], heads=8*self.cards.n)
        weights = matrices(s, rng)
        net, truth = self.net(s, weights), Sequences(s, weights, projections=False)
        wide, step = Program(self, net, 32), Program(self, net, 16)
        self.addCleanup(wide.close)
        self.addCleanup(step.close)

        def run(program, counts):
            runs, inputs, want = [], [], []
            for slot, count in enumerate(counts):
                if not count:
                    continue
                start = truth.accept(slot, len(truth.last[slot])) if slot in truth.last else 0
                runs.append(Run(slot, start, [0]*count))
                inputs.append(bf16(rng.standard_normal((count, truth.width), 'f')))
                want.append(truth.step(slot, inputs[-1], not start))
            return off(program.run(runs, np.concatenate(inputs)), np.concatenate(want))

        for i, n in enumerate((31, 5, 3, 22)):
            run(wide, [0]*i+[32])
            run(wide, [0]*i+[n])
        self.check('one full window', run(step, [5, 5, 2, 2]))
        self.check('behind the fold', run(step, [1]*4))

    def test_steps(self):
        s, rng = self.shapes()['qwen'], np.random.default_rng(0)
        for most, steps, longest in (8, 20, 5), (32, 8, 20), (1, 12, 1), (16, 8, 9), ((1, 8, 16, 32), 24, 20):
            self.check(f'{most} rows', self.play(s, matrices(s, rng), most, steps, rng, longest=longest))
        s = replace(s, heads=16)                        # 32 value heads: on one card a core has up to three runs of a step
        self.check('8 runs, 32 value heads', self.play(s, matrices(s, rng), 8, 6, rng, longest=1))
        for name, longest in ('qwen', 12), ('nano', 7):     # some of them in several passes
            s = replace(self.shapes()[name], heads=16 if name == 'qwen' else 32)
            self.check(f'runs of up to {longest} rows, 32 value heads of {name}', self.play(s, matrices(s, rng), 32, 8, rng, longest=longest))

    def test_alone(self):
        """One row chooses a shorter triangle. Its bits are those of a row among eight, also after the window has gone into S."""
        from rapidtt.nn.rows import Run
        rng = np.random.default_rng(10)
        for name in 'qwen', 'nano':
            s = self.shapes()[name]
            net = self.net(s, matrices(s, rng), slots=9)
            alone, together = Program(self, net, 1), Program(self, net, 8)
            for step in range(32//s.updates+3):
                p = bf16(rng.standard_normal((8, s.channels+s.out+s.values*(1+s.updates)), 'f'))
                a = alone.run([Run(8, step, [0])], p[:1])
                slots = rng.permutation(8).tolist()
                b = together.run([Run(slot, step, [0]) for slot in slots], p[slots])
                np.testing.assert_array_equal(a[0], b[slots.index(0)])
            alone.close()
            together.close()

    def test_fold_beside(self):
        """Sharing the reads or using idle lanes gives the same bits as when those lanes have their own runs."""
        from rapidtt.nn.rows import Run
        rng = np.random.default_rng(32)
        for name, heads in ('nano', 6), ('flash', 10), ('nano', 12), ('flash', 40), ('qwen', 4):
            s = replace(self.shapes()[name], heads=heads*self.cards.n)
            n = 5 if name == 'qwen' else 4
            program = Program(self, self.net(s, matrices(s, rng)), 8)
            try:
                for start in (range(0, 40, 5) if n == 5 else (0, 4, 8, 11, 14, 15, 17, 21)):
                    p = bf16(rng.standard_normal((8, s.channels+s.out+s.values*(1+s.updates)), 'f'))
                    a = program.run([Run(0, start, [0]*n)], p[:n])
                    b = program.run([Run(1, start, [0]*n), Run(2, 0, [0]*2), Run(3, 0, [0]*(6-n))], p)
                    np.testing.assert_array_equal(a, b[:n])
            finally:
                program.close()

    def test_changing_runs(self):
        """Qwen4: a lane solves keys only when it has no run of its own. Replay with that lane always busy."""
        from rapidtt.nn.rows import Run
        s, rng = self.shapes()['qwen'], np.random.default_rng(565)
        net = self.net(s, matrices(s, rng))
        programs = {n: Program(self, net, n) for n in (8, 32, 96)}
        for p in programs.values():
            self.addCleanup(p.close)

        def play(busy):
            rng = np.random.default_rng(444)
            # Four runs, a single run that folds the window, five runs, then a single run again. Accept only part of the five rows.
            for plan in ([(0, 0, 28)], [(0, 28, 2), (1, 0, 2), (2, 0, 2), (3, 0, 2)], [(0, 30, 5)],
                         [(4, 0, 1), (2, 2, 1), (1, 2, 2), (0, 33, 3), (3, 2, 1)], [(3, 3, 5)], [(6, 0, 96)], [(0, 36, 5)]):
                runs = [Run(slot, start, [0]*n) for slot, start, n in plan]
                rows = sum(n for _, _, n in plan)
                x = rng.standard_normal((rows, s.channels+s.out+2*s.values), 'f')
                if busy and len(runs) == 1 and rows == 5:
                    runs.append(Run(5, 0, [0]))
                    x = np.concatenate([x, x[:1]])
                yield programs[8 if rows <= 8 else 32 if rows <= 32 else 96].run(runs, x)[:rows]

        usual, busy = list(play(False)), list(play(True))
        for a, b in zip(usual, busy):
            np.testing.assert_array_equal(a, b)

    def test_quiet(self):
        """The memory that brings weights stands still until the states have come (nn/ahead.py). Whether a core has a run, several or none, it says so once."""
        from rapidtt.nn.rows import Rows, Run, line
        from tests.nn_ring import Quiet
        s, rng = self.shapes()['qwen'], np.random.default_rng(6)
        for heads, most in (4, 8), (32, 8), (4, 16):        # with 32 value heads some cores have more than one run
            shape = replace(s, heads=heads, fans=1)
            net, ahead = self.net(shape, matrices(shape, rng)), Quiet(self.cards)
            rows, wide = Rows(self.cards, most), shape.channels+shape.out+shape.values*(1+shape.updates)
            accepted = [0]*8
            for runs in [1]*8, [3], [5], [2, 1, 4], [1]*8:
                rows.send([Run(slot, accepted[slot], [0]*m) for slot, m in enumerate(runs)])
                for slot in range(len(runs)):             # the next step keeps just one row of this one, even when there are drafts
                    accepted[slot] += 1
                p = self.host(net, rng.standard_normal((sum(runs), wide), 'f'), rows.tile)
                x = p.to(self.cards.mesh, line(self.cards, p.shape[-1], rows.tile))
                want = self.read(net.recur(x, rows))
                self.cards.ahead, before = ahead, ahead.told()
                try:
                    got = self.read(net.recur(x, rows))
                finally:
                    self.cards.ahead = None
                np.testing.assert_array_equal(got, want)
                self.assertEqual(ahead.told()-before, 96*7, f'{heads} heads, {most} rows, runs {runs}')

    def test_hard_inputs(self):
        s, rng = self.shapes()['qwen'], np.random.default_rng(1)
        one = rng.standard_normal((1, s.channels+s.out+s.values*2), 'f')
        one[:, -s.values:] = 8                        # beta is 1
        self.check('the same token, no decay', self.play(s, matrices(s, rng, (-8, -8), (-8, -8)), 32, 6, rng, lambda rng, rows: one.repeat(rows, 0),
                                                         restart=0))
        self.check('g < -50', self.play(s, matrices(s, rng, (4, 4), (1, 1)), 8, 6, rng, longest=5))
        now_and_then = matrices(s, rng, (0, 0), (0, 0))
        at = s.channels+s.out

        def tokens(rng, rows):
            p = rng.standard_normal((rows, at+s.values*2), 'f')
            p[:, at:at+s.values] = np.where(rng.random((rows, s.values)) < .2, 60, -40)
            return p
        self.check('now and then g = -60', self.play(s, now_and_then, 32, 6, rng, tokens))

    def test_whole(self):
        """With the projections, which round their results to BF16."""
        rng = np.random.default_rng(3)
        for name, most in ('qwen', 8), ('nano', 32):
            s = self.shapes()[name]
            self.check(f'all of {name}, {most} rows', self.play(s, matrices(s, rng), most, 6, rng, longest=8, projections=True), 2e-2, 1e-2)
        plan = (3, 96, 0), (3, 5, 96), (3, 29, 3), (3, 70, 29), (3, 2, 70)
        self.check('all of nano, chunks', self.prompt(s, matrices(s, rng), plan, rng, projections=True), 2e-2, 1e-2)

    def test_chunks(self):
        """Chunks and steps take turns, and the chunks are not always full."""
        from rapidtt.nn.delta_chunk import Chunks
        rng = np.random.default_rng(4)
        for name, split, gives in (('qwen', 1, 'bf16'), ('qwen', 2, 'bf16'), ('qwen', 4, 'bf16'), ('qwen', None, 'bfp8'), ('nano', 1, 'bf16'), ('nano', 2, 'bf16'),
                                   ('flash', 1, 'bf16'), ('flash', 2, 'bf16')):
            s = self.shapes()[name]
            # The last rows of 70 stand in the ring where those before them have been. A chunk of 96 rows, 70, 40, 33: what comes next goes on behind its
            # end, behind another row of its last tile, and at the beginning of this tile, as a step and as a chunk
            plan = ((3, 96, 0), (3, 5, 96), (1, 32, 0), (3, 29, 3), (3, 70, 29), (1, 40, 32), (3, 4, 70), (3, 3, 2), (1, 1, 40), (2, 33, 0), (2, 2, 33),
                    (0, 96, 0), (0, 20, 64), (0, 12, 20), (0, 96, 12), (0, 96, 64), (0, 7, 77), (4, 33, 0), (4, 2, 32), (5, 40, 0), (5, 96, 32), (5, 32, 65),
                    (6, 70, 0), (6, 1, 67), (6, 6, 1))
            with patch.object(Chunks, 'split', split), patch.object(Chunks, 'gives', gives):
                self.check(f'chunks of {name}, {split or "the best number of"} keepers of a head, outputs in {gives}',
                           self.prompt(s, matrices(s, rng), plan, rng), *((1.4e-2, 1e-2) if gives == 'bfp8' else ()))
                # Decays of 10 to 3,000 in 32 tokens: some blocks forget all that was before them
                self.check(f'chunks of {name} that forget', self.prompt(s, matrices(s, rng, (-1, 4), (-1, 1)), plan, rng),
                           *((1.4e-2, 1e-2) if gives == 'bfp8' else ()))

    def test_late_gates(self):
        """The finisher of a head hears of every packet long after its keepers: when it has all of their outputs, gates are still missing. On a card that is
        rare, and then a chunk of Nano on two cards did not end."""
        from rapidtt.nn.delta_chunk import Chunks
        from rapidtt.nn.launch import Launch

        class Late(Launch):
            def kernel(self, config, name, cores, args, common, constants, tensors=()):
                super().kernel(config, name, cores, args, common, dict(constants, late=20000), tensors)
        rng = np.random.default_rng(7)
        for name in 'qwen', 'nano':
            s = self.shapes()[name]
            with patch('rapidtt.nn.delta_chunk.Launch', Late), patch.object(Chunks, 'split', 2), patch.object(Chunks, 'gives', 'bf16'):
                self.check(f'chunks of {name}, gates that come late', self.prompt(s, matrices(s, rng), ((3, 96, 0), (3, 96, 64), (3, 5, 96), (1, 70, 0), (1, 3, 70)), rng))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'too many chunks for a simulator')
    def test_again(self):
        """The longest chunks, as one of several cards has them, hundreds of times: they always end, and with the same bits."""
        from rapidtt.nn.rows import Run
        small, rng = self.shapes(), np.random.default_rng(8)
        for name, s, most in (('half of Nano', replace(small['nano'], heads=12), 2048), ('a quarter of Nano', replace(small['nano'], heads=6), 2048),
                              ('half of Flash', replace(small['flash'], heads=12), 2048), ('a quarter of Qwen4', small['qwen'], 8192)):
            net = self.net(s, matrices(s, rng))
            program, p = Program(self, net, most), bf16(rng.standard_normal((most, s.channels+s.out+s.values*(1+s.updates)), 'f'))
            first, others = program.run([Run(0, 0, [0]*most)], p), 0
            for _ in range(15):
                for _ in range(39):
                    self.cards.tt.execute_trace(self.cards.mesh, program.trace, cq_id=0, blocking=False)
                others += (program.run([Run(0, 0, [0]*most)], p) != first).any()
            program.close()
            print(f'{name}, {len(net.chunks.roles()[0])//net.heads} keepers of a head: 600 chunks of {most} rows, {others} of 15 with other bits', flush=True)
            self.assertEqual(others, 0, name)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the NoC of a simulator has no delays')
    def test_same_bits(self):
        """Steps in which some read a prompt while others write, thousands of times: always with the same bits. A core asks for up to 1,664 pieces of
        a run, and the NoC counts them in 8 bits. When 256 were on their way the core began without them, once in 56 steps of Qwen4."""
        from rapidtt.nn.rows import Run
        small, rng = self.shapes(), np.random.default_rng(9)
        at, left, steps = [0]*8, rng.integers(20, 71, 8).tolist(), []
        for _ in range(60):
            runs, free = [], 32
            for slot in rng.permutation(8).tolist():
                if at[slot] > 110:
                    at[slot], left[slot] = 0, int(rng.integers(20, 71))
                m = min(int(rng.integers(8, 17)), left[slot], free) if left[slot] > 0 else min(int(rng.integers(1, 6)), free)
                if m:
                    runs.append(Run(slot, at[slot], [0]*m))
                at[slot], left[slot], free = at[slot]+m, left[slot]-m, free-m
            steps.append(runs)
        for name, s in ('Qwen4', replace(small['qwen'], heads=16)), ('half of Nano', replace(small['nano'], heads=12)):
            program, first, others, count = Program(self, self.net(s, matrices(s, rng)), 32), [], 0, 0
            p, begin = bf16(rng.standard_normal((32, s.channels+s.out+s.values*(1+s.updates)), 'f')), time.monotonic()
            self.cards.tt.copy_host_to_device_tensor(program.host(p), program.x)
            while time.monotonic()-begin < 15:
                for i, runs in enumerate(steps):
                    program.rows.send(runs)
                    self.cards.tt.execute_trace(self.cards.mesh, program.trace, cq_id=0, blocking=True)
                    got = self.read(program.out)[:, :sum(len(r.tokens) for r in runs)]
                    if count < len(steps):
                        first.append(got)
                    others, count = others+int((got != first[i]).any()), count+1
            program.close()
            print(f'{name}: {count} steps of up to 32 rows, {others} with other bits', flush=True)
            self.assertEqual(others, 0, name)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'too many rows for a simulator')
    def test_large_chunks(self):
        """The chunks of one card, and what one of two and of four cards has of them: all of their rows and some, and what goes on behind them."""
        rng, qwen = np.random.default_rng(6), self.shapes()['qwen']
        for name, s, most in (('a quarter of Qwen4', qwen, 8192), ('half of Qwen4', replace(qwen, heads=8), 4096), ('Qwen4', replace(qwen, heads=16), 4096)):
            some = most*9//16
            errors = self.prompt(s, matrices(s, rng), ((0, most, 0), (0, some, most), (0, 20, some-8), (0, 100, 8)), rng, most=most)
            self.check(f'{name}, chunks of {most} rows', errors, 1.4e-2, 1e-2)

    def test_three_updates(self):
        rng = np.random.default_rng(2)
        for name, most, steps, longest in ('nano', 8, 12, 8), ('flash', 32, 5, 32), ('nano', 1, 6, 1):
            s = self.shapes()[name]
            self.check(f'{name}, {most} rows', self.play(s, matrices(s, rng), most, steps, rng, longest=longest))


class Often(OnCards):
    """Does the memory go on to answer? It has stopped after 1,000 to 100,000 of these programs, and with it the whole card, until somebody reset it: many cores wrote 64 bytes at a
    time to the GDDR and wanted an answer for each, while others read 16 KB at a time over the same NoC (docs/engine.md, 5). A recording has as many layers as Flash, one behind the other.
    Eight people are at different places, so in every step the window of somebody is full. Some of their rows are taken back.

    bin/rapidtt python -m tests.on_cards tests.test_nn_delta.Often"""
    LAYERS, SECONDS = 40, 20.

    def go_on(self, name, s, most, seconds):
        """Steps of up to `most` rows for so long. Returns how many programs there were."""
        from rapidtt.nn.rows import Run
        rng, nets = np.random.default_rng(0), [self.net(s, matrices(s, np.random.default_rng(i))) for i in range(self.LAYERS)]

        def layers(x, rows):
            for net in nets:
                y = net.recur(x, rows)
            return y
        program, at, done, taken = Program(self, SimpleNamespace(shape=s, mix=nets[0].mix, at=nets[0].at, recur=layers), most), [0]*8, 0, [0]*8

        def step(some):
            nonlocal done
            for slot, m in some:                            # some of the rows before were right
                at[slot] = 0 if at[slot]+m > 4000 else at[slot]+(int(rng.integers(1, taken[slot]+1)) if taken[slot] else 0)
                taken[slot] = m
            program.rows.send([Run(slot, at[slot], [0]*m) for slot, m in some])
            self.cards.tt.execute_trace(self.cards.mesh, program.trace, cq_id=0, blocking=False)
            done += 1
        program.run([Run(0, 0, [0]*most)], rng.standard_normal((most, s.channels+s.out+s.values*(1+s.updates)), 'f'))
        begin = time.monotonic()
        try:
            for slot in range(8):                           # somebody has more rows than who comes behind him
                for _ in range(8-slot):
                    step([(slot, 1)])
            while time.monotonic() < begin+seconds:
                for _ in range(20):
                    step([(slot, int(rng.integers(1, most//8+1))) for slot in range(8)])
                self.cards.tt.synchronize_device(self.cards.mesh)
        except RuntimeError as e:
            raise AssertionError(f'{name}, {most} rows: the card answered no more after {(done-20)*self.LAYERS:,} to {done*self.LAYERS:,} programs') from e
        print(f'{name}, 8 people, steps of {most} rows: {done*self.LAYERS:,} programs in {time.monotonic()-begin:.1f} s, and the card still answers', flush=True)
        program.close()
        return done*self.LAYERS

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the memory of a simulator always answers')
    def test_flash(self):
        s = replace(self.shapes()['flash'], heads=10)       # a card of four has as many of 40
        for most in 8, 32:
            self.go_on('a quarter of Flash', s, most, self.SECONDS)


class Speed(OnCards):
    """Without the projections: Nano and Qwen4 on one card, and what one of two and of four cards has. As in use, each step goes on behind the
    last row of the one before."""
    def cases(self, shapes=('half of Nano', 'Nano', 'a quarter of Nano', 'Qwen4', 'a quarter of Qwen4'),
              steps=((1, [1]), (8, [4]), (8, [1]*8), (32, [4]*8))):
        from rapidtt.nn.rows import Run
        small = self.shapes()
        sizes = {'Nano': replace(small['nano'], heads=24), 'half of Nano': replace(small['nano'], heads=12),
                 'a quarter of Nano': replace(small['nano'], heads=6), 'Qwen4': replace(small['qwen'], heads=16),
                 'half of Qwen4': replace(small['qwen'], heads=8), 'a quarter of Qwen4': small['qwen']}
        for name in shapes:
            s = sizes[name]
            net = self.net(s, matrices(s, np.random.default_rng(0)))
            for most, runs in steps:
                program, step = Program(self, net, most), 0
                program.run([Run(0, 0, [0]*most)], np.random.default_rng(1).standard_normal((most, s.channels+s.out+s.values*(1+s.updates)), 'f'))

                def run():
                    nonlocal step
                    program.rows.send([Run(slot, step*m, [0]*m) for slot, m in enumerate(runs)])
                    self.cards.tt.execute_trace(self.cards.mesh, program.trace, cq_id=0, blocking=False)
                    step += 1
                yield f'{name}, {len(runs)} x {runs[0]} rows', net, run
                program.close()

    def test_early_out(self):
        """Nano on one card. While 24 cores update their states the memory brings the 6 blocks of every core of out. Same bits as with the deep matrix."""
        from rapidtt.nn import push
        from rapidtt.nn.ahead import Ahead
        from rapidtt.nn.launch import Marks
        from rapidtt.nn.matrix import Block, Matrix
        from rapidtt.nn.moe import Experts
        from rapidtt.nn.rows import Rows, Run, everywhere, line
        from tests.on_cards import bring_blocks
        from tests.test_nn_moe import NANO, Random
        from tests.test_nn_speed import Random as Tiles
        cards, rng = self.cards, np.random.default_rng(1)
        if cards.n != 1:
            self.skipTest('Nano on one card')
        s, rows = replace(self.shapes()['nano'], heads=24), Rows(cards, 1)
        net = self.net(s, matrices(s, rng))
        data = rng.standard_normal((1, s.channels+s.out+s.values*(1+s.updates)), 'f')
        p = self.host(net, data, rows.tile).to(cards.mesh, line(cards, net.mix.width, rows.tile))
        net.mix.step = lambda x: x                     # begin behind mix
        simulated = 'RAPIDTT_SIMULATED' in os.environ
        if simulated:
            tt, wide = cards.tt, cards.grid.x
            xy = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide)) for i in range(16)]
            letters, flag = everywhere(cards, 64), everywhere(cards, 16)
            mail = push.Mail(letters.buffer_address(), [c.x | c.y << 16 for c in xy], flag, None)
            cards.ahead = SimpleNamespace(mail=mail, waits=False, prompt=False, wake=lambda *_: [])
            self.addCleanup(setattr, cards, 'ahead', None)
        else:
            w = Random(rng)
            w.add('e.up', (NANO.experts*NANO.io, NANO.inner), 'mxfp4')
            w.add('e.down', (NANO.experts*NANO.inner, NANO.io), 'mxfp4')
            self.assertTrue(Ahead(cards, [], experts=Experts(cards, w, 'e', NANO)).mail)
        for i in range(3 if simulated else 64):
            rows.send([Run(0, i, [0])])
            net.recur(p, rows)
        rows.send([Run(0, i+1, [0])])
        outputs = []
        for deep in True, False:
            net.out = m = Matrix(cards, Tiles({'out': (48, 96, 'bfp8')}), Block('out', 'inputs'), deep=deep, loose=True)
            outputs.append(m)
            if not deep:
                step = m.step

                def pushed(x):
                    self.assertEqual((m.pushed.blocks, m.pushed.all), (6, True))
                    if simulated:
                        bring_blocks(cards, letters, flag, m)
                    return step(x)
                m.step = pushed
            with Marks(cards) as marks:
                y = self.read(net.step(p, rows))[:, :1]    # the other rows of the tile are not written by recur
            if deep:
                want = y
                self.assertTrue(np.isfinite(y).all() and y.any())
            else:
                np.testing.assert_array_equal(y.view('<u4'), want.view('<u4'))
            if not simulated:
                print(marks.table({(2, 1): 'first weights', (2, 3): 'waiting for weights', (2, 2): 'unpacked'}))
                measure.program(cards, 'Nano, recur and out, '+('read' if deep else 'brought'), lambda: net.step(p, rows))

        del m.step
        if simulated:
            cards.ahead = None
            for tall in 8, 32, 64:
                a = self.lines(rng.standard_normal((1, tall, s.out), 'f'))
                x = a.to(cards.mesh, line(cards, s.out, tall) if tall <= 32 else tt.DRAM_MEMORY_CONFIG)
                got = [self.read((out.step if tall <= 32 else out.chunk)(x)).view('<u4') for out in outputs]
                np.testing.assert_array_equal(*got)

    def test_programs(self):
        for name, _, run in self.cases():
            measure.step(self.cards, name, run)

    def test_chunk(self):
        """2,048 rows of a prompt, and the chunks that one, two and four cards have."""
        for name, more in (('Qwen4', 4096), ('half of Qwen4', 4096), ('a quarter of Qwen4', 8192), *((name, 0) for name in ('Nano', 'half of Nano', 'a quarter of Nano'))):
            for case, _, run in self.cases((name,), [(rows, [rows]) for rows in (2048, more) if rows]):
                measure.step(self.cards, case, run)

    def test_stages(self):
        for name, _, log, used in self.stages():
            log = log[used]
            self.show(name, log[np.argmin(log[:, 0, :, 0], 1) > 1])         # the others have no run

    def test_stages_of_chunk(self):
        for name, net, log, _ in self.stages(steps=((2048, [2048]),)):
            keepers, finishers, makers = net.chunks.roles()
            self.show(f'{name}: the cores that keep a state', log[keepers])
            if finishers != keepers:
                self.show(f'{name}: those that finish the outputs', log[finishers])
            self.show(f'{name}: those that make the packets', log[makers])

    def show(self, name, log):
        """How far each processor of a core is, us after the kernels began: the median of the cores. The numbers are those of stamp() in the kernels."""
        count = np.argmin(log[..., 0], 2)                                   # stamps of each processor
        when = (log[..., 1]-log[:, :1, :1, 1]+(1 << 31)) % (1 << 32)-(1 << 31)          # a clock begins again after 3 s
        when = (when-np.where(count, when[:, :, 0], 1 << 32).min(1)[:, None, None])/1350
        last = max(w[:c].max(initial=0) for core, some in zip(when, count) for w, c in zip(core, some))
        print(f'### {name}: {len(log)} cores, the last one ends after {last:.2f} us', flush=True)
        for i, processor in enumerate(('rows', 'state', 'unpack', 'pack')):
            print(f'{processor:7s}'+' '.join(f'{log[0, i, k, 0]}:{np.median(when[:, i, k]):.2f}' for k in range(min(count[0, i], 60))), flush=True)

    def stages(self, **cases):
        """(name, net, [cores, processors, 128, what and when], the cores of its last kernel) of a step or a chunk"""
        from rapidtt.nn.launch import Launch
        from rapidtt.nn.rows import everywhere
        table, used = everywhere(self.cards, 5*256), []

        class Stamped(Launch):
            def kernel(self, config, name, cores, args, common, constants, tensors=()):
                used[:] = cores
                super().kernel(config, name, cores, args, [*common, table.buffer_address()], dict(constants, stamps=len(common)+1), tensors)
        with patch('rapidtt.nn.delta.Launch', Stamped), patch('rapidtt.nn.delta_chunk.Launch', Stamped):
            for name, net, run in self.cases(**cases):
                for _ in range(3):
                    run()
                self.cards.tt.synchronize_device(self.cards.mesh)
                yield name, net, self.cards.read(table)[0].reshape(-1, 5, 128, 2)[:, [0, 1, 2, 4]].astype('i8'), used


if __name__ == '__main__':
    unittest.main()
