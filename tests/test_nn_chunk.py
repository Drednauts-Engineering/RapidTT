"""Products of many rows (nn/chunk.py) against those of the step, row by row: tools/sim 1 -m unittest tests.test_nn_chunk"""
import dataclasses
import json
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import chunk, dense
from rapidtt.nn.cards import Recording
from rapidtt.nn.chunk import Plan, plan
from rapidtt.nn.matrix import ROOM, Block, Matrix
from tests.on_cards import cards
from tests.test_nn_bench import Power
from tests.test_nn_matrix import Products, get
from tests.test_nn_speed import Random
from tools import measure


EXACT = {f: dense.FIDELITY for f in ('bfp4', 'bfp8', 'bf16')}


class Plans(unittest.TestCase):
    def test_all_columns(self):
        """Every matrix of the models finds room, and its cores have all columns."""
        four, eight, sixteen = (576, 'LoFi'), (1088, 'HiFi2'), (2048, 'HiFi3')
        for rows, inputs, act, *matrices in ((64, 208, 'swiglu', (312, *four)), (64, 156, None, (208, *four)), (64, 208, None, (72, *four)),
                                             (16, 32, None, (208, *four)), (64, 208, 'swiglu', (1248, *four)), (64, 624, None, (208, *four)),
                                             (64, 64, None, (96, *eight), (2, *sixteen)), (64, 96, None, (48, *four), (240, *eight), (4, *sixteen))):
            plans = plan(rows, inputs, tuple(matrices), act, 2048, (11, 10), ROOM)
            self.assertLess(sum(p.cores for p in plans), 110//plans[0].groups)
            for p, (columns, *_) in zip(plans, matrices, strict=True):
                self.assertGreaterEqual(p.cores*p.passes*p.columns, columns)
                self.assertEqual(inputs % p.block, 0)
                self.assertLessEqual(p.rows*p.columns, 8)
                self.assertEqual((p.rows, p.passes, p.block, p.groups), (plans[0].rows, plans[0].passes, plans[0].block, plans[0].groups))


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN'), 'cards')
class Chunks(Products):
    def same(self, net, *how, format='bf16', rows=0, by=None):
        """All rows at once, and 32 at a time as in a step. Every core has two turns. by: another matrix for the steps."""
        inputs, rows = 32*sum(net.runs[0].rows), rows or 128*how[0].rows
        x = self.rows(rows, inputs)
        if format != 'bf16':                            # what is left of it when 16 numbers have one exponent
            groups = x.reshape(-1, 16)
            step = np.ldexp(1, np.frexp(np.abs(groups).max(1, keepdims=True))[1]-7)
            x = (np.clip(np.rint(groups/step), -127, 127)*step).reshape(x.shape).astype('f')
        tt = self.cards.tt
        on_card = self.cards.put(x[None, None], tt.bfloat16 if format == 'bf16' else tt.bfloat8_b)
        y = self.divided(net, on_card, *how) if how else net.chunk(on_card)
        want = [get(self.cards, (by or net).step(self.everywhere(x[at:at+32]))) for at in range(0, rows, 32)]
        for i, got in enumerate(self.cards.read(y)):
            right = np.concatenate([w[i] for w in want])[:, :net.width]             # a line can be wider
            np.testing.assert_array_equal(got.reshape(rows, -1), right, f'card {i}, {how}')

    def divided(self, net, x, *how):
        """how: Plans, but `hold` says for how many passes there is room."""
        inputs = sum(net.runs[0].rows)
        return chunk.product(net, [x], EXACT, how=[dataclasses.replace(q, hold=int(q.hold*(inputs//q.block))) for q in how])

    def test_one_pass(self):
        """8 inputs, 16 or 32 columns of the matrix on 10 cores of each half."""
        n = self.cards.n
        q = Matrix(self.cards, self.weights, [Block('q', 'outputs')])
        columns = q.width//32
        self.same(q, Plan(-(-columns//10), 2 if columns < 41 else 1, 10, 1, 4, 1, 0))
        self.same(q, Plan(-(-columns//10), 1, 10, 1, 8, 1, 0))
        for rows in 256, 96, 32:                        # 3 tiles and 1: the lower half of the cores has a row that is not there
            self.same(q, rows=rows)

    def test_passes(self):
        q = Matrix(self.cards, self.weights, [Block('q', None)])                # 32 columns
        for how in Plan(2, 2, 8, 2, 4, 1, 0), Plan(2, 4, 6, 3, 2, 2, 0), Plan(1, 1, 8, 4, 8, 2, 0):     # the second one has no columns for some cores
            self.same(q, how)
        for how in Plan(2, 2, 8, 2, 2, 1.25, 0), Plan(1, 1, 8, 4, 2, 1.75, 0, 5), Plan(2, 1, 8, 2, 1, 1.5, 0, 6, True):     # a pass goes around the end
            self.same(q, how)
        for how in Plan(2, 3, 8, 2, 4, 2, 0), Plan(1, 3, 8, 4, 8, 1, 0):        # all rows of a half at once, and those of the lower one are 2 and not 3
            self.same(q, how, rows=160)

    def test_groups(self):
        """Three or five groups of cores: the weights go from each to the next one, and the last group has rows that are not there."""
        q = Matrix(self.cards, self.weights, [Block('q', None)])                # 32 columns
        three = Matrix(self.cards, self.weights, [Block(b, None) for b in ('q', 'a', 'one')])
        whole = Matrix(self.cards, self.weights, [Block('q', None)], whole=True)
        for net, rows, *how in ((q, 0, Plan(2, 2, 8, 2, 4, 1, 0, groups=3)), (q, 0, Plan(1, 1, 8, 4, 2, 1.75, 0, 5, groups=5)),
                                (q, 0, Plan(2, 1, 8, 2, 1, 1.5, 0, 6, True, 3)),
                                (q, 160, Plan(1, 3, 32, 1, 8, 1, 0, groups=3)),             # 2 rows and nothing for the last group, and all cores of a group
                                (three, 0, Plan(4, 2, 4, 2, 8, 1, 0, groups=5), Plan(2, 2, 2, 2, 8, 2, 0, groups=5), Plan(1, 2, 1, 2, 8, 1, 0, groups=5)),
                                (whole, 0, Plan(3, 1, 4, 3, 2, 1.5, 0, 6, groups=3))):
            groups, cores = how[0].groups, sum(p.cores for p in how)
            self.cards.grid = self.cards.tt.CoreCoord(self.grid.x, groups*(1+cores//self.grid.x))
            self.same(net, *how, rows=rows, by=q if net is whole else None)

    def test_acts(self):
        for act in 'silu', 'relu2':
            net = Matrix(self.cards, self.weights, [Block('q', None)], act)
            for how in Plan(4, 2, 8, 1, 4, 1, 0), Plan(4, 1, 8, 1, 4, 1, 0, 3, True):
                self.same(net, how)
        for deep in False, True:                        # 24 pairs of columns
            net = Matrix(self.cards, self.weights, [Block('gate', None), Block('other', None)], 'swiglu', deep=deep)
            for how in Plan(6, 1, 8, 1, 16, 1, 0), Plan(4, 2, 6, 2, 8, 1, 0), Plan(4, 1, 6, 2, 8, 1, 0, 3, True), Plan(2, 2, 6, 4, 16, 2, 0, 3, True):
                self.same(net, how)

    def test_formats(self):
        """BFP8 for the weights, and for x. And matrices in three formats side by side, with cores for each."""
        a = Matrix(self.cards, self.weights, [Block('a', None)])                # 7 columns
        self.same(a, Plan(1, 4, 7, 1, 8, 1, 0))
        self.same(a, Plan(2, 2, 4, 1, 4, 1, 0), format='bfp8')
        three = Matrix(self.cards, self.weights, [Block(b, None) for b in ('q', 'a', 'one')])
        self.same(three, Plan(4, 2, 4, 2, 8, 1, 0), Plan(2, 2, 2, 2, 8, 2, 0), Plan(1, 2, 1, 2, 8, 1, 0))
        self.same(three, rows=256)

    def test_whole(self):
        """Matrices that are only for chunks: in the memory, and in L1, column after column."""
        blocks = lambda *names: [Block(name, None) for name in names]
        q, plain = [Matrix(self.cards, self.weights, blocks('q'), whole=whole) for whole in (True, False)]
        for how in Plan(4, 2, 8, 1, 4, 1, 0), Plan(3, 1, 4, 3, 8, 2, 0), Plan(1, 3, 8, 4, 8, 1, 0), Plan(2, 2, 8, 2, 4, 2, 0), Plan(3, 1, 4, 3, 2, 1.5, 0, 6):
            self.same(q, how, by=plain)
        self.same(q, rows=160, by=plain)
        three = [Matrix(self.cards, self.weights, blocks('q', 'one'), whole=whole) for whole in (True, False)]
        self.same(three[0], rows=96, by=three[1])
        pairs, plain = [Matrix(self.cards, self.weights, blocks('gate', 'other'), 'swiglu', whole=whole) for whole in (True, False)]
        for how in Plan(4, 2, 6, 2, 8, 1, 0), Plan(6, 1, 8, 1, 16, 1, 0):
            self.same(pairs, how, by=plain)

    def test_phases(self):
        """x in BFP8 lacks the bit that the third phase of the FPU is for: without it the numbers are those of the step, for weights in all formats."""
        for name in 'q', 'a', 'one':
            self.same(Matrix(self.cards, self.weights, [Block(name, None)]), format='bfp8', rows=256)

    def test_parts(self):
        """The inputs divided over the cards. Every card has all of them, or its own."""
        net, x, n = Matrix(self.cards, self.weights, Block('gate', 'inputs')), self.rows(128, 512), self.cards.n
        want = [get(self.cards, net.step(self.everywhere(x[at:at+32]))) for at in range(0, 128, 32)]
        for split in (None, 3) if n > 1 else (None,):
            on_card = self.cards.put(x[None, None], self.cards.tt.bfloat16, split)
            for i, got in enumerate(self.cards.read(net.chunk(on_card))):
                np.testing.assert_array_equal(got.reshape(128, -1), np.concatenate([w[i] for w in want]))

    def test_two_inputs(self):
        """Two matrices, one below the other, in one tensor."""
        net, tt, x, z = Matrix(self.cards, self.weights, [[Block('q', None)], [Block('below', None)]]), self.cards.tt, self.rows(128, 256), self.rows(128, 512)
        y = net.chunk(*(self.cards.put(a[None, None], tt.bfloat16) for a in (x, z)))
        want = [get(self.cards, net.step(self.everywhere(x[at:at+32]), self.everywhere(z[at:at+32]))) for at in range(0, 128, 32)]
        for i, got in enumerate(self.cards.read(y)):
            np.testing.assert_array_equal(got.reshape(128, -1), np.concatenate([w[i] for w in want]))

    def test_traced(self):
        """Again and again: the flags begin at 0 each time."""
        net = Matrix(self.cards, self.weights, [Block('q', None)])
        x = self.cards.put(self.rows(128, 256)[None, None], self.cards.tt.bfloat16)
        ys = [self.divided(net, x, Plan(2, 2, 8, 2, 4, 1, 0)) for _ in range(3)]
        first, *others = [self.cards.read(y) for y in ys]
        for other in others:
            np.testing.assert_array_equal(other, first)


GLIMMER = {                         # name: inputs, columns of outputs in tiles, act. All of it, as on one card
    'gate up': (208, 624, 'swiglu'), 'down': (624, 208, None), 'q k v gate': (208, 273, None), 'out': (128, 208, None)}
# Products that take the most time in the largest chunk of a model, for one of its cards, as its engine has them (12-24, tests/test_nn_whole.py): rows, inputs,
# outputs and format of the matrices, act, fidelity, deep, x in BF16, and how often
PRODUCTS = {
    'Qwen4, 1 card': [(4096, 64, [(384, 'bfp8'), (4, 'bf16')], None, 'HiFi2', False, False, 30), (4096, 128, [(64, 'bfp8')], None, 'HiFi2', True, False, 30),
                      (4096, 128, [(64, 'bfp8')], None, 'HiFi2', True, True, 10), (4096, 64, [(288, 'bfp8'), (21, 'bf16')], None, 'HiFi2', False, False, 10)],
    'Qwen4, 4 cards': [(8192, 64, [(96, 'bfp8'), (2, 'bf16')], None, 'HiFi2', False, False, 30), (2048, 128, [(64, 'bfp8')], None, 'HiFi2', True, False, 30),
                       (2048, 128, [(64, 'bfp8')], None, 'HiFi2', True, True, 10), (2048, 64, [(256, 'bfp8'), (16, 'bf16')], None, 'HiFi2', False, False, 10),
                       (8192, 64, [(32, 'bfp8'), (4, 'bf16')], None, 'HiFi2', False, False, 11)],
    'Nano, 2 cards': [(2048, 96, [(288, 'bfp8'), (6, 'bf16')], None, 'HiFi2', False, False, 32), (2048, 76, [(96, 'bfp8')], None, 'HiFi2', True, False, 28),
                      (2048, 96, [(64, 'bfp8')], 'relu2', 'HiFi2', False, False, 28), (2048, 24, [(96, 'bfp8')], None, 'HiFi2', True, True, 32),
                      (1024, 96, [(24, 'bfp8')], None, 'HiFi2', False, True, 28)],
    'Flash, 4 cards': [(2048, 176, [(240, 'bfp8'), (6, 'bf16')], None, 'HiFi2', False, False, 40), (2048, 68, [(176, 'bfp8')], None, 'HiFi2', True, False, 36),
                       (2048, 176, [(56, 'bfp8')], 'relu2', 'HiFi2', False, False, 36), (2048, 20, [(176, 'bfp8')], None, 'HiFi2', True, True, 40),
                       (512, 176, [(256, 'bfp8'), (33, 'bf16')], None, 'HiFi2', False, True, 12), (512, 256, [(176, 'bfp8')], None, 'HiFi2', True, False, 12)],
    'Glimmer, 1 card': [(1920, inputs, [(outputs, 'bfp4')], act, 'LoFi', False, False, 51) for inputs, outputs, act in GLIMMER.values()],
    'Glimmer, 4 cards': [(2048, inputs, [(outputs, 'bfp4')], act, 'LoFi', deep, False, 51)
                         for inputs, outputs, act, deep in ((208, 156, 'swiglu', True), (156, 208, None, True), (208, 72, None, False), (32, 208, None, True))],
    # with cards.wired: each card has all matrices and a quarter of the rows
    'Glimmer, 4 cards, whole matrices': [(512, inputs, [(outputs, 'bfp4')], act, 'LoFi', 'whole', False, 51) for inputs, outputs, act in GLIMMER.values()]}


@unittest.skipUnless(os.environ.get('RAPIDTT_TTNN') and 'RAPIDTT_SIMULATED' not in os.environ, 'times of cards')
class Speed(unittest.TestCase):
    def timed(self, run):
        """us of one of many runs behind each other, from a trace: what many take longer than one."""
        for _ in range(2):
            run()
        recording, took = Recording(self.cards, lambda: [run() for _ in range(4)]), []
        for n in (1, 5)*3:
            self.cards.tt.synchronize_device(self.cards.mesh)
            start = time.monotonic()
            for _ in range(n):
                recording.run()
            self.cards.tt.synchronize_device(self.cards.mesh)
            took.append(1e6*(time.monotonic()-start))
        recording.close()
        return np.median(np.diff(took)[::2])/16

    def test_ways(self):
        """The products of the models as they are planned, and the best plans of other forms, which give the same bits. At least: the FPU on all cores all the
        time. The lines with WAYS have what the constants of nn/chunk.py were fitted to: the arguments of ways(), a way, and how long it takes."""
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        for which, products in PRODUCTS.items():
            total, least = 0, 0
            for rows, inputs, some, act, fidelity, deep, exact, many in products:
                pair = 2 if act == 'swiglu' else 1
                names = {f'm{i}{k}': (inputs, outputs, f) for i, (outputs, f) in enumerate(some) for k in range(pair)}
                net = Matrix(c, Random(names), [Block(n, None) for n in names], act, deep=deep is True, whole=deep == 'whole', loose=True, chunks='bfp8')
                x = c.put(np.random.default_rng(1).standard_normal((1, 1, rows, 32*inputs), 'f'), c.tt.bfloat16 if exact else c.tt.bfloat8_b)
                asked, fidelities = [], {f: fidelity for _, f in some}
                with patch.object(chunk, 'plan', lambda *args: asked.append(args) or plan(*args)):
                    chunk.product(net, [x], fidelities, 'bfp8', ROOM)
                best = {}
                for way in sorted(chunk.ways(*asked[0]), key=lambda way: way[0].clocks):
                    best.setdefault((way[0].groups, way[0].split, way[0].rows, *(q.columns for q in way)), way)
                took, first = [], None
                for way in list(best.values())[:4]:
                    y = c.read(chunk.product(net, [x], fidelities, 'bfp8', ROOM, how=way))[0]
                    first = y if first is None else first
                    np.testing.assert_array_equal(y, first, str(way))
                    took.append(self.timed(lambda: chunk.product(net, [x], fidelities, 'bfp8', ROOM, how=way)))
                floor = -(-rows//32)*inputs*sum(n for n, _ in some)*pair*16*chunk.PHASES[fidelity]/110/1350
                for way, t in zip(best.values(), took):
                    q = way[0]
                    print(f'{which}, {rows} x {inputs} -> {some} {act or ""}: {q.groups} groups, {q.rows} x {[q.columns for q in way]}'
                          f'{" in halves" if q.split else ""}, {q.passes} passes, pieces of {q.block}, '
                          f'{q.slots} of them: {t:5.0f} us, {t/floor:4.2f} times the least (planned {q.clocks/1350:.0f})', flush=True)
                    print('WAYS', json.dumps((asked[0], [dataclasses.astuple(q) for q in way], round(float(t), 1))), flush=True)
                total, least = total+many*took[0], least+many*floor
                del net, x
            print(f'{which}: {total/1e3:.1f} ms for all of these, {total/least:.2f} times the least', flush=True)

    def test_waits(self):
        """What the cores of two of these wait for: python3 -B -m tools.measure --cards 1 --test tests.test_nn_chunk.Speed.test_waits"""
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        for name in 'gate up', 'down':
            inputs, outputs, act = GLIMMER[name]
            names = ['gate', 'up'] if act else ['one']
            net = Matrix(c, Random({n: (inputs, outputs, 'bfp4') for n in names}), [Block(n, None) for n in names], act, loose=True, chunks='bfp8')
            x = c.put(np.random.default_rng(1).standard_normal((1, 1, 1920, 32*inputs), 'f'), c.tt.bfloat8_b)
            needs = measure.product(1920, 32*inputs, 32*outputs*len(names), 'bfp4', 'LoFi')
            measure.program(c, f'{name}, 1,920 rows', lambda: net.chunk(x), times=48, warm=4, **needs)
            del net, x

    def test_sustained(self):
        """Four seconds of the largest product without a gap: the clock goes down until the card takes 300 W (tools/measure/telemetry.py)."""
        self.cards = c = cards(trace_bytes=64 << 20)
        self.addCleanup(c.close)
        tt, rows, (inputs, outputs, act) = c.tt, 60, GLIMMER['gate up']
        sensors = Power(c)
        self.addCleanup(sensors.close)
        net = Matrix(c, Random({n: (inputs, outputs, 'bfp4') for n in ('gate', 'up')}), [Block('gate', None), Block('up', None)], act)
        xs = {f: c.put(np.random.default_rng(1).standard_normal((1, 1, 32*rows, 32*inputs), 'f'), t) for f, t in (('bf16', tt.bfloat16), ('bfp8', tt.bfloat8_b))}
        for fidelity, f in ('LoFi', 'bfp8'), ('HiFi2', 'bfp8'), ('HiFi3', 'bf16'):
            what = f'{fidelity}, x in {f}'

            def run():
                return chunk.product(net, [xs[f]], dict(bfp4=fidelity))
            run()
            recording, seen, events = Recording(c, run), [], []
            tt.synchronize_device(c.mesh)
            time.sleep(1.5)                             # the card is cool again
            start = last = time.monotonic()
            while last-start < 4:
                for _ in range(4):
                    recording.run()
                events.append(tt.record_event(c.mesh, 0))
                if len(events) > 2:
                    tt.event_synchronize(events.pop(0))
                    now = time.monotonic()
                    seen.append((now-start, 1e6*(now-last)/4, *sensors.read()[0].values()))
                    last = now
            tt.synchronize_device(c.mesh)
            recording.close()
            seen, products = np.array(seen), rows*inputs*outputs*2
            for name, some in ('at first', seen[1:4]), ('after 2.5 s', seen[seen[:, 0] > 2.5]):
                us, mhz, watt, ampere, celsius, card, _ = np.median(some[:, 1:], 0)
                print(f'    {what:34s} {name:12s} {us:6.0f} us, {products/us/1e3:4.2f} billion products a second, {mhz:5.0f} MHz, cores {ampere:3.0f} A, {watt:3.0f} W, '
                      f'card {card:3.0f} W, {celsius:2.0f} degrees')


for name in [n for n in dir(Products) if n.startswith('test_') and n not in vars(Chunks)]:
    setattr(Chunks, name, None)                         # they are those of test_nn_matrix.py
del Products

if __name__ == '__main__':
    unittest.main()
