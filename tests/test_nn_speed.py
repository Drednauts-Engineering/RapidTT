"""How long the parts of nn/ take on cards, next to what they need at least: bin/rapidtt python -m tests.on_cards tests.test_nn_speed.
Each program runs 50 times in a trace. In the simulator it only shows that they run."""
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import dense
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.head import Head
from rapidtt.nn.launch import Launch, Marks
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.rows import everywhere, line
from rapidtt.nn.weights import TILE_BYTES, Part, pack
from tests.on_cards import cards
from tools import measure

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
GDDR = 512e3                        # bytes in a us


class Random:
    """In place of a set of weights. shapes: {name: (tiles of inputs, tiles of outputs, format)}. The inputs are never divided."""
    def __init__(self, shapes):
        self.shapes = shapes

    def format(self, name):
        return self.shapes[name][2]

    def shape(self, name):
        return tuple(32*n for n in self.shapes[name][:2])

    def part(self, name, split=None, i=0, n=1):
        down, across, format = self.shapes[name]
        if split == 'outputs':
            across = -(-across//n)
        some = pack(np.random.default_rng(0).standard_normal((32*8, 32*13), 'f')/16, format)
        return Part((32*down, 32*across), np.resize(some, (down*across, TILE_BYTES[format])).reshape(-1))


def of(inputs, format, **outputs):
    return {name: (inputs, n, format) for name, n in outputs.items()}


# What one card computes. name: (matrices beside each other, activation)
CASES = {
    'Glimmer q k v gate, 4 cards': (of(208, 'bfp4', q=32, k=4, v=4, gate=32), None),
    'Glimmer gate up, 4 cards': (of(208, 'bfp4', gate=156, up=156), 'swiglu'),
    'Glimmer out, 4 cards': (of(32, 'bfp4', out=208), None),
    'Glimmer down, 4 cards': (of(156, 'bfp4', down=208), None),
    'Glimmer q k v gate, 1 card': (of(208, 'bfp4', q=128, k=8, v=8, gate=128), None),
    'Glimmer gate up, 1 card': (of(208, 'bfp4', gate=624, up=624), 'swiglu'),
    'Glimmer head, 4 cards': (of(208, 'bfp4', head=1579), None),
    'Qwen4 in, 4 cards': (of(64, 'bfp8', q=16, k=16, v=32, z=32) | of(64, 'bf16', a=1, b=1), None),
    'Qwen4 out, 4 cards': (of(32, 'bfp8', out=64), None),
    'Qwen4 in, 1 card': (of(64, 'bfp8', q=64, k=64, v=128, z=128) | of(64, 'bf16', a=1, b=1), None),
    'Qwen4 out, 1 card': (of(128, 'bfp8', out=64), None),
    'Nano in, 2 cards': (of(96, 'bfp8', q=48, k=144, v=72, z=24) | of(96, 'bf16', a=1, b=3), None),
    'Nano out, 2 cards': (of(24, 'bfp8', out=96), None),
}


class Products(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)

    def timed(self, run, many=50):
        """us of one of many runs in a trace."""
        tt, mesh, many = self.cards.tt, self.cards.mesh, 2 if SIMULATED else many
        del_me = run()
        del del_me
        tid = tt.begin_trace_capture(mesh, cq_id=0)
        for _ in range(many):
            run()
        tt.end_trace_capture(mesh, tid, cq_id=0)
        times = []
        for _ in range(1 if SIMULATED else 5):
            start = time.monotonic()
            tt.execute_trace(mesh, tid, cq_id=0, blocking=True)
            times.append(time.monotonic()-start)
        tt.release_trace(mesh, tid)
        return 1e6*np.median(times)/many

    def test_products(self):
        tt, names = self.cards.tt, os.environ.get('CASES', '').split(',')
        for name, (shapes, act) in CASES.items():
            if SIMULATED and name not in ('Qwen4 out, 4 cards', 'Qwen4 in, 4 cards'):
                continue
            net = Matrix(self.cards, Random(shapes), [Block(n, None) for n in shapes], act)
            inputs = next(iter(shapes.values()))[0]
            for rows in 8, 32:
                x = tt.Tensor(np.ones((1, 1, rows, 32*inputs), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
                x = x.to(self.cards.mesh, line(self.cards, 32*inputs, rows))
                t = self.timed(lambda: net.step(x))
                read = sum(a*b*TILE_BYTES[f] for a, b, f in shapes.values())
                print(f'{name}, {rows} rows: {read/1e6:5.1f} MB, at least {read/GDDR:5.1f} us, takes {t:6.1f} us = {read/t/1e3:3.0f} GB/s, '
                      f'over the floor {t-read/GDDR:5.1f} us')
            del net

    def test_rates(self):
        """The clock with which the cores ask for their weights (nn/dense.py: RATE), and how many blocks are on their way."""
        tt = self.cards.tt
        for name in ('Qwen4 out, 4 cards',) if SIMULATED else ('Qwen4 in, 4 cards', 'Glimmer down, 4 cards', 'Glimmer gate up, 4 cards',
                                                               'Glimmer head, 4 cards'):
            shapes, act = CASES[name]
            net, inputs = Matrix(self.cards, Random(shapes), [Block(n, None) for n in shapes], act), next(iter(shapes.values()))[0]
            x = tt.Tensor(np.ones((1, 1, 8, 32*inputs), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((8, 32)))
            x = x.to(self.cards.mesh, line(self.cards, 32*inputs, 8))
            for ahead, slots in ((2, 4),):
                times = []
                for rate in 345, 365, 400, 450, 500, 1e6:
                    with patch.multiple(dense, RATE=rate, AHEAD=ahead, SLOTS=slots):
                        times.append(f'{rate:4.0f}: {self.timed(lambda: net.step(x)):6.2f}')
                print(f'{name}, {ahead} of {slots} blocks ahead, us at a rate of', ', '.join(times))

    def test_clock(self):
        """Whether the cores go on at the same clock when they have work for some seconds."""
        tt, mesh = self.cards.tt, self.cards.mesh
        table, probe = everywhere(self.cards, 16), Launch(self.cards)
        probe.move('nn_bench', range(1), common=[table.buffer_address()], kind=5, rounds=1)

        def clock():
            probe.run(table, table)
            return time.monotonic(), int(self.cards.read(table)[0][0, 0])
        clock()
        for name, rows, seconds in (('Qwen4 out, 4 cards', 8, 0),) if SIMULATED else (('Glimmer gate up, 4 cards', 8, 6),
                                                                                      ('Glimmer gate up, 4 cards', 2048, 6)):
            shapes, act = CASES[name]
            net, inputs = Matrix(self.cards, Random(shapes), [Block(n, None) for n in shapes], act), next(iter(shapes.values()))[0]
            ones, run = np.ones((1, 1, rows, 32*inputs), 'f'), net.chunk if rows > 32 else net.step
            if rows > 32:
                x = self.cards.put(ones, tt.bfloat16)
            else:
                x = tt.Tensor(ones, tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32))).to(mesh, line(self.cards, 32*inputs, rows))
            many = 2 if SIMULATED else 200 if rows <= 32 else 10
            run(x)
            tid = tt.begin_trace_capture(mesh, cq_id=0)
            for _ in range(many):
                run(x)
            tt.end_trace_capture(mesh, tid, cq_id=0)
            seen, begun, (then, ticks) = [], time.monotonic(), clock()
            while time.monotonic()-begun < seconds or not seen:
                start, times = time.monotonic(), 0
                while time.monotonic()-start < .5 and (times == 0 or not SIMULATED):
                    tt.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    times += 1
                took, (now, ticks_now) = time.monotonic()-start, clock()
                seen.append(f'{((ticks_now-ticks) % 2**32)/(now-then)/1e6:.0f} MHz {1e6*took/times/many:.1f} us')
                then, ticks = now, ticks_now
            tt.release_trace(mesh, tid)
            print(f'{name}, {rows} rows, every half second: {", ".join(seen)}')

    def test_ahead(self):
        """A layer of Glimmer of which the memory brings all but the first product (nn/ahead.py), or `out` and `down`, and as the cores read them. The
        attention, the sums and the residual are cores that wait as long as those took on cards."""
        tt, mesh, table, layers = self.cards.tt, self.cards.mesh, everywhere(self.cards, 16), 2 if SIMULATED else 20

        def wait(us):
            p = Launch(self.cards)
            p.move('nn_bench', range(1), common=[int(1350*us)], kind=6, rounds=1)
            p.run(table, table)
        for name, out, down, qkvg, pairs, attention, between in (('4 cards', 32, 156, 72, 156, 19.3, 13.), ('2 cards', 64, 312, 136, 312, 19.3, 11.7),
                                                                 ('1 card', 128, 624, 272, 624, 19.3, 6.7))[:1 if SIMULATED else 3]:
            shapes = dict(qkvg=(208, qkvg, 'bfp4'), gate=(208, pairs, 'bfp4'), up=(208, pairs, 'bfp4'), out=(out, 208, 'bfp4'),
                          down=(down, 208, 'bfp4'))

            def nets(deep):
                return {n: Matrix(self.cards, Random(shapes), [Block(b, None) for b in n.split()], act, deep=deep and n != 'qkvg')
                        for n, act in (('qkvg', None), ('gate up', 'swiglu'), ('out', None), ('down', None))}
            lines, read = {}, sum(a*b*576 for a, b, _ in shapes.values())
            for n in 'qkvg', 'gate up', 'out', 'down':
                wide = 32*shapes[n.split()[0]][0]
                ones = tt.Tensor(np.ones((1, 1, 8, wide), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((8, 32)))
                lines[n] = ones.to(mesh, line(self.cards, wide, 8))

            def timed(net, ring, what):
                def step():
                    if ring:
                        ring.begin()
                    for _ in range(layers):
                        net['qkvg'].step(lines['qkvg'])
                        wait(attention)
                        net['out'].step(lines['out'])
                        wait(between)
                        net['gate up'].step(lines['gate up'])
                        net['down'].step(lines['down'])
                        wait(between)
                    net['qkvg'].step(lines['qkvg'])                 # in place of the head
                step()
                recording = Recording(self.cards, step)
                if what:
                    measure.step(self.cards, f'{name}, {what}', recording.run, times=8, warm=2)
                times = []
                for _ in range(1 if SIMULATED else 9):
                    start = time.monotonic()
                    recording.run(blocking=True)
                    times.append(1e6*(time.monotonic()-start)/layers)
                recording.close()
                return np.median(times)
            net = nets(False)
            now = timed(net, None, 'as the cores read them')
            print(f'Glimmer, {name}, 8 rows: {read/1e6:.1f} MB in a layer, {read/480e3:.0f} us at 480 GB/s. Now {now:.1f} us')
            del net
            net = nets(True)
            print(f'    all rows of a core in one bank: {timed(net, None, ""):.1f} us')
            # us from each to the next product that reads its weights itself
            down_us = down*208*576/480e3
            two, three = dict(out=between, down=between), dict(out=2*between+down_us*3, down=between) | {'gate up': down_us+between}
            for kb, gaps in (256, two), (256, three), (512, three), (256, dict.fromkeys(three, 1000)):
                ring = Ahead(self.cards, [(net[n], gaps[n]) for _ in range(layers) for n in ('out', 'gate up', 'down') if n in gaps], room=kb << 10)
                if not self.cards.ahead:
                    break
                took = timed(net, ring, 'brought by the memory' if (kb, gaps) == (256, three) else '')
                print(f'    {", ".join(gaps)} brought into a ring of {ring.size >> 10} KB: {took:.1f} us ({100*(took/now-1):+.0f} %)')
                ring.close()
                self.cards.ahead = None
                for m in ring.matrices:
                    m.ring = None
                del ring
            del net, lines

    def test_ring(self):
        """How large the ring should be, and what the products tell the memory: a layer of Glimmer on four cards, with as many us of attention, and of
        sums and norms behind each half, as a step has taken with so many rows."""
        tt, mesh, table, layers = self.cards.tt, self.cards.mesh, everywhere(self.cards, 16), 2 if SIMULATED else 20

        def wait(us):
            p = Launch(self.cards)
            p.move('nn_bench', range(1), common=[int(1350*us)], kind=6, rounds=1)
            p.run(table, table)
        shapes = dict(qkvg=(208, 72, 'bfp4'), gate=(208, 156, 'bfp4'), up=(208, 156, 'bfp4'), out=(32, 208, 'bfp4'), down=(156, 208, 'bfp4'))
        net = {n: Matrix(self.cards, Random(shapes), [Block(b, None) for b in n.split()], act, deep=n != 'qkvg')
               for n, act in (('qkvg', None), ('gate up', 'swiglu'), ('out', None), ('down', None))}
        for name, tall, attention, first, second in ('1 x 1', 8, 18.5, 11.6, 10.4), ('8 x 1', 8, 48.1, 12.7, 12.), ('8 x 4', 32, 54.4, 21.5, 20.2):
            lines = {}
            for n in 'qkvg', 'gate up', 'out', 'down':
                wide = 32*shapes[n.split()[0]][0]
                ones = tt.Tensor(np.ones((1, 1, tall, wide), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((tall, 32)))
                lines[n] = ones.to(mesh, line(self.cards, wide, tall))

            def step(ring):
                ring.begin()
                for _ in range(layers):
                    net['qkvg'].step(lines['qkvg'])
                    wait(attention)
                    net['out'].step(lines['out'])
                    wait(first)
                    net['gate up'].step(lines['gate up'])
                    net['down'].step(lines['down'])
                    wait(second)
                net['qkvg'].step(lines['qkvg'])                     # in place of the head
            for kb, out, up, down in (256, 130, 60, 20), (384, 130, 60, 20), (512, 130, 60, 20), (512, 130, 60, 13), (512, 1000, 1000, 1000):
                ring = Ahead(self.cards, [(net[n], us) for _ in range(layers) for n, us in (('out', out), ('gate up', up), ('down', down))], room=kb << 10)
                if not self.cards.ahead:
                    return
                step(ring)
                recording = Recording(self.cards, lambda: step(ring))
                if (kb, down) == (512, 20):
                    measure.step(self.cards, f'{name} rows, a ring of {ring.size >> 10} KB', recording.run, times=8, warm=2)
                times = []
                for _ in range(9):
                    start = time.monotonic()
                    recording.run(blocking=True)
                    times.append(1e6*(time.monotonic()-start)/layers)
                recording.close()
                print(f'{name} rows, a ring of {ring.size >> 10} KB, {out}, {up} and {down} us: {np.median(times):.1f} us a layer', flush=True)
                ring.close()
                self.cards.ahead = None
                for m in ring.matrices:
                    m.ring = None
                del ring

    def test_marks(self):
        """Where the time of a product goes."""
        tt = self.cards.tt
        names = {(0, 0): 'started, NoC 0', (1, 0): 'started, NoC 1', (0, 4): 'root: the first piece of the input, NoC 0',
                 (1, 4): 'root: the first piece, NoC 1', (0, 5): 'root: the last one is sent, NoC 0', (1, 5): 'root: the last one is sent, NoC 1',
                 (0, 2): 'the first piece, NoC 0', (1, 2): 'the first piece, NoC 1', (0, 3): 'the last piece, NoC 0', (1, 3): 'the last piece, NoC 1', (0, 6): 'first weights, NoC 0',
                 (1, 6): 'first weights, NoC 1', (2, 0): 'compute started', (2, 1): 'compute has input and weights', (0, 7): 'last weights, NoC 0',
                 (1, 7): 'last weights, NoC 1', (0, 8): 'done, NoC 0', (1, 8): 'done, NoC 1', (4, 2): 'last tile is packed'}
        for name in ('Qwen4 out, 4 cards',) if SIMULATED else ('Qwen4 out, 4 cards', 'Qwen4 in, 4 cards', 'Glimmer out, 4 cards', 'Glimmer gate up, 4 cards'):
            shapes, act = CASES[name]
            net, inputs = Matrix(self.cards, Random(shapes), [Block(n, None) for n in shapes], act), next(iter(shapes.values()))[0]
            x = tt.Tensor(np.ones((1, 1, 8, 32*inputs), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((8, 32)))
            x = x.to(self.cards.mesh, line(self.cards, 32*inputs, 8))
            with Marks(self.cards) as marks:
                for _ in range(3):
                    net.step(x)
                print(f'{name}, 8 rows: us from the start of a core, the first core, the median, the last one')
                print(marks.table(names))

    def test_heads(self):
        """The choice of words, next to the product that leaves the logits in a line. As many words as Glimmer has, and a quarter."""
        tt, mesh = self.cards.tt, self.cards.mesh
        names = {(1, 7): 'last weights', (0, 9): 'the best of the core, NoC 0', (1, 9): 'the best of the core, NoC 1',
                 (0, 10): 'sent to the cores of the rows', (0, 11): 'core of a row: all have sent', (0, 12): 'the word is chosen',
                 (0, 8): 'done'}
        for tiles in (99,) if SIMULATED else (1579, 6314):
            head = Head(self.cards, Random(of(208, 'bfp4', head=tiles)), 'head')
            for rows in 8, 32:
                x = tt.Tensor(np.ones((1, 1, rows, 32*208), 'f'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
                x = x.to(mesh, line(self.cards, 32*208, rows))

                def all_of_them():
                    head.step(x)
                    head.pick(x)
                    head.top(x, 16)
                all_of_them()
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                all_of_them()
                tt.end_trace_capture(mesh, trace, cq_id=0)
                measure.step(self.cards, f'{tiles} tiles of words, {rows} rows: the logits, the best word, the best 16',
                             lambda: tt.execute_trace(mesh, trace, cq_id=0, blocking=False), 200)
                tt.release_trace(mesh, trace)
                for name, run in dict(pick=lambda: head.pick(x), top=lambda: head.top(x, 16)).items():
                    with Marks(self.cards) as marks:
                        for _ in range(3):
                            run()
                        print(f'{tiles} tiles of words, {rows} rows, {name}: us from the start of a core, the first, the median, the last')
                        print(marks.table(names))
            del head

    def test_chunks(self):
        """At least: the products of tiles, with each phase of the FPU of every core in 16 clocks. A loose one has fewer phases."""
        for name, (shapes, act) in CASES.items():
            if SIMULATED and name != 'Qwen4 in, 4 cards' or 'head' in name:             # it reads only the last row of a chunk
                continue
            inputs = next(iter(shapes.values()))[0]
            for loose in False, True:
                net = Matrix(self.cards, Random(shapes), [Block(n, None) for n in shapes], act, loose=loose)
                products = sum(inputs*n*(3 if not loose else 1 if f == 'bfp4' else 2) for _, n, f in shapes.values())
                for rows in (64,) if SIMULATED else (2048, 1920):           # 1,920 are 30 tiles for each half of the cores, 2,048 are 32
                    x = self.cards.put(np.ones((1, 1, rows, 32*inputs), 'f'), self.cards.tt.bfloat8_b)
                    floor, t = rows//32*products*16/110/1350, self.timed(lambda: net.chunk(x), 2)
                    print(f'{name}{", loose" if loose else ""}, {rows} rows: at least {floor/1e3:5.2f} ms, chunk() takes {t/1e3:5.2f} ms = '
                          f'{t/floor:.2f} times that, {1e3*t/rows:4.0f} ns for a row')
                    del x
                del net


if __name__ == '__main__':
    unittest.main()
