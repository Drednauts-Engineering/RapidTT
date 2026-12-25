"""What the clock of a card does under load, and why: bin/rapidtt python -m tests.on_cards tests.test_card_clock

It keeps the card busy with one kind of work after the other, and prints how long a program of it takes beside the clock, the power of the whole card, that of
its cores, and the temperature. The work of a program is known, and so is the share of the clocks in which the FPU has something to do."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from tests.on_cards import cards

PHASES = dict(LoFi=1, HiFi2=2, HiFi4=4)
SHOWN = 0, .02, .05, .1, .2, .5, 1, 2, 4, 7


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulated card has no clock')
class Clock(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)

    def products(self, fidelity, cores, deep=8, times=300):
        """A program that only computes. Returns it and the clocks of the FPU of all cores."""
        from rapidtt.nn.launch import Launch
        tt, c, p = self.cards.tt, self.cards, Launch(self.cards)
        if not hasattr(self, 'tiles'):
            memory = [tt.create_sharded_memory_config((32*110, 32*n), tt.CoreGrid(y=c.grid.y, x=c.grid.x), tt.ShardStrategy.HEIGHT,
                                                      orientation=tt.ShardOrientation.ROW_MAJOR) for n in (deep, 8*deep)]
            rng = np.random.default_rng(0)
            self.tiles = [tt.to_memory_config(c.put(rng.standard_normal((1, 1, 32*110, 32*n), 'f'), tt.bfloat16), m) for n, m in zip((deep, 8*deep), memory)]
        for i, x in enumerate(self.tiles):
            p.shard(i, x)
        p.compute('../../tests/measure_burn', range(cores), fidelity=fidelity, fp32=False, times=times, deep=deep)
        return lambda: p.run(*self.tiles), cores*times*deep*8*16*PHASES[fidelity]

    def matrix(self):
        """Products with a matrix in GDDR, by rows of a step and by a chunk of a prompt."""
        from rapidtt.nn.matrix import Matrix
        from rapidtt.nn.weights import Weights, Writer
        from tests.test_nn_matrix import large, put
        c, inputs, outputs = self.cards, 4096, 14080
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            large(writer, np.random.default_rng(0), 'w', inputs, outputs)
            writer.close()
            net = Matrix(c, Weights(Path(folder)/'set'), 'w')
        rng, tiles = np.random.default_rng(1), inputs*outputs//1024
        line = put(c, [rng.standard_normal((8, inputs), 'f')]*c.n)
        chunk = c.put(rng.standard_normal((1, 1, 1024, inputs), 'f'), c.tt.bfloat16)
        return (lambda: net.step(line), tiles*4*4), (lambda: net.chunk(chunk), 32*tiles*16*4)

    def keep(self, name, run, clocks, seconds):
        """Runs it without a gap. Returns [seconds, us of a program, MHz, W of the card, W of its cores, A, degrees] every 10 ms."""
        tt, mesh, rows, events, held = self.cards.tt, self.cards.mesh, [], [], Counter()

        def shown():
            state, = self.sensors.read()
            held[state['held']] += 1
            return [state[k] for k in ('mhz', 'card', 'watt', 'ampere', 'celsius')]
        run()
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        run()
        tt.end_trace_capture(mesh, trace, cq_id=0)
        tt.synchronize_device(mesh)
        time.sleep(1)
        rows.append([0, 0, *shown()])
        start = time.perf_counter()
        tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        each = max(1, round(.01/(time.perf_counter()-start)))
        start = last = time.perf_counter()
        while last-start < seconds:
            for _ in range(each):
                tt.execute_trace(mesh, trace, cq_id=0, blocking=False)
            events.append(tt.record_event(mesh, 0))
            if len(events) > 2:                             # there is always more to do for the card
                tt.event_synchronize(events.pop(0))
                now = time.perf_counter()
                rows.append([now-start, 1e6*(now-last)/each, *shown()])
                last = now
        tt.synchronize_device(mesh)
        tt.release_trace(mesh, trace)
        rows = np.array(rows, float)
        us = np.median(rows[4:9, 1])
        print(f'\n### {name}: {us:.1f} us a program at first, FPU {100*clocks/110/1350/us:.0f} % of the clocks of all cores\n\n'
              '|    s |  speed, % |  MHz | W, card | W, cores |     A |    °C |\n|-----:|----------:|-----:|--------:|---------:|------:|------:|', flush=True)
        for s in SHOWN:
            near = rows[1:][np.abs(rows[1:, 0]-s) <= max(.012, .05*s)] if s else rows[:1]
            if len(near):
                m = near.mean(0)
                print(f'| {s:4} | {100*us/m[1] if s else 0:9.1f} | {m[2]:4.0f} | {m[3]:7.1f} | {m[4]:8.1f} | {m[5]:5.1f} | {m[6]:5.1f} |', flush=True)
        print('What held the clock down: '+', '.join(f'{who or "nothing"} {100*n/held.total():.0f} %' for who, n in held.most_common()), flush=True)
        print('SERIES '+json.dumps([name, np.round(rows[::max(1, len(rows)//300)], 3).tolist()]), flush=True)
        return rows

    def test_loads(self):
        from tools.measure.probe import chips
        from tools.measure.sensors import Sensors
        self.sensors = Sensors([address for _, address in chips(self.cards)])
        line, chunk = self.matrix()
        for name, (run, clocks), seconds in (('8 rows times a matrix in GDDR', line, 5), ('a chunk of 1,024 rows times it', chunk, 8),
                                             ('products in L1, HiFi4, 110 cores', self.products('HiFi4', 110), 8),
                                             ('products in L1, HiFi2, 110 cores', self.products('HiFi2', 110), 5),
                                             ('products in L1, LoFi, 110 cores', self.products('LoFi', 110), 5),
                                             ('products in L1, HiFi4, 55 cores', self.products('HiFi4', 55), 5),
                                             ('8 rows times a matrix in GDDR, again', line, 3)):
            self.keep(name, run, clocks, seconds)


if __name__ == '__main__':
    unittest.main()
