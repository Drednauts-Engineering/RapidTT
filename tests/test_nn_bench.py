"""How fast the parts of a card are: bin/rapidtt python -m tests.on_cards tests.test_nn_bench. It prints a table and asserts only that the data are right.
In the simulator (tools/sim 1) the times mean nothing."""
import os
import time
import unittest

import numpy as np

from rapidtt.nn.launch import Launch
from rapidtt.nn.rows import everywhere
from rapidtt.nn.weights import pack, unpack
from tests.on_cards import cards

CLOCK = 1350                        # per us
SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
ROUNDS = 2 if SIMULATED else 12


class Power:
    """MHz, W and A of the cores and the degrees of the first card of this host, and the W of all of it: these hold its clock down
    (tools/measure/telemetry.py)."""
    def __init__(self, cards):
        from pathlib import Path
        from tools.measure.probe import chips
        from tools.measure.sensors import Sensors
        from tools.measure.telemetry import Telemetry
        address = chips(cards)[0][1]
        number = next((Path('/sys/bus/pci/devices')/address/'tenstorrent').iterdir()).name.rpartition('!')[2]
        self.sensors = Sensors([address])
        self.firmware = Telemetry(Path(cards.tt.__file__).resolve().parent/'build/lib/libtt-umd.so.0', number).__enter__()

    def close(self):
        self.firmware.__exit__()

    def read(self):
        said = self.firmware.read()
        return [dict(self.sensors.read()[0], card=said['card'], held=bool(said['held']))]


class Bench(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=64 << 20)
        self.addCleanup(self.cards.close)
        self.table = everywhere(self.cards, 128)

    def results(self):
        """What the cores of the first card have left in the table."""
        return self.cards.read(self.table)[0]

    def launch(self):
        p = Launch(self.cards)
        for _ in range(3):
            p.semaphore()
        return p

    def test_cast(self):
        """From one core to a rectangle, on each NoC and on both at once."""
        everything = [(0, 0, 109, 1), (0, 0, 54, 1), (57, 0, 54, 0)]          # root, first, last, and if the root is one of them
        sizes = [(0, 64), (4096, 4096), (32768, 8192), (81920, 8192), (81920, 16384), (81920, 4096), (81920, 1024), (106496, 8192)]
        for root, first, last, inside in everything[:1] if SIMULATED else everything:
            for nocs in (0,), (1,), (0, 1):
                for size, packet in sizes[:4] if SIMULATED else sizes:
                    if len(nocs) == 2 and size % (2*packet):
                        continue
                    p = self.launch()
                    for noc in nocs:
                        p.buffer(noc, p.all, 'uint32', 1, page=max(size, 128)//len(nocs))
                    if len(nocs) == 2:                      # each has flags of its own
                        for _ in range(3):
                            p.semaphore()
                    for noc in nocs:
                        p.move('nn_bench', {root, *range(first, last+1)}, noc,
                               common=[root, first, last, size//len(nocs), packet, self.table.buffer_address()], kind=0, rounds=ROUNDS, cb=noc,
                               inside=inside, at=64*noc, flags=3*noc*(len(nocs)-1))
                    p.run(self.table, self.table)
                    r = self.results()
                    for noc in nocs:
                        others = np.delete(r[:, 64*noc], root)
                        self.assertEqual(others.sum(), 0, 'the data were not there before the flag')
                    sent, there = (max(np.median(r[root, 64*n+k:][:2*ROUNDS:2][1:]) for n in nocs) for k in (0, 1))
                    print(f'cast from {root} to {first}..{last}, NoC {nocs}: {size:6d} bytes in packets of {packet:5d}: sent {sent/CLOCK:6.2f} us, '
                          f'answered {there/CLOCK:6.2f} us')

    def test_pull(self):
        """All cores read from many."""
        for last, sources, size, piece in ([(109, 8, 4096, 512)] if SIMULATED else [
                (109, 64, 0, 512), (109, 64, 32768, 512), (109, 104, 106496, 1024), (109, 104, 53248, 512), (109, 52, 106496, 2048),
                (54, 52, 106496, 2048), (109, 1, 32768, 16384), (109, 1, 32768, 4096), (54, 1, 32768, 16384)]):
            p = self.launch()
            p.buffer(0, p.all, 'uint32', 2, page=131072)
            p.move('nn_bench', range(last+1), 0, common=[0, 0, last, size, piece, self.table.buffer_address(), sources], kind=1, rounds=ROUNDS, cb=0,
                   at=0, sources=sources, offset=131072)
            p.run(self.table, self.table)
            t = np.median(self.results()[0, 1:ROUNDS])/CLOCK
            print(f'{last+1} cores read {size} bytes each from {sources} cores in pieces of {piece}: {t:.2f} us, '
                  f'{(last+1)*size/t/1e3:.0f} GB/s together')

    def test_gddr(self):
        """All cores read weights. As the tiles of TT-NN stand (a page is a tile, the columns of a core side by side), and in pages of 8 tiles."""
        tt = self.cards.tt
        for bits, tile in ((4, 576), (8, 1088)):
            whole = (8 if SIMULATED else 512) << 20
            big = tile*8
            data = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((whole//big, big//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT,
                                                              buffer_type=tt.BufferType.DRAM), self.cards.mesh)
            shapes = []
            for each, columns in ((1, 110), (1, 112), (2, 220), (2, 224), (4, 440), (4, 441)):  # of a core, and of the matrix, which has 208 rows
                for halves, window, ahead in ((0, 8, 4), (0, 16, 4), (0, 16, 8)):
                    shapes.append((f'tiles, {each} of {columns} columns', tile, 208, each, columns, halves, window, ahead, each))
            for each in (1, 2, 4):
                for halves, window, ahead in ((1, 1, 4), (0, 1, 4)):
                    n = 26*each
                    shapes.append((f'pages of 8 tiles, {each} columns', big, 1, n | 1, 0, halves, window, ahead, n | 1))
            for name, size, runs, run, stride, halves, window, ahead, apart in shapes[:2]+shapes[-1:] if SIMULATED else shapes:
                p = self.launch()
                for noc in (0, 1):
                    p.buffer(noc, p.all, 'uint32', window*ahead, page=size)
                    p.move('nn_bench', p.all, noc, common=[0, 109, data.buffer_address(), size, runs, run, stride, self.table.buffer_address(), halves,
                                                           window, ahead, apart], kind=2, rounds=ROUNDS, at=0)
                p.run(data, self.table)
                t = np.median(self.results()[0, 1:ROUNDS])/CLOCK
                read = 110*runs*run*size
                print(f'{bits} bits, {name}, {("whole", "halves")[halves]}, {window} x {ahead} requests: {read/1e6:.1f} MB in {t:.1f} us, '
                      f'{read/t/1e3:.0f} GB/s')

    def test_small_writes(self):
        """Of a few bytes to GDDR, without reading what is around them."""
        tt = self.cards.tt
        data = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((128, 32)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM),
                                            self.cards.mesh)
        for noc in (0, 1):
            p = self.launch()
            p.buffer(0, p.all, 'uint32', 1, page=1024)
            p.move('nn_bench', p.all, noc, common=[data.buffer_address(), self.table.buffer_address()], kind=3, rounds=1, cb=0)
            p.run(data, self.table)
            r = self.results()[:, :8]
            print(f'writes to GDDR on NoC {noc}: {r[:, 7].sum()} in all, wrong of 1, 2, 4, 8, 16, 32, 64 bytes: {r[:, :7].sum(0).tolist()}')

    def test_border(self):
        """What it costs to go from one program to the next one, in a trace."""
        tt, mesh = self.cards.tt, self.cards.mesh
        many = 4 if SIMULATED else 400

        def empty(cores, movers, compute, number, args=0, common=0, buffers=0, flags=0):
            p = Launch(self.cards)
            for i in range(buffers):
                p.buffer(i, cores, 'bf16', 2)
            for _ in range(flags):
                p.semaphore()
            every = dict(args=(lambda i: [i]*args) if args else None, common=range(common))
            for noc in range(movers):
                p.move('nn_bench', cores, noc, **every, kind=9, rounds=number)
            if compute:
                p.compute('nn_bench_compute', cores, **every, number=number)
            return p
        shapes = [('a mover on 1 core', (range(1), 1, 0), {})]
        shapes += [(f'110 cores, all processors, {more}', (range(110), 2, 1), more) for more in (
            {}, dict(common=4), dict(common=64), dict(args=1), dict(args=4), dict(args=16), dict(buffers=1), dict(buffers=8), dict(flags=4),
            dict(common=16, buffers=8, flags=4), dict(args=4, common=16, buffers=8, flags=4))]
        for name, (cores, movers, compute), more in shapes[:3]+shapes[-1:] if SIMULATED else shapes:
            for kinds in 1, 6:                              # different programs that follow each other
                programs = [empty(cores, movers, compute, 10+k, **more) for k in range(kinds)]
                for p in programs:
                    p.run(self.table, self.table)
                tid = tt.begin_trace_capture(mesh, cq_id=0)
                for i in range(many):
                    programs[i % kinds].run(self.table, self.table)
                tt.end_trace_capture(mesh, tid, cq_id=0)
                times = []
                for _ in range(1 if SIMULATED else 5):
                    start = time.monotonic()
                    tt.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    times.append(time.monotonic()-start)
                tt.release_trace(mesh, tid)
                print(f'{name}, {kinds} different programs: {1e6*np.median(times)/many:.2f} us each')

    def test_fpu(self):
        """For which share of the clocks can the FPUs of all cores multiply without an end? Products take power. When the
        clock is down at 800 MHz and the card still takes too much, the firmware makes matmul_block three times as slow until the load is over."""
        from tests.test_card_clock import Clock
        tt, grid, rng, deep, each = self.cards.tt, self.cards.grid, np.random.default_rng(0), 26, 8*26*6            # each: products of a sum
        n, seconds = grid.x*grid.y, 5
        a, b = rng.standard_normal((32, 32*deep), 'f'), rng.standard_normal((32*deep, 32*6), 'f')

        def put(values, format):
            """The same tiles in the L1 of all cores, and what they are worth."""
            tiles, shape = pack(values, format), (n*len(values), values.shape[1])
            memory = tt.create_sharded_memory_config(shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT,
                                                     orientation=tt.ShardOrientation.ROW_MAJOR)
            whole = self.cards.tiles([np.tile(tiles, (n, 1))]*self.cards.per_host, shape, format)
            return tt.to_memory_config(whole, memory), unpack(tiles, format, values.shape)
        y, _ = put(np.zeros((32, 32*6), 'f'), 'bf16')
        if not SIMULATED:
            self.sensors = Power(self.cards)
            self.addCleanup(self.sensors.close)
        for fidelity, phases, w, x in ('LoFi', 1, 'bfp4', 'bfp8'), ('LoFi', 1, 'bfp4', 'bf16'), ('HiFi2', 2, 'bfp8', 'bfp8'), ('HiFi2', 2, 'bfp8', 'bf16'):
            (xs, left), (ws, right) = put(a, x), put(b, w)
            for percent in (90,) if SIMULATED else (50, 80, 100):
                clocks = (16*phases+.2)*100/percent         # from a product to the next one
                sums = 2 if SIMULATED else round(4e3*CLOCK/(each*clocks))           # programs of 4 ms

                def run():
                    p = Launch(self.cards)
                    for i, tensor in enumerate((xs, ws, y)):
                        p.shard(i, tensor)
                    p.compute('nn_bench_compute', p.all, common=[self.table.buffer_address(), sums, round(deep*6*clocks)*(percent < 100)],
                              fidelity=fidelity, full=True, kind=8, deep=deep)
                    p.run(xs, ws, y)
                if SIMULATED:
                    run()
                else:
                    name = f'{fidelity}, {w} x {x}, {percent} %'
                    series = Clock.keep(self, name, run, n*sums*each*16*phases, seconds)
                    us, mhz, card, watt, ampere, _ = series[series[:, 0] > seconds-1, 1:].mean(0)
                    held = self.results()[:, 0].any()
                    print(f'{name}: {mhz:.0f} MHz, cores {watt:.0f} W, {ampere:.0f} A, card {card:.0f} W, '
                          f'{n*sums*each/us/1e3:.2f} G products/s in the last second'+', HELD BACK'*held, flush=True)
                got = self.cards.read(tt.to_memory_config(y, tt.DRAM_MEMORY_CONFIG))[0].reshape(n, 32, 32*6)
                want = 8*left.astype('d') @ right
                np.testing.assert_array_equal(got, got[:1].repeat(n, 0))
                np.testing.assert_allclose(got[0], want, atol=.03*want.std())       # both fidelities drop the last bits of X in BF16
                if not SIMULATED and held:
                    time.sleep(2)                           # the firmware lets go about a second after the load
                    break

    def test_order(self):
        """Does a flag overtake the data that were sent ahead of it (docs/engine.md, 5)? By multicast from a core to all others, and from one core to
        another. A simulator does not have this race."""
        FLUSHED, ANSWERED, AHEAD = range(3)
        hows = 'after writes_flushed', 'after the answers', 'AHEAD of the last packet'
        loads = 'nothing', 'unpack and pack', 'stores of three processors to one bank'
        rounds, size, packet = 8 if SIMULATED else 1 << 17, 81920, 16384
        for pairs in 0, 1:
            for how, load in ((AHEAD, 0), *((how, load) for how in (FLUSHED, ANSWERED) for load in range(3))):
                p = Launch(self.cards)
                for _ in range(6):
                    p.semaphore()
                for i, room in enumerate((size, 4*size, 16384)):
                    p.buffer(i, p.all, 'uint32', 1, page=room+64)
                for i in 3, 4, 5:
                    p.buffer(i, p.all, 'bf16', 4)
                everywhere(self.cards, np.zeros(128, '<u4'), self.table)
                table = self.table.buffer_address()
                p.move('nn_bench', p.all, 0, common=[size, packet, how, load, table], kind=7, rounds=rounds, pairs=pairs)
                p.compute('nn_bench_compute', p.all, common=[table], kind=7)
                p.run(self.table, self.table)
                r, cores = self.results(), np.arange(110)
                to = cores//11 % 2 == 1 if pairs else cores > 0
                early, wrong, never = r[to, :3].astype(int).sum(0)
                seen, columns = rounds*to.sum(), r[to, 16:32].astype(int).sum(0).reshape(4, 4)
                us = np.median(r[~to, 4]+r[~to, 5]*2.**32)/rounds/CLOCK
                print(f'{("cast", "pair")[pairs]}, the flag {hows[how]}, L1 busy with {loads[load]}: early {early} of {seen} times, on '
                      f'{(r[to, 0] > 0).sum()} of {to.sum()} cores, up to {r[to, 3].max()} clocks; {us:.2f} us a round. What was old, by the column '
                      f'of the flag and its own: {columns.tolist()}', flush=True)
                with self.subTest(pairs=pairs, how=hows[how], load=loads[load]):
                    self.assertEqual((wrong, never), (0, 0))
                    if how == ANSWERED:
                        self.assertEqual(early, 0)
                    if how == AHEAD:
                        self.assertGreater(early, 0.9*seen)     # the receivers do notice


if __name__ == '__main__':
    unittest.main()
