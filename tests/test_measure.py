"""tools/measure: what it makes of the reports of the cards, and on cards that it finds what is known."""
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import zlib

import numpy as np

from tests.on_cards import cards
from tools import measure
from tools.measure import around, calls, floors, fpu, host, left, look, niu, overview, probe, profile, programs, report, sensors, stuck, table, waste

US = 1350                           # clocks


def elf(*parts):
    """The file of a kernel: its code, and what its variables begin with."""
    at, head = 52+32*len(parts), struct.pack('<4s24xI10x2H6x', b'\x7fELF', 52, 32, len(parts))
    return head+b''.join(struct.pack('<8I', 1, at+sum(map(len, parts[:i])), 0, 0, len(part), len(part), 5+i, 16) for i, part in enumerate(parts))+b''.join(parts)


class Reports:
    """What two cards would report, and `at`, when the runs ended by the clock of the host: steps of 200 us with layers of three programs between a first
    and a last one. On the second card they take twice as long, and it has another clock. After each of `runs`, that is after so many steps, the host
    waits 3 ms. Then the first card begins 1 ms later, and the second one waits for it in its second program."""
    def __init__(self, runs, layers=4, mhz=(1350, 1030)):
        names = ['a/nn_embed_io.cpp'], *[['a/nn_dense_read.cpp', 'a/nn_dense_compute.cpp'], ['ttnn/cpp/ttnn/operations/x/add/device/kernels/r.cpp'],
                                        ['a/nn_dense_read.cpp', 'a/nn_dense_compute.cpp']]*layers, ['a/nn_head_io.cpp']
        self.kernels, cards, begin = {100+i: tuple(k) for i, k in enumerate(names)}, [[], []], 0.
        self.at = [begin]
        for run in runs:
            for first in range(run, 0, -1):
                late = 1000*(first == run)
                for card, rows in enumerate(cards):
                    now = begin+late*(card == 0)
                    for i in range(len(names)):
                        rows.append((100+i, now, now := now+(card+1)*(i % 3+1)+late*(card == 1 and i == 1)))
                        now += .5
                begin += 200+late
            self.at.append(begin+15)
            begin += 3000
        self.cards = [np.array([(n, 10**9+f*a, 10**9+f*b) for n, a, b in rows]).round().astype(np.int64) for f, rows in zip(mhz, cards)]

    def rows(self):
        return self.cards, self.kernels


def known(programs, **more):
    """A Step as a dict."""
    return asdict(measure.Step(**dict(dict(name='known', cards=2, times=5, wall=199., walls=[198., 202.], heard=200., programs=programs, mhz=[1350., 1030.],
                                           alone=[1350., 1040.], watt=[100., 137.], ampere=[130., 200.], celsius=[70., 80.], card=[200., 310.], held=['', 'power of the card'], first=0, edges=1, slots=[51e3]*2,
                                           hosts=[[[.98, .25, 'MainThread'], [None, 1.5, 'the disks, to the RAM']]]), **more)))


class Worker(threading.Thread):
    """with Worker(name, run) as w: run() again and again in a thread. w.cpu(): the seconds that it has worked."""
    def __init__(self, name, work):
        super().__init__(name=name, daemon=True)
        self.work, self.clock, self.times, self.end = work, None, 0, threading.Event()

    def run(self):
        self.clock = time.pthread_getcpuclockid(threading.get_ident())
        while not self.end.is_set():
            self.work()
            self.times += 1

    def cpu(self):
        return time.clock_gettime(self.clock)

    def __enter__(self):
        self.start()
        while not self.times:
            time.sleep(.001)
        return self

    def __exit__(self, *_):
        self.end.set()
        self.join()


class Analysis(unittest.TestCase):
    def test_times(self):
        reports = Reports((2, 3))
        found, mhz = programs.of_step(reports, (2, 3), reports.at, [1350, 1030])
        np.testing.assert_allclose(programs.of_step(reports, (2, 3), reports.at, [1350, 1040])[1], [1350, 1030], rtol=1e-6)
        self.assertEqual([programs.mean_clock(*x) for x in ((1350, 1300e3, 1e3), (1000, 1010e3, 1e3), (1000, 1100e3, 1e3), (1200, 1030e6, 1e6))],
                         [1350, 1010, 1000, 1030])          # full, lowered, lowered while the host was late, and a long time
        self.assertEqual([p.name for p in found[:4]], ['nn_embed_io', 'nn_dense', 'add', 'nn_dense'])
        np.testing.assert_allclose(mhz, [1350, 1030], rtol=1e-6)
        np.testing.assert_allclose(found[1].clocks, [2*1350, 4*1030], rtol=1e-3)
        np.testing.assert_allclose(found[1].time, [2, 4], rtol=1e-3)
        np.testing.assert_allclose(found[1].gap, [.5, .5], rtol=2e-3)
        np.testing.assert_allclose(found[-1].gap, [200-27-13*.5, 200-54-13*.5], rtol=1e-3)
        reports = Reports((1, 2))
        np.testing.assert_allclose(programs.of_step(reports, (1, 2), reports.at, [1350, 1030])[0][-1].gap, [166.5, 139.5], rtol=1e-3)
        text = table.page(known(found))
        self.assertIn('4 times 3 programs', text)
        self.assertRegex(text, r'\| gaps between them +\| +6.50 \| +6.50 \|')
        self.assertRegex(text, r'\| not explained +\| +-?0.0[01] \| +-?0.0[01] \| +-?0.0 \|')
        self.assertRegex(text, r'\| 1,000 clocks of a step +\| +270.0 \| +206.0 \|')
        self.assertIn('The clock was 1,030 MHz, and 1,040 while nobody listened, not 1,350', text)
        self.assertNotIn('The clock was', table.page(known(found, mhz=[1350.]*2, alone=[1343.]*2)))
        self.assertIn('Of the 13 gaps 0 are longer than 0.5 us', table.page(known([programs.Program('x', '', (), [1, 1], [1, 1], [.1, .1])]*14)))
        found[2].gap = [2., 4.]
        self.assertRegex(table.page(known(found)), r'Of the 13 gaps \d+ are longer than 0.5 us, ')

    def test_clock(self):
        """A step takes 400 us, to wait for the end 3 ms, and the host stops once for 5 ms."""
        now, calls = [0.], []

        def run():
            calls.append(1)
            now[0] += 400e-6+5e-3*(len(calls) == 30)
        with mock.patch('time.perf_counter', lambda: now[0]):
            at, _ = measure.clock(run, lambda: now.__setitem__(0, now[0]+3e-3), measure.series(50))
        low, wall, high = sorted(measure.each(at, measure.series(50)))
        self.assertAlmostEqual(low, 400)
        self.assertAlmostEqual(wall, 400)
        self.assertAlmostEqual(high, 400+5000/8)
        self.assertEqual(len(calls), 48)
        self.assertEqual([measure.series(n) for n in (3, 5, 8, 32)], [(1, 2), (1, 3), (1, 3)*2, (2, 6)*3])

    def test_sensors(self):
        """The files of the driver, in thousandths and millionths."""
        with tempfile.TemporaryDirectory() as folder:
            for name, text in {'tenstorrent/tenstorrent!0/tt_aiclk': '1350', 'hwmon/hwmon1/power1_input': '137000000', 'hwmon/hwmon1/curr1_input': '201000',
                               'hwmon/hwmon1/temp1_input': '81300'}.items():
                path = Path(folder)/'0000:01:00.0'/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text+'\n')
            state, = sensors.Sensors(['0000:01:00.0'], folder).read()
        for name, value in dict(mhz=1350, watt=137, ampere=201, celsius=81.3, card=None, held='').items():
            self.assertAlmostEqual(state[name], value)

    def test_host(self):
        """A thread that works, and one that sleeps."""
        with Worker('works', lambda: None) as works, Worker('sleeps', lambda: time.sleep(.001)):
            at = [(works.cpu(), time.perf_counter())]
            with host.Watch() as seen:
                at.append((works.cpu(), time.perf_counter()))
                time.sleep(.3)
                at.append((works.cpu(), time.perf_counter()))
            at.append((works.cpu(), time.perf_counter()))
        (early, start), (first, begin), (last, end), (late, stop) = at          # it has looked between the first two and between the last two
        rows = {who: cores for cores, _, who in seen.rows}
        self.assertLess((last-first)/(stop-start)-.03, rows['works'])
        self.assertLess(rows['works'], (late-early)/(end-begin)+.03)
        self.assertLess(rows.get('sleeps', 0), .1)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(host, 'PROC', Path(folder)):
            for n, words in enumerate(('/lib/ld-linux-x86-64.so.2 /x/py/bin/python3.12 -B -m tests.on_cards tests.test_x', '/y/cc1plus -quiet -I z', '')):
                (Path(folder)/str(n)).mkdir()
                (Path(folder)/str(n)/'cmdline').write_text(words.replace(' ', '\0')+'\0')
                (Path(folder)/str(n)/'comm').write_text('kswapd0\n')
            self.assertEqual([host.called(n) for n in range(4)], ['python3.12 tests.on_cards tests.test_x', 'cc1plus', 'kswapd0', 'a process that has ended'])
        found = host.few([[.5, 1., 'a'], [.6, None, 'b'], [.25, 2., 'a'], [.01, .01, 'c'], [.005, .02, 'd']], 'the others', 'x: ')
        self.assertEqual(found, [[.75, 3, 'x: a, 2 of them'], [.6, None, 'x: b'], [.015, .03, 'x: the others']])
        self.assertIn('|       |              1.50 | the disks, to the RAM |', table.page(known([programs.Program('a', 'x', ('a.cpp',), [1., 1.], [1., 1.], [1., 1.])])))

    def test_name(self):
        ttnn = 'ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/multicast_reader.cpp'
        self.assertEqual(programs.name(['/tmp/x/rapidtt/kernels/nn_dense_io.cpp', '/tmp/x/rapidtt/kernels/nn_dense_compute.cpp']), 'nn_dense')
        self.assertEqual(programs.name([ttnn, 'tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp'], 'all_reduce'), 'all_reduce (all_gather)')

    def test_steps_that_differ(self):
        reports = Reports((2, 3))
        reports.cards[0] = np.delete(reports.cards[0], 20, 0)
        with self.assertRaisesRegex(RuntimeError, 'the same ones'):
            programs.of_step(reports, (2, 3), reports.at, [1350, 1030])

    def test_fold(self):
        self.assertEqual(programs.fold('xabcabcabcy'), [(0, 1, 1), (1, 3, 3), (10, 1, 1)])
        self.assertEqual(programs.fold('aabaabaabcdcdcdcd'), [(0, 3, 3), (9, 2, 4)])
        self.assertEqual(programs.fold('abcd'), [(0, 4, 1)])
        self.assertEqual(programs.fold(''), [])

    def test_lines(self):
        """The line that sent a program: not that of a helper of the framework."""
        sent = []

        class FastOperation:
            def __init__(self, name, function):
                self.python_fully_qualified_name, self.function = f'ttnn.{name}', function

            def __call__(self, *args):
                return self.function(*args)
        add, look = FastOperation('add', sent.append), FastOperation('look', lambda: None)
        both = FastOperation('both', lambda: (add(2), add(3)))
        heard = calls.Calls()
        heard.listen()                                      # TT-NN is not there yet
        with mock.patch.dict(sys.modules, {'ttnn.decorators': types.SimpleNamespace(FastOperation=FastOperation),
                                           'ttnn._ttnn': types.SimpleNamespace(get_device_operation_id=sent.__len__)}):
            try:
                heard.listen()
                look()
                add(1)
                both(); look()
                heard.listen(False)
                add(4)
                noted = calls.noted([0, 2, 7])              # as another process sees it
            finally:
                heard.listen(False)
                sys.monitoring.free_tool_id(calls.TOOL)
        self.assertEqual(sorted(heard.of), [0, 1, 2])
        self.assertEqual(heard.of[0][1][0][::2], ('tests/test_measure.py', 'test_lines'))
        self.assertRegex(calls.shown(calls.path(heard.of[2][1][1:])), r'test_measure.py:\d+  both\(\); look\(\)')
        self.assertEqual([heard.of[n][0] for n in range(3)], ['add', 'both', 'both'])
        self.assertEqual(noted, {n: heard.of[n][0]+'  '+calls.shown(calls.path(heard.of[n][1])) for n in (0, 2)})
        inside = [('rapidtt/nn/launch.py', 120, 'run'), ('rapidtt/nn/matrix.py', 50, 'step'), ('rapidtt/nets/x.py', 9, 'step'), ('rapidtt/nets/x.py', 2, 'step')]
        self.assertEqual(calls.path(inside), (('rapidtt/nets/x.py', 9), ('rapidtt/nn/matrix.py', 50)))
        self.assertIn('"""tools/measure: what', calls.shown((('tests/test_measure.py', 1), ('rapidtt/nn/dense.py', 1))))


def notes(cores=4, runs=3, fpu=2048, window=40000):
    """profile_log_device.csv of a program: a compute kernel that waits for its data, on cores of which the last one ends 10 us after the others."""
    lines = ['ARCH: blackhole, CHIP_FREQ[MHz]: 1350, Max Compute Cores: 120', 'PCIe slot, core_x, core_y, ...']
    counts = dict.fromkeys(profile.COUNTERS, 0) | dict(FPU=fpu, MATH=fpu, MATH_INSTRN_STARTED=fpu+100, MATH_INSTRN_AVAILABLE=fpu+1100, MATH_INSTRN_AVAILABLE_1=30000,
                                                       MATH_NOT_SCOREBOARD_STALLED=fpu+200, MATH_NOT_D2S_STALLED=fpu+1100, MATH_NOT_STALLED_DEST_WR_PORT=fpu+1100,
                                                       L1_0_UNPACKER_0=1000, L1_0_UNPACKER_0_GRANT=900)
    for run in range(runs):
        for x in range(1, cores+1):
            start, end = 10**9*(run+1)+x, 10**9*(run+1)+window+10*US*(x == cores)
            for risc in profile.RISCS:
                for kind, clock in ('ZONE_START', start), ('ZONE_END', end):
                    lines.append(f'0,{x},2,{risc},77,{clock},0,{(500 << 10)|0},3,{run},{risc}-KERNEL,{kind},9,brisck.cc,')
            for i, name in enumerate(profile.COUNTERS):
                lines.append(f'0,{x},2,BRISC,9090,{end+i},{window << 32 | counts[name]},{(500 << 10)|0},3,{run},,TS_DATA,0,,')
    return lines


class Passes(unittest.TestCase):
    """What the passes behind the first one make of what they see, without cards."""
    def test_profile(self):
        runs = profile.parse(notes())
        self.assertEqual(sorted(runs), [(0, 500, '0'), (0, 500, '1'), (0, 500, '2')])
        found = look.summary(list(runs.values()), 'known')
        self.assertEqual((found['cores'], found['slow'], found['math']['cores'], found['math']['fpu']), (4, (4, 2), 4, 4*2048))
        self.assertAlmostEqual(found['clocks'], 40000+10*US, delta=20)
        split = found['math']['split']
        self.assertAlmostEqual(sum(split[k] for k in ('nothing', 'stuck', 'idle', 'fpu')), 1)
        self.assertAlmostEqual(split['no_data']+split['no_work'], split['nothing'])
        self.assertAlmostEqual(split['fpu'], 2048/40000)
        self.assertAlmostEqual(split['scoreboard'], 900/40000)
        self.assertAlmostEqual(split['l1_refused'], .1)

    def test_lost_notes(self):
        """What the profiler has dropped is no result."""
        lines = notes()
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            look.summary(list(profile.parse(lines[:-1]).values()), 'known')
        with self.assertRaisesRegex(RuntimeError, '2 of 3 runs'):
            look.summary(list(profile.parse(notes(runs=2)).values()), 'known')

    def test_traffic(self):
        """The counters of the NoC go round at 2^32. The census itself reads words of every tile, and that is no traffic of the program."""
        def census(cores, dram, eth):
            return dict(cores=cores, dram=dram, eth=eth, banks=[i//3 for i in range(24)])
        idle = census([[[0]*5, [0, 0, 0, 0, 10]]]*2, [[[0]*4, [8, 8, 0, 0]]]*24, [[[0]*4, [8, 8, 0, 0]]]*12)
        before = census([[[2**32-3, 5, 0, 0, 0], [0]*5]]*2, [[[2**32-1, 0, 0, 0], [2**32-4, 0, 0, 0]]]*24, [[[0]*4]*2]*12)
        now = census([[[997, 15, 0, 0, 0], [0, 0, 0, 0, 10]], [[2**32-3, 5, 0, 0, 0], [0, 0, 0, 0, 110]]], [[[9, 2, 1, 1], [4, 8, 0, 0]]]*24,
                     [[[0, 0, 7, 1], [8, 8, 0, 2]]]+[[[0]*4, [8, 8, 0, 0]]]*11)
        t = look.traffic(before, now, {k: np.array(idle[k]) for k in ('cores', 'dram', 'eth')})
        self.assertEqual((t['read'], t['wrote'], t['banks'], t['nocs']), (24*10*64, 24*2*64, [30*64]*8, [24*10*64, 0]))
        self.assertEqual((t['cores_read'], t['silent'], t['only_read'], t['requests']), ([64000, 0], 1, 1, 48))
        self.assertEqual((t['links'], t['l1'], t['host']), ([640]+[0]*11, 6400, 64000-6400-24*640))

    def test_floors(self):
        need = floors.product(8, 4096, 8192, 'bfp4', 'HiFi2')
        self.assertEqual(need, dict(reads=32768*576, macs=8*4096*8192, fidelity='HiFi2'))
        us = floors.floor(**need)
        self.assertAlmostEqual(us['GDDR'], 32768*576/floors.GDDR)
        self.assertAlmostEqual(us['FPU'], 32768*4*2/(110*1350))               # 4 MVMUL of a tile and phase
        self.assertEqual(floors.product(1, 32, 32, 'bfp8')['macs'], 8*1024, 'the FPU computes 8 rows at least')
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'0000:01:00.0').mkdir()
            for what, text in ('speed', '32.0 GT/s PCIe\n'), ('width', '16\n'):
                (Path(folder)/f'0000:01:00.0/current_link_{what}').write_text(text)
            self.assertEqual(floors.slot('0000:01:00.0', folder), floors.RAM)      # of 63 GB/s: the RAM is the slower one
            (Path(folder)/'0000:01:00.0/current_link_speed').write_text('16.0 GT/s PCIe\n')
            (Path(folder)/'0000:01:00.0/current_link_width').write_text('4\n')
            self.assertAlmostEqual(floors.slot('0000:01:00.0', folder), 7.25e3, delta=20)

    @mock.patch.object(floors, 'GDDR', 490e3)               # then what it reads takes 10 us
    def test_page(self):
        counted = look.summary(list(profile.parse(notes()).values()), 'known')
        moved = dict(read=4.9e6, wrote=0., banks=[4.9e6/8]*8, nocs=[2.45e6]*2, cores_read=[49e3]*100, requests=9800, silent=10, only_read=3,
                     links=[4e3, 0.], l1=0, host=0)
        p = programs.Program('nn_dense', 'x.py:1  dense(x)', ('nn_dense_read.cpp',), [54000.], [40.], [1.])
        timed = known([p, p], cards=1, wall=82., walls=[81., 83.], heard=83., mhz=[1350.], alone=[1350.], edges=0, slots=[51e3])
        lines = {'trisc1': dict(middle=dict(firmware=50, other=0, kernel=100, lines=[['matmul_tiles', 'nn_dense.cpp:20', 70], ['set<0>', 'nn_dense.cpp:20', 20],
                                                                            ['kernel_main', 'nn_dense.cpp:7', 10]]))}
        looked = dict(program=0, cores=[[1, 2]], lines=lines, state=[[[0, 0, 1, 1, 0, 1, 0, 0], 30], [[1, 1, 1, 0, 0, 0, 1, 2], 10]])
        counts = dict(programs=[[counted]]*2, mhz=[1350.])
        text = report.page(report.Found(timed, counts, dict(moved=[dict(first=i, programs=1, cards=[moved]) for i in (0, 1)], looked=[looked])))
        self.assertRegex(text, r'\| +2 \| +1 \| 54,000 \| 40.00 \| 1.00 \| 41.00 \| 49.4 \| 10.00 \| GDDR \| +4.00 \| 4.90 \| +122 \|')
        for lost, what in (('30.00', 'nn_dense'), ('1.00', 'gaps between the programs'), ('1.00', 'not explained'), ('20.00', 'the floors'),
                           ('83.00', 'a step'), ('82.00', 'a step while nobody')):
            self.assertRegex(text, rf'\| +{lost} \|[^\n]*\| {what}')
        self.assertIn('Links: 4.0 kB to other cards', text)
        self.assertRegex(text, r'\| TRISC_1 \| +4 \| +[0-9.]+ \| +[0-9.]+ \| +90 \| +\| nn_dense.cpp:20 +\| matmul_tiles, set \|')
        self.assertIn('no math instruction in 75 %. Then SrcA is empty in 100 %, SrcB in 0 %', text)
        # With a lower clock the FPU needs longer, and the GDDR does not.
        slow = [look.least(dict(timed, mhz=[f]), counts, [dict(first=0, programs=1, cards=[moved])], 0) for f in (1350., 675.)]
        self.assertAlmostEqual(slow[1]['FPU'], 2*slow[0]['FPU'])
        self.assertEqual(slow[1]['GDDR'], slow[0]['GDDR'])
        faster = report.Found(dict(timed, wall=62., heard=63., programs=[dict(asdict(p), time=[30.])]*2), counts)
        text = report.compare(report.Found(timed, counts), faster)
        self.assertIn('known: 82.00 -> 62.00 us a step (-24.4 %)', text)
        self.assertIn('83.00 -> 63.00 us. The clock: 1,350 MHz.', text)
        self.assertRegex(text, r'\| +-20.00 \| 80.00 -> 60.00 \| +2 \|')
        with tempfile.NamedTemporaryFile('w') as log:       # of a run that has only taken the times
            log.write('test_x ... \nMEASURED '+base64.b85encode(zlib.compress(json.dumps(timed).encode())).decode()+'\nok\n')
            log.flush()
            self.assertIn('known: 82.00 -> 62.00 us a step', report.compare(report.load(log.name)['known'], faster))
        alone = report.page(report.Found(timed, None, dict(moved=[], looked=[looked])))             # on two hosts nobody counts
        self.assertRegex(alone, r'\| TRISC_1 \| +90 \| +\| nn_dense.cpp:20 +\|')

    def test_two_hosts(self):
        """Each has written down its own cards. The report has all of them, whether the run has left logs or files."""
        steps = []
        for host in range(2):
            p = programs.Program('nn_dense', 'x.py:1  dense(x)', ('nn_dense_read.cpp',), *[[v+host, v+host+.5] for v in (54000., 40., 1.)])
            steps.append(known([p, p], cards=4, first=2*host, wall=80.+host, walls=[79.+host, 82.+host], heard=82.+host, mhz=[1350.-host, 1350.-host],
                               watt=[100.+host]*2))
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            (job/'state.json').write_text('{}')
            for host, log in enumerate(('unit.log', 'unit1.log')):
                (job/log).write_text('MEASURED '+base64.b85encode(zlib.compress(json.dumps(steps[host]).encode())).decode()+'\n')
            logs = report.load(job)['known'].timed
            for host in range(2):
                (job/f'tttools/r{host}').mkdir(parents=True)
                (job/f'tttools/r{host}/time-0.json').write_text(json.dumps(steps[host]))
            files = report.load(job)['known'].timed
            self.assertEqual(logs, files)
            self.assertEqual((logs['wall'], logs['walls'], logs['heard'], logs['mhz'], logs['first']), (80.5, [79, 83], 82.5, [1350, 1350, 1349, 1349], 0))
            self.assertEqual(logs['programs'][0]['time'], [40, 40.5, 41, 41.5])
            self.assertEqual(table.page(logs).count('MainThread'), 2)
            report.main(job)
            text = (job/'report.md').read_text()
            self.assertRegex(text, r'\| us +\| +card 0 \| +card 1 \| +card 2 \| +card 3 \|')
            self.assertRegex(table.page(steps[1]), r'\| us +\| +card 2 \| +card 3 \|')
            (job/'tttools/r1/time-0.json').unlink()         # one of them has no table: then there is that of the other
            self.assertEqual(report.load(job)['known'].timed['mhz'], [1350, 1350])

    def test_overview(self):
        """Two runs of a model with known times: one card with the traffic of its programs, and two cards without it."""
        def job(folder, cards, times):
            """times: us of the matrix, of a program that no number of cards makes shorter, and of the last one, behind which the host takes 20 us."""
            p = [programs.Program(name, f'net.py:{i}  self.{name}(x)', ('a.cpp',), [us*1350.]*cards, [us]*cards, [gap]*cards)
                 for i, (name, us, gap) in enumerate(zip(('nn_dense', 'nn_same', 'copy'), times, (.5, .5, 20.)))]
            if cards == 2:                                  # the second card has nothing to do in one of them, and waits in the next
                p[1:1] = [programs.Program(name, f'net.py:9  self.{name}(x)', ('a.cpp',), [0.]*2, us, [0.]*2) for name, us in (('nn_part', [30., 0.]), ('nn_sum', [2., 32.]))]
            t = known(p, name=f'Toy, {cards} card{"s"*(cards > 1)}, 8 rows', cards=cards, wall=sum(times)+22., heard=sum(times)+21., mhz=[1350.]*cards, first=0,
                      edges=cards-1, slots=[51e3]*cards, ports=[True]*cards)
            (folder/'tttools/r0').mkdir(parents=True)
            (folder/'state.json').write_text(json.dumps(dict(timestamps=dict(passed=(1798000000+cards)*10**9), tree=dict(commit='abc'))))
            (folder/'tttools/r0/time-0.json').write_text(json.dumps(t))
            if cards == 1:
                moved = [dict(first=i, programs=1, cards=[dict(read=us*floors.GDDR, wrote=0, links=[], host=0)]) for i, us in enumerate((80, 0, 0))]
                (folder/'tttools/r0/lines-0.json').write_text(json.dumps(dict(name=t['name'], first=0, moved=moved, looked=[])))
        with tempfile.TemporaryDirectory() as folder, mock.patch('builtins.print'):
            home = Path(folder)
            job(home/'a', 1, (100., 50., 1.))
            job(home/'b', 2, (60., 50., 1.))
            overview.main('toy', home/'a', home/'b', home=home)
            (home/'steps/toy.md').write_text('Split nn_dense.\n')
            overview.main(home=home)
            (one, two), text = overview.read(home/'steps/toy.json'), (home/'steps.md').read_text()
            self.assertEqual((one['name'], one['on'], two['on'], one['us'], two['host'], one['commit']), ('Toy, 8 rows', '1枚', '2枚', 173, 20, 'abc'))
            self.assertAlmostEqual(one['floors']['GDDR'], 80)
            self.assertEqual(one['kinds'][0], ['nn_dense', 'self.nn_dense(x)', 1, 100, .5, 80, 'GDDR', 0])
            self.assertEqual([k[3:] for k in two['kinds'][1:3]], [[30, 0, None, '', 15], [2, 0, None, '', 0]])
            found = [[[c.strip(' `*') for c in line.split('|')[1:-1]] for line in part.splitlines() if line.startswith('|')][2:] for part in text.split('枚、生成\n')[1:]]
            one_, two_ = ({row[0]: (*row[2:4], *row[4:]) for row in rows} for rows in found)
            # The matrix takes 1.25 times its floor on a card, and 60 us instead of 40 on two. The other program is not split at all, and moves nothing.
            self.assertEqual(one_['nn_dense'], ('1', '○', '', '0.10', 'GDDRの 1.2倍'))
            self.assertEqual(one_['nn_same'], ('1', '手つかず', '', '0.05 → 0.00（29 %）', '起動の 75.8倍'))
            self.assertEqual(one_['ホスト'], ('1', '手つかず', '', '0.02 → 0.00（10 %）', '最後のプログラムから、次のステップまで'))
            self.assertEqual(one_['1ステップ'][3], '0.17 → 0.11')
            self.assertEqual(two_['nn_dense'], ('1', '手つかず', '', '0.06 → 0.04（15 %）', 'GDDRの 1.5倍、1枚で 0.10：割れていない'))
            self.assertEqual(two_['nn_same'], ('1', '手つかず', '', '0.05 → 0.00（37 %）', '起動の 75.8倍、1枚で 0.05：割れていない'))
            self.assertEqual(two_['nn_part'], ('1', '下限がない', '', '0.03', 'ほかのカードが 0.01 待つ'))
            self.assertEqual(two_['1ステップ'][3], '0.13 → ?')
            self.assertIn('**0.17**（下限 0.08、2.16倍） | **0.13**（下限 0.04*、3.33倍） 1.30倍速', text)
            self.assertIn('Split nn_dense.', text)
            overview.main(home=home)
            (home/'steps/toy.json').write_text(json.dumps([dict(one, note='too short'), two]))
            overview.main(home=home)
            self.assertIn('**0.17**※（下限 0.08', noted := (home/'steps.md').read_text())
            self.assertEqual(noted.count('※ Toy, 8 rows、1枚：too short'), 1)
            job(home/'c', 1, (90., 50., 1.))                                 # later, but as old as the first by its clock: nothing is lost
            (home/'c/tttools/r0/lines-0.json').unlink()
            overview.main('toy', home/'c', home=home)
            again = overview.read(home/'steps/toy.json')[0]
            self.assertEqual((again['us'], again['floors'], again['kinds'][0][5], 'note' in again), (163, one['floors'], 80, False))

    def test_overview_of_chunks(self):
        """How fast long texts are read, what is the least time of it, and whether that is enough: the slowest of the real texts counts."""
        names = {'a chunk of 1024 rows behind 16384': (1024, 16384, ''), 'x, a chunk of 2,048 rows': (2048, 0, ''),
                 'x, a chunk of 2,048 rows of code behind 131,072': (2048, 131072, 'code'), '8 x 1 rows': None}
        self.assertEqual({n: table.chunk(n) for n in names}, names)
        self.assertEqual(str(table.Chunk(2048, 131072, 'code')), 'a chunk of 2,048 rows of code behind 131,072')
        self.assertEqual([table.Chunk(1920, before).place for before in (0, 100, 16320, 16384, 20000, 128000)], [0, 100, 16384, 16384, 20000, 131072])
        def step_(name, us, text='', **more):
            return dict(name=f'high, {name}', us=us, on='4枚', cards=4, host=0., mhz=1200, card=180, date='', job='', commit='', even=text is not None, kinds=[['nn_dense', 'x', 1, us, 0, 5e4, 'FPU', 0]], **more)
        took = {(0, ''): 9e4, (16384, 'english'): 1e5, (16384, 'code'): 1.25e5, (16384, 'words'): 2e5, (16384, ''): 3e5, (128000, 'code'): 2e5}
        records = dict(toy=[step_(str(table.Chunk(1000, *place)), us, None if place[0] > 1e5 else '', floors=dict(GDDR=2e4, FPU=5e4)) for place, us in took.items()]
                       + [step_(f'{who} rows', 9e3, floors={}) for who in ('1 x 1', '8 x 1')])
        page = overview.page(records, {}, dict(toy=dict(steps={'4枚': 100}, chunks={'4枚': [8000, 12000]})))
        lines = [[c.strip(' *') for c in line.split('|')[1:-1]] for line in page.splitlines() if line.startswith('| toy')][2:]      # behind what is left
        self.assertEqual([line[3::3] for line in lines[:2]], [['1人×1行', '10.00○'], ['8人×1行', '']])          # ms: only for one person
        rest = '20.0', '50.0'
        self.assertEqual(lines[2:], [
            ['toy', 'high', '4枚', '0', '1,000', '', '90.0', '11,111', '', '', *rest, '1.80', '1,200', '180', '8,000○', '12,000', ''],
            ['toy', 'high', '4枚', '16,384', '1,000', 'コード', '125.0', '8,000', '英語 10,000', '5,000', *rest, '2.50', '1,200', '180', '8,000○', '12,000', ''],
            ['toy', 'high', '4枚', '128,000', '1,000', 'コード', '200.0†', '5,000', '', '', *rest, '4.00', '1,200', '180', '8,000', '12,000', '62 %']])
        self.assertIn(['`nn_dense`', '`x`', '1', '**手つかず**', '', '90.00 → 50.00（44 %）', '125.00 → 50.00（60 %）', '200.00 → 50.00（75 %）', 'FPUの 4.0倍'],
                      [[c.strip() for c in line.split('|')[1:-1]] for line in page.splitlines()])
        step = known([programs.Program('nn_dense', 'x', ('a.cpp',), [1., 1.], [1., 1.], [1., 1.])], name='a chunk of 2,000 rows behind 0', wall=1e5)
        self.assertIn('4 steps, 20,000 tokens a second', table.title(dict(step, times=4, warm=2.5)))
        self.assertIn('for only 0.5 s before', table.title(dict(step, warm=.5)))

    def test_overview_of_v41(self):
        """Its cards run different programs, and each host writes down its own ones."""
        def card(gate, recv, far):
            """A hub or a leaf: one list of two programs, that begins with a gap of 100 us for the host, and a draft of 300 us."""
            return dict(programs=[['expert_products, Gate and Up', 1, 0, 1, 'experts', 'expert_products.py:7  gate()', 'expert_products, Gate and Up', 0],
                                  ['recv_async', 1, 1, 1, 'sum', 'parallel.py:8  between()', '', 0]],
                        time_mean=[gate, recv], gap_mean=[100., .5], others={'the draft': [300., 1., 20.], 'anybody else': [0., 0., 0.]}, near=[[0, 9.]]*3, far=[[0, 2*far]]*3)
        with tempfile.TemporaryDirectory() as folder:
            for log, cards_ in ('unit.log', (card(5000., 10., 1.), card(200., 9000., 1.))), ('unit1.log', (card(6000., 10., 2.), card(100., 9000., 1.))):
                t = dict(layout='2x2', precision='standard', name='drafted', shape=[6, True], wall=6.5, heard=6.5, cards=cards_)
                (Path(folder)/log).write_text('MEASURED '+base64.b85encode(zlib.compress(json.dumps(t).encode())).decode()+'\n')
            step, = overview.steps(Path(folder))
        self.assertEqual((step['name'], step['on'], step['cards'], step['us'], step['host']), ('standard, drafted, 6 rows', '2x2', 4, 6500, 120))
        # The hub of the second host. It reads two matrices of each expert, 9 from its GDDR and 4 from the RAM of the host.
        self.assertEqual(step['kinds'][0], ['expert_products, Gate and Up', 'gate()', 1, 6000, 0, round(2*4*(1440*1792+1024)/floors.RAM, 2), 'PCIe', 0])
        self.assertEqual(step['kinds'][2], ['the draft', '', 1, 300, 1, None, '', 0])
        self.assertAlmostEqual(step['floors']['RAM'], 2*2*3*(1440*1792+1024)/floors.RAM)
        with tempfile.TemporaryDirectory() as folder:           # a server has one log. The second time others had steps between the layers
            chunk, lines = str(table.Chunk(4096, 16384, 'code')), []
            for heard, others in (1100., []), (1300., [['steps of other people', '', 50, 2e5, 20.]]):
                for rank in 0, 1:
                    cards_ = [dict(kinds=[['front', 'chunk_layer_four.py:9  front()', 40, 5e5+rank, 2.], *others], waits=3e4)]*2
                    t = dict(layout='2x2', precision='standard', name=chunk, shape=None, wall=1000., heard=heard+rank, cards=cards_)
                    lines.append(f'[rank{rank}] MEASURED '+base64.b85encode(zlib.compress(json.dumps(t).encode())).decode()+'\n')
            (Path(folder)/'serve.trace').write_text(''.join(lines))
            read, = overview.steps(Path(folder))
        self.assertEqual((read['name'], read['us'], read['kinds']), (f'standard, {chunk}', 1e6, [['front', 'front()', 40, 500001, 2, None, '', 0]]))
        text = overview.page(dict(v41=[step]), {})
        lines = [[c.strip() for c in line.split('|')[1:-1]] for line in text.splitlines()]
        self.assertIn(['`expert_products, Gate and Up`', '`gate()`', '1', '**手つかず**', '', '6.00 → 0.39（86 %）', 'RAMの 15.3倍'], lines)
        self.assertIn(['v41', '生成', '2x2', '**6.50**', '11.02', '?', '**2**（手つかず 2）、下限なし 1', '**`expert_products, Gate and Up` 86 %（15.3倍、手つかず）**、the draft 4.6 %（下限がない）、**ホスト 1.8 %（手つかず）**', '',
                       '1人×1行、何人か、下限（`--passes time,lines`）'], lines)

    def test_words_of_the_debug_bus(self):
        self.assertEqual((probe.PC['brisc'], probe.PC['ncrisc']), (1 << 29 | 1 << 25 | 7 << 16 | 11, 1 << 29 | 1 << 25 | 7 << 16 | 25))


class Waste(unittest.TestCase):
    """What is left to do of a step, where everything is known."""
    def test_stages(self):
        names = {'standard, 1 row': '1人×1行', 'standard, 8 x 4 rows': '8人×4行', 'high, 8 sequences': '8人×1行', 'high, 8 sequences with 4 rows each': '8人×4行',
                 'compact, drafted, 6 rows': '1人×6行', 'high, the next token of 8 texts': '8人×1行', 'standard, drafts for 8 sequences': '下書き、8人分',
                 'a chunk of 2,048 rows of code behind 131,072': '13万の後、2,048行', 'a chunk of 1,920 rows behind 128,000': '13万の後、1,920行',
                 'a chunk of 1,920 rows behind 16,320': '1.6万の後、1,920行', 'a chunk of 1,920 rows behind 5,000': '5,000の後、1,920行', 'a chunk of 512 rows': '始め、512行', 'the head': None, '1 row, the recording alone': None}
        self.assertEqual({n: (s := waste.stage(n)) and s.label for n in names}, names)

        self.assertTrue(waste.equal('standard, a chunk of 1,920 rows of code behind 0', 'standard, a chunk of 2,048 rows of code behind 0'))
        for other in 'standard, a chunk of 640 rows of code behind 0', 'standard, a chunk of 1,920 rows behind 0', 'high, a chunk of 1,920 rows of code behind 0', 'standard, 1 row':
            self.assertFalse(waste.equal('standard, a chunk of 1,920 rows of code behind 0', other), other)

    def record(self, name, cards, kinds, us=1000., host=2.5, job='1798000000000000000-a-0', date=''):
        """kinds: [name, line, how many, us, gaps, floor, what decides, us that it would take less if all cards did the same]."""
        return dict(name=name, on=f'{cards}枚', cards=cards, us=us, host=host, kinds=kinds, floors=dict(GDDR=1.), job=job, date=date)

    def test_newest(self):
        """The newest step stands for its stage, and `standard` for the sets."""
        some = [self.record(name, 1, [['a', 'b', 1, us, 0., None, '', 0.]], us, date=date) for name, us, date in (
            ('standard, 1 row', 1., '12:00'), ('standard, 1 row, with a tail', 2., '12:00'), ('standard, 1 x 16 rows', 3., '12:00'), ('standard, 1 x 16 rows, after their drafts', 4., '13:00'),
            ('high, 1 row', 5., '14:00'), ('high, 8 sequences', 6., '14:00'), ('high, 8 x 4 rows', 7., '14:00'))]
        some.append(dict(self.record('standard, in a server, 1 x 1 rows', 1, [], .5, date='15:00'), note='only the time of all'))         # nobody can say what is left of it
        for whole, us in (False, 1.), (True, .5):
            (steps,) = waste.stages(some, whole).values()
            self.assertEqual({label: r['us'] for label, r in steps.items()}, {'1人×1行': us, '1人×16行': 4.})
        some += [dict(some[-1], name=f'standard, {table.Chunk(2048, 0, text)}') for text in ('code', 'words')]
        later = dict(some[-1], name=some[-1]['name']+', of the last version', us=1500., date='16:00')
        self.assertEqual([[r['us'] for r in group] for group in overview.readings([*some, later]).values()], [[1500., .5]])         # of each text the newest
        old = self.record(f'standard, {table.Chunk(4096, 16384, "code")}', 1, [['a', 'b', 1, 9e5, 0., None, '', 0.]], 9e5, date='12:00')
        new = dict(old, name=old['name']+', of the last version', us=7e5, kinds=[], date='13:00')
        self.assertEqual([[c.strip() for c in r.split('|')[2:6]] for r in waste.summary(dict(toy=waste.left([old, new], '')), {}).splitlines()[2:]],
                         [['読み込み', '1枚', '**700.00**（4,096行、内訳は 900.00 の版）', '700000.00']])
        (read,) = waste.whole(some)
        self.assertEqual((read.on, read.what, [r['name'][-13:] for r in read.steps.values()]), ('1枚', '読み込み', ['code behind 0']))
        self.assertEqual([[c.strip() for c in r.split('|')[2:8]] for r in waste.summary(dict(toy=[read]), {}).splitlines()[2:]],
                         [['読み込み', '1枚', '**0.00**（2,048行）', '0.50', '?', '**内訳の記録がない**']])
        text = overview.page(dict(toy=some), {})
        self.assertIn('※ standard, in a server, 1 x 1 rows、standard, a chunk of 2,048 rows of code behind 0、standard, a chunk of 2,048 rows of words behind 0、1枚：only', text)
        self.assertRegex(text, r'toy +\| standard \| 1枚 +\| 1人×1行 +\| +\*\*0\.00\*\*※')

    def test_places(self):
        """On one card everything is counted. On four, on two hosts, the clocks of the FPU are not."""
        one = self.record('standard, 1 row', 1, [['matrix', 'y = part.step(y)', 2, 400., .2, 380., 'GDDR', 0.], ['product', 'b', 1, 420., .1, 400., 'FPU', 0.], ['copy', 'c', 40, 50., 4., 0., '', 0.]])
        four = self.record('standard, 1 row', 4, [
            ['matrix', 'y = part.step(y, rows)', 2, 380., .2, 370., 'GDDR', 0.],                        # every card reads all of it. And somebody has edited the line
            ['product', 'b', 1, 110., .1, 2., 'GDDR', 0.],                                  # as short as a quarter of the products can be
            ['copy', 'c', 40, 27., 30., 0., '', 0.],                                        # hardly longer than 40 programs that do nothing
            ['experts', 'd', 1, 200., .1, 190., 'GDDR', 100.],                              # three cards wait for one
            ['sum', 'e', 10, 100., 1., 90., 'link', 0.], ['new', 'f', 1, 90., .1, None, '', 0.]])
        found, = [x for x in waste.left([one, four], '') if x.on == '4枚']
        places = found.all['1人×1行']
        self.assertEqual({k[0]: round(p.least, 2) for k, p in places.items() if p.least is not None},
                         dict(matrix=95, product=100, copy=26.4, experts=95, sum=90, すきま=5.5, ホスト=2.5))
        self.assertEqual([(r[2][0], r[0]) for r in found.rows], [('matrix', waste.NONE), ('experts', waste.NONE), ('new', waste.UNKNOWN), ('すきま', waste.NONE)])
        self.assertEqual([places[key].why.removesuffix('、標準の演算') for key in (('matrix', 'y = part.step(y, rows)'), ('experts', 'd'), ('product', 'b'))],
                         ['GDDRの 4.0倍、1枚で 0.40：割れていない', 'GDDRの 2.1倍、ほかのカードが 0.10 待つ', 'FPUの 1.1倍'])
        self.assertEqual(places['すきま', ''].why, '多いのは `copy` の後 0.03、`sum` の後 0.00')
        self.assertIsNone(found.then('1人×1行'))
        self.assertEqual(found.missing(), ['何人か', '下書きの行数', '下限（`--passes time,lines`）'])
        self.assertEqual(found.paste(), ['| `matrix` `y = part.step(y, rows)` | 4枚 生成 | まだ | 仮説 | |', '| `experts` `d` | 4枚 生成 | まだ | 仮説 | |', '| すきま | 4枚 生成 | まだ | 仮説 | |'])
        rows = [[c.strip(' *') for c in line.split('|')[1:-1]] for line in found.table().splitlines()[2:]]
        self.assertAlmostEqual(sum(float(row[5].split(' ')[0]) for row in rows[:-1]), 1, delta=.02)             # the columns add up to the step
        self.assertEqual([row[3] for row in rows], ['手つかず', '手つかず', '下限がない', '手つかず']+['○']*3+['']*3)

    def test_plan(self):
        """What the team says of a place, and what counts as if it had said nothing."""
        plan = waste.Plan("""
Some words, and a table of another kind.
| a | b |
|---|---|
| `nn_one` | 済み |

| 所 | 段 | 状態 | 手と理由 |
|---|---|---|---|
| `nn_one` | 4枚 生成 | 作っている | the ring |
| `nn_one` | 2枚 | まだ | |
| `nn_two` `mix.step(x` | | やめた | in a small test 52.1 → 52.0 us |
| `nn_two` `out.step(` | | やめた | too much work |
| すきま、ホスト | 読み込み 13万 | 済み 12/23 21:30 | |

**生成、4枚・2枚**

| 所 | いま ms | 状態 |
|---|---|---|
| 注意（`nn_attn`） | 0.7 | 部品に頼んだ |
""")
        at = lambda *when: datetime(2026, 12, 23, *when).timestamp()*1e9            # noqa: E731
        for (name, line, label, measured), state in {
                ('nn_one', 'x', '4枚 生成 1人×1行', 0): waste.NOW, ('nn_one', 'x', '2枚 生成 1人×1行', 0): waste.SOON, ('nn_one', 'x', '1枚 生成 1人×1行', 0): waste.NONE,
                ('nn_two', 'y = self.mix.step(x)', '4枚 生成', 0): waste.ENOUGH, ('nn_two', 'self.out.step(y)', '4枚 生成', 0): waste.WHY,
                ('nn_two', 'self.up.step(y)', '4枚 生成', 0): waste.NONE, ('ホスト', '', '4枚 読み込み 13万の後、2,048行', at(21, 0)): waste.AGAIN,
                ('nn_attn', 'x', '2枚 生成 1人×1行', 0): waste.SOON, ('nn_attn', 'x', '2枚 読み込み 始め、2,048行', 0): waste.NONE,
                ('すきま', '', '4枚 読み込み 13万の後、2,048行', at(22, 0)): waste.STILL, ('すきま', '', '4枚 読み込み 始め、2,048行', at(21, 0)): waste.NONE}.items():
            self.assertEqual(plan.state(name, line, label, measured or at(12, 0)), state, (name, line, label))

    def test_grounds(self):
        """How the team knows the cause: the page says it, or that there is none. What nobody has touched yet has no cause either."""
        record = self.record('standard, 1 row', 4, [[name, 'a', 1, 100., .1, 10., 'GDDR', 0.] for name in ('one', 'two', 'three', 'four')], 400.)
        found, = waste.left([record], '| 所 | 状態 | 根拠 | 手 |\n|---|---|---|---|\n| `one` | 作っている | 測った：全コアの行（4枚） | |\n| `two` | まだ | たぶん | |\n| `three` | まだ | 仮説 | |')
        self.assertEqual({r[2][0]: r[6] for r in found.rows}, dict(one='測った：全コアの行（4枚）', two=waste.GROUNDLESS, three='仮説', four=''))
        line = waste.summary(dict(toy=[found]), {}).splitlines()[2]
        for text in '`one` 22 %（10.0倍、作っている、測った）', '**`two` 22 %（10.0倍、まだ、根拠なし）**', '、`three` 22 %（10.0倍、まだ、仮説）':
            self.assertIn(text, line)

    def test_computed_floor(self):
        """The programs of DeepSeek V4.1 have the floors that somebody has computed."""
        record = dict(self.record('standard, drafted, 6 rows', 4, [['expert_products, Down', 'a', 40, 900., .1, None, '', 0.], ['send_async', 'b', 9, 90., .1, None, '', 0.]]), on='2x2')
        found, = waste.left([record], '| 所 | 段 | 状態 | 下限 ms | 手 |\n|---|---|---|---|---|\n| `expert_products, Down` | | まだ | 0.60 | |\n| `send_async` | 読み込み | まだ | 0.01 | |')
        self.assertEqual([(r[0], r[2][0]) for r in found.rows], [(waste.SOON, 'expert_products, Down'), (waste.UNKNOWN, 'send_async')])
        self.assertEqual(found.all['1人×6行']['expert_products, Down', 'a'][2:], (600., '計算した下限の 1.5倍'))

    def test_drafts(self):
        """Drafts are a part of a step: what they could save is a share of them and of the step that confirms them."""
        kinds = [['heads', 'a', 1, 100., 0., 10., 'GDDR', 0.]]
        other = [['matrix', 'b', 1, 300., 0., 290., 'GDDR', 0.]]
        some = [self.record('standard, 1 x 1 rows', 1, other, 300.), self.record('standard, 1 x 8 rows', 1, other, 700.), self.record('standard, drafts for 1', 1, kinds, 200.)]
        for records, share in (some, .1), (some[2:], .45):
            found, = waste.left(records, '')
            self.assertEqual([(r[2][0], round(r[1], 3)) for r in found.rows], [('heads', share)])

    def test_over(self):
        """A stage is over when all of it is measured and nothing is left, but for what a measurement has shown to be no use."""
        kinds = [['matrix', 'a', 1, 900., .1, 850., 'GDDR', 0.], ['stuck', 'b', 1, 90., .1, 10., 'GDDR', 0.]]
        some = [self.record(f'standard, {n}', 1, kinds) for n in ('1 row', '4 rows', '8 sequences')]
        plan = '| 所 | 状態 | 手 |\n|---|---|---|\n| `stuck` | {} | the ring |'
        for text, said in (('', ['**1**（手つかず 1）', '**`stuck` 8.0 %（9.0倍、手つかず）**', '', '']), (plan.format('作っている'), ['**1**', '**`stuck` 8.0 %（9.0倍、作っている、根拠なし）**', '', '']),
                           (plan.format('やめた：小さい試験で 90 → 91 us'), ['**終わり**', '', '`stuck`：小さい試験で 90 → 91 us', ''])):
            rows = [[c.strip() for c in r.split('|')[1:-1]] for r in waste.summary(dict(toy=waste.left(some, text)), dict(toy=dict(chunks={'1枚': 0}))).splitlines()[2:]]
            self.assertEqual(rows[0], ['toy', '生成', '1枚', '**1.00**', '1000.00', '1.00' if said[0] == '**終わり**' else '0.92', *said])
            self.assertEqual(rows[1], ['toy', '読み込み', '1枚', '', '', '', '**測っていない**', '', '', ''])
        both = [self.record(f'standard, a chunk of {rows:,} rows of code behind 16,384', cards, kinds) for rows, cards in ((4096, 1), (8192, 4))]     # not the same work
        self.assertEqual([r.split('|')[4].strip() for r in waste.summary(dict(toy=waste.left(both, '')), {}).splitlines()[2:]], ['**1.00**（4,096行）', '**1.00**（8,192行）'])


class Boxes:
    """A card for stuck.py: only what its cores have in L1. Everybody has finished, until runs() says something else."""
    file, base = '/dev/tenstorrent/7', 0x9000

    def __init__(self):
        self.l1, self.pcs = {}, {}
        for i, at in enumerate(stuck.CORES+stuck.DISPATCHER):
            self.l1[at] = l1 = bytearray(0xc000)
            l1[stuck.BOX+stuck.PLACE:stuck.BOX+stuck.PLACE+2] = (i % stuck.WIDE, i//stuck.WIDE) if i < len(stuck.CORES) else (stuck.WIDE, i-len(stuck.CORES))
            l1[stuck.BOX+stuck.MAGIC:stuck.BOX+stuck.MAGIC+4] = stuck.WORKERS[i >= len(stuck.CORES)].to_bytes(4, 'little')

    def runs(self, core, program, slot, flags, codes):
        """codes: {processor: (its code, where in it it stands, or None if it has finished)}."""
        at = stuck.CORES[core]
        l1, box, risc, config = self.l1[at], stuck.BOX, stuck.RISCS.index, stuck.BOX+stuck.LAUNCH+144*slot

        def put(address, *values):
            l1[address:address+4*len(values)] = b''.join(v.to_bytes(4, 'little') for v in values)
        put(box+stuck.SLOT, slot)
        l1[box+stuck.GO+4*slot+3] = stuck.RUNS
        put(config, self.base)
        l1[config+16:config+18] = (32).to_bytes(2, 'little')
        l1[config+24:config+26] = (32+16*len(flags)).to_bytes(2, 'little')
        put(config+108, program, sum(1 << risc(r) for r in codes))
        for i, flag in enumerate(flags):
            put(self.base+32+16*i, flag)
        for r, (code, k) in codes.items():
            start = 0x400*(risc(r)+1)-0x2000                # a recorded program can have its code in front of the rest
            put(config+52+4*risc(r), start & 0xffffffff)
            put(config+72+4*risc(r), len(code))
            l1[self.base+start:self.base+start+len(code)] = code
            if risc(r):
                l1[box+stuck.SYNC+risc(r)-1] = 0x80*(k is not None)
            self.pcs[at, r] = 0x4000 if k is None else self.base+start+k

    def read(self, at, address, size):
        return bytes(self.l1[at][address:address+size])

    def pc(self, at, risc):
        return self.pcs[at, risc]


class Stuck(unittest.TestCase):
    """tools/measure/stuck.py, but for the driver and the compiler: those are in OnCards."""
    def test_visible(self):
        """A run that has all cards of a host gets no list of them."""
        for listed, numbers in ('1', ['1']), ('0,1', ['0', '1']), ('', ['0', '1']):
            with mock.patch.dict('os.environ', TT_VISIBLE_DEVICES=listed), mock.patch('os.listdir', return_value=['by-id', '1', '0']):
                self.assertEqual(stuck.visible(), numbers)

    def test_report(self):
        """Three cores have not finished their kernels, a fourth one only its firmware, and somebody has written over the mailboxes of a fifth one."""
        chip, reader, math = Boxes(), bytes(range(1, 200)), bytes(range(200, 40, -1))
        for core in 12, 13, 14:
            chip.runs(core, 5 << 16 | 77, 3, [1, 0], dict(brisc=(reader, None), ncrisc=(reader, 100 if core < 14 else 40), trisc0=(math, 8), trisc1=(math, None)))
        chip.runs(90, 5 << 16 | 78, 4, [], dict(brisc=(math, None)))
        chip.l1[stuck.CORES[50]][stuck.BOX+stuck.MAGIC] ^= 1
        running, rest, odd = stuck.cores(chip)
        self.assertEqual((rest, odd), (105, ['7-6']))
        self.assertEqual([(core.name, core.program & 0xffff, [*core.code]) for core in running],
                         [(n, 77, ['brisc', 'ncrisc', 'trisc0']) for n in ('12', '13', '14')]+[('90', 78, ['brisc'])])
        self.assertEqual(running[0].flags, {chip.base+32: 1, chip.base+48: 0})
        with tempfile.TemporaryDirectory() as folder:
            for name, code in ('nn_other', reader[::-1]), ('nn_reader', reader), ('nn_before', reader):
                place = Path(folder, 'key/kernels', name, '123/ncrisc')
                place.mkdir(parents=True)
                (place/'ncrisc.elf.xip.elf').write_bytes(elf(code[:180], code[180:]))
                if name == 'nn_before':                     # an earlier version, that this process has not loaded
                    os.utime(place/'ncrisc.elf.xip.elf', (1e9, 1e9))
            frames = [('/job/rapidtt/kernels/nn_reader.cpp', 7), ('/job/rapidtt/kernels/nn_io.hpp', 63), ('/x/tt_metal/hw/inc/api/dataflow/dataflow_api.h', 9)]

            class Lines:
                exact = True

                def __init__(self, path, home, place):
                    self.name = path.split('/')[-4]

                def of(self, offsets):
                    return {k: frames if k == 100 else frames[:1] for k in offsets}
            with mock.patch.object(stuck, 'Lines', Lines), mock.patch.object(stuck, 'noted', lambda numbers: {77: 'generic_op  x.py:3  self.first.step(x)'}):
                said = stuck.look(chip, None, [folder])
        self.assertEqual([' '.join(line.split()) for line in said.splitlines() if line and not line.startswith('|--')], [
            '### /dev/tenstorrent/7: 4 of 109 cores have not finished',
            'The mailboxes of 1 cores make no sense, as if somebody had written over them: 7-6.',
            'program 77: generic_op x.py:3 self.first.step(x)',
            '| cores | processor | kernel | is at | which |',
            '| 1 | NCRISC | nn_reader | nn_reader.cpp:7 | 14 |',
            '| 2 | NCRISC | nn_reader | nn_reader.cpp:7 > nn_io.hpp:63 in dataflow_api.h:9 | 12-13 |',
            '| 3 | TRISC0 | not among the compiled ones | byte 8 of 160 | 12-14 |',
            'Semaphores: 0: 1 on 12-14; 1: 0 on 12-14.',
            'program 78: nobody has noted the line that sent it',
            'All kernels have finished, but not the firmware.'])

    def test_noc(self):
        """Even the second of two failed reads must not lead to reading all remaining cores. A memory word of all ones need not mean a failure."""
        at = niu.PLACES[-1]
        with mock.patch.object(stuck.Chip, '__init__', return_value=None), mock.patch.object(niu, 'Window', side_effect=[mock.MagicMock(), mock.MagicMock()]) as window:
            chip = niu.Probe(7, None)
            chip.file = 'card'
            for call in window.call_args_list:
                self.assertEqual(call.kwargs, dict(noc=1, cores=niu.PLACES))
            word = chip.regs.words.__getitem__
            word.side_effect = [0xffffffff, 0xffffffff]
            with self.assertRaisesRegex(OSError, 'NoC 1 did not answer twice'):
                niu.report(chip, 3)
            self.assertEqual(word.call_count, 2)
            chip.regs.to.assert_called_once_with(0)
            word.side_effect = None
            word.return_value = 1
            chip.memory.words.__getitem__.side_effect = [0x04030201, 0xffffffff]
            self.assertEqual(chip.read(at, 0x122, 5), b'\x03\x04\xff\xff\xff')
            chip.write(at, probe.SELECT, probe.PC['brisc'])
            chip.regs.words.__setitem__.assert_called_once_with((probe.SELECT-around.REGISTERS)//4, probe.PC['brisc'])

    def test_endpoints(self):
        """NoC 1 reads the other port. An atomic addresses the DRISC through TARG, a write through RET. A multicast is not a bank transfer."""
        def register(at, address):
            noc, offset = divmod(address-niu.BASE, niu.STRIDE)
            buf, word = divmod(offset, niu.BUFFER)
            if at != niu.PLACES[-1]:
                return 0
            if noc:
                return {8: 0x351, 28: 0x2090, 32: 16384}.get(word, 0)
            return {8: 0x351, 20: 0x391, 28: (0x2092, 0x2082, 0x2091, 0x80b2)[buf], 32: 64, 64: int(buf == 0)}.get(word, 0)
        chip = types.SimpleNamespace(file='card', register=register)
        said = ' '.join(niu.report(chip, 2).split())
        for line in ('| 0 | 17 | 13 | 0 | 0 | 0 | 0 | 2 | 0 |', '| 0 | 17 | 13 | 1 | 8 | 0 | 0 | 0 | 0 |', '| 0 | 17 | 14 | 0 | 0 | 2 | 2 | 0 | 2 |'):
            self.assertIn(line, said)
        self.assertIn('| 119 | 0 | 0 | 0 | 0 | 351 | 0 | 0 | 391 | 0 | 2092 | 40 |', ' '.join(niu.report(chip).split()))

    def test_quiet(self):
        """All cores have finished: whoever the host waits for is somebody else."""
        self.assertIn('### /dev/tenstorrent/7: 0 of 110 cores have not finished\n\nSo nobody computes.', stuck.look(Boxes(), None, []))


class Around(unittest.TestCase):
    """What tools/measure/around.py makes of its samples. How it gets them is in OnCards."""
    CODE = bytes(range(200))*3                              # of all kernels, and what is known of it

    @classmethod
    def samples(cls, first, seed=0, n=100000):
        """Of a card with two programs: number 7 on all cores for `first` of the time, and number 8 on ten of them, where only one core has more to do."""
        rng = np.random.default_rng(seed)
        core, what = rng.integers(0, 110, n), rng.integers(0, 9, n)
        number = np.where((rng.random(n) < first) | (core > 9), 7, 8)
        runs = (number == 8) | (rng.random(n) < first)
        value = np.where(what < 5, 0x9000+0x800*what+4*rng.integers(0, 2, n), 0)+0x4000*(number == 8)*(what < 5)
        other = (number == 8) & (what == 1) & (core != 3)   # its kernel on that processor is done
        value[other] = around.FIRMWARE['ncrisc'][5]
        words = [x.astype(np.uint64) << np.uint64(k) for x, k in ((value, 0), (number, 32), (core, 48), (what, 55), (runs, 59))]
        marks = {k: cls.CODE[k:k+64] for k in (128, 288, 448)}
        groups = {i: [(0x9000+0x800*r+0x4000*i, len(cls.CODE), marks) for r in range(5)] for i in range(2)}
        return sum(words), dict(seconds=2., of={(7+i, c): i for i in range(2) for c in range(110)}, groups=groups)

    def test_learn(self):
        """What the message says that starts a program: where its code is, which can be in front of the rest, and nothing of a processor without a kernel. And which
        circular buffers it has: what is behind the message about them has to make sense."""
        memory = (ctypes.c_uint32*(1 << 19))()
        sampler = types.SimpleNamespace(memory=types.SimpleNamespace(base=ctypes.addressof(memory), to=lambda core: None), l1=types.SimpleNamespace(words=memory), groups={}, of={}, trouble={},
                                        held={}, tables={}, buffers=lambda *what: around.Sampler.buffers(sampler, *what))
        two = (0, 0x20000, 4096, 2, 2048), (2, 0x21000, 32*576, 32, 576)

        def learn(number, starts, sizes, used=0):           # the core is done already
            words, at = [0xb000, *5*[7], 0x400, *6*[7], *(k & 0xffffffff for k in starts), *sizes, 7, 0b101, 0, 7, number, used, *4*[7]], (stuck.BOX+stuck.LAUNCH+2*stuck.SIZES['launch'])//4
            memory[at:at+len(words)] = words
            for i, *row in two:
                memory[(0xb400+16*i)//4:(0xb400+16*i)//4+4] = row
            return around.Sampler.learn(sampler, 5, 77, 2, 0b10011)
        starts, sizes = (-0x1000, 0x200, 1 << 31, 1 << 31, 0x800), (600, 1000, 1 << 31, 5, 64)
        index, code = learn(77, starts, sizes)
        self.assertEqual([(at, size) for at, size, _ in code if size], [(0xa000, 600), (0xb200, 1000), (0xb800, 64)])
        self.assertIs(sampler.of[77, 5], learn(77, starts, sizes))
        self.assertEqual((sampler.held, sampler.tables), ({(77, 5): (0, [0, 2])}, {two: 0}))
        for number, bad, long in (78, starts, sizes), (77, (-0xb000, *starts[1:]), sizes), (77, (-0xb001, *starts[1:]), sizes), (77, starts, (2 << 20, *sizes[1:])):
            self.assertIsNone(learn(number, bad, long))

    def test_report(self):
        class Lines:
            exact = True

            def __init__(self, path, home, folder):
                self.name = path.split('/')[-4]

            def of(self, offsets):
                return {k: [('/j/rapidtt/kernels/nn_part.cpp', 10+k), ('/j/rapidtt/kernels/nn_io.hpp', 63)] for k in offsets}
        with tempfile.TemporaryDirectory() as folder:
            for risc in stuck.RISCS:
                for name, code in ('nn_other', self.CODE[::-1]), ('nn_part', self.CODE), ('nn_before', self.CODE):
                    place = Path(folder, 'key/kernels', name, '123', risc)
                    place.mkdir(parents=True)
                    (place/f'{risc}.elf.xip.elf').write_bytes(elf(code[:480], code[480:]))
                    if name == 'nn_before':
                        os.utime(place/f'{risc}.elf.xip.elf', (1e9, 1e9))
            names = [{7: 'generic_op  self.first(x)', 8: 'generic_op  self.second(x)'}]*2
            with mock.patch.object(around, 'Lines', Lines), mock.patch.object(around, 'kernels', lambda: [folder]), mock.patch.dict(around.KNOWN, clear=True):
                with mock.patch('importlib.util.find_spec', lambda name: types.SimpleNamespace(origin='/runtime/ttnn/__init__.py')):
                    found, text = around.report('known', [self.samples(.3), self.samples(.6, 1)], names, wall=1000., first=2)
        self.assertEqual([(card, [e['line'] for e in some]) for card, some in found], [(2, [names[0][8], names[0][7]]), (3, [names[0][7], names[0][8]])])
        self.assertEqual({tuple(e['kernels']) for _, some in found for e in some}, {('nn_part',)})
        first, second = ([c.strip() for c in line.split('|')[1:-1]] for line in text.splitlines() if line.startswith(('|   1', '|   2')))
        self.assertAlmostEqual(float(first[3]), 700, delta=80)
        self.assertGreater(float(first[4]), float(first[5]))
        self.assertEqual((first[6][:3], second[6][:3]), ('2: ', '3: '))                       # the card where it takes the longest
        self.assertRegex(first[7], r'nn_part.cpp:1[04] > nn_io.hpp:63 5\d')
        e = next(e for _, some in found for e in some if e['line'] == names[0][8])
        self.assertEqual([around.few(map(str, np.flatnonzero(by > .5))) for at, by in e['where']['ncrisc'].items() if at == around.DONE], ['0-2, 4-9'])
        self.assertEqual(e['state']['math'], 0)

    def test_short(self):
        self.assertEqual(around.short('a.cpp:1 > b.hpp:2 > c.hpp:3 > d.hpp:4  `x > 1`  in e.h:5'), '… > b.hpp:2 > c.hpp:3 > d.hpp:4  `x > 1`  in e.h:5')
        self.assertEqual(around.short('a.cpp:1  `x`'), 'a.cpp:1  `x`')


class Zoom(unittest.TestCase):
    def test_program(self):
        from tools.measure.zoom import Zoom
        # Same source twice per step. A sample of the first outside it must not make its core the last.
        core = np.array([2, 2, 3, 3, 4, 2, 2])
        values = np.array([0, 0, 1, 1, 1, 0, 0])
        f = dict(core=core, what=values, value=values, number=values, runs=np.ones(7, bool))
        card = types.SimpleNamespace(rows=np.array([[0, 10, 13], [1, 14, 17], [0, 40, 43], [1, 44, 47]]), mhz=1, card=0, f=f,
                                     names={0: 'the same', 1: 'the same'}, info={'kernels': {'0': ['a'], '1': ['a']}}, path=Path('job/tttools/r0/flow-0-c0.npz'),
                                     shapes=lambda: {'1 x 1': ([0, 1], [(0, 0), (1, 2)])}, sites={(0, 0, 0): ('data', [3], 'line'), (0, 1, 1): ('noc', [], 'wait')},
                                     raw=np.array([10, 12, 14, 16, 44, 42, 44]), row=np.array([0, 0, 1, 1, 2, 2, 3]), group=np.zeros((2, 5), int), long=np.ones(7))
        folder = self.enterContext(tempfile.TemporaryDirectory())
        card.path = Path(folder)/'tttools/r0/flow-0-c0.npz'
        card.path.parent.mkdir(parents=True)
        card.info['dispatchers'] = [dict(name='cq_dispatch', risc='brisc', at=[14, 2], sites={'9000': 'cq.cpp:10'})]
        np.savez(card.path, fpu=np.array([[11, 2, 4, 3], [12, 2, 0, 12]]), dispatch=np.array([[9, 0, 9000]]))
        args = types.SimpleNamespace(core=None, peer=None, pool=False, us=1, lead=2)
        one = Zoom(card, '1 x 1', 1, args)
        self.assertEqual(one.core, 2)
        self.assertEqual(one.data[1]['2 FPU'][1], '稼働 75.0 %')
        self.assertEqual(one.data[-1]['cq_dispatch brisc（14,2）'][1], 'cq.cpp:10')
        self.assertEqual(one.data[2]['2 BRISC'][1:], ['line', 'データ待ち（空） CB 3', '標本 2/2'])
        self.assertNotIn('3 NCRISC', one.data[2])
        args.pool, args.peer = True, 3
        both = Zoom(card, '1 x 1', 1, args)
        self.assertEqual(both.data[2]['3 NCRISC'][1], 'wait')
        self.assertIn('受付 100 %', both.data[2]['3 NoC 待ち'][2])
        with self.assertRaises(ValueError):
            Zoom(card, '1 x 1', 0, args)


    def test_visit_bias(self):
        from tools.measure.meters import clocks, fpu, waiting
        phase = np.r_[np.arange(16)/16, np.arange(16)/16, np.full(32, .95)]
        sample = np.stack([np.zeros_like(phase), np.ones_like(phase), (phase < .5)], axis=1)
        self.assertEqual(fpu(phase, sample), (.5, 2, 34))
        self.assertIsNone(fpu(phase[1:], sample[1:]))
        self.assertEqual(clocks(np.array([2**32-1, 5, 8]), 2**32-20).tolist(), [2**32-1, 2**32+5, 2**32+8])
        self.assertEqual(waiting('cq_common.hpp:513 > cq_common.hpp:62  `int32_t diff = a - b;`'), '下流のページの空き')


class Fpu(unittest.TestCase):
    """tools/measure/fpu.py, on what flow.py would have kept of cards whose clocks do not agree."""
    @staticmethod
    def card(number, programs, steps, mhz, clock, host='r0'):
        """programs: [(name, [(begin, end) in each step, in us])]. clock: us -> what this card says then."""
        rows = [(n, *(int(1000+mhz*clock(t)) for t in times[k])) for k in range(steps) for n, (_, times) in enumerate(programs)]
        numbers, last = tuple(range(len(programs))), rows[-1][2]
        return types.SimpleNamespace(card=number, mhz=mhz, rows=np.array(rows), path=Path(host)/'flow-0-c0.npz', names={n: name for n, (name, _) in enumerate(programs)},
                                     info=dict(kernels={}, both=[(5*10**9, 1000), (5*10**9+round((last-1000)/mhz*1e3), last & 0xffffffff)], seconds=(last-1000)/mhz/1e6),
                                     shapes=lambda: {'1 x 1': (numbers, [(k, k*len(programs)) for k in range(steps)])})

    def way(self, cards):
        way = fpu.Way(cards, '1 x 1')
        self.assertIn('道すじ', way.text())
        return way

    def test_together(self):
        """All cards add up at the same time. The way leads over the card that came last to it: here the second one, and behind it the first."""
        steps, at, some = 30, np.arange(30)*100., []
        for card, (a, b) in enumerate(((10, 40), (30, 15))):
            times = [(0, a), (a, 40), (41, 41+b), (81, 85)]
            some.append(self.card(card, [(name, [(t+x, t+y) for t in at]) for name, (x, y) in zip(('generic_op  a.py:1  x', 'all_gather  a.py:2  y', 'generic_op  a.py:3  z', 'generic_op  a.py:4  end'), times)],
                                  steps, (1350, 1200)[card], lambda t, card=card: t+card*(7e5+20*np.sin(t/50))))
        way = self.way(some)
        self.assertAlmostEqual(way.all, 100, delta=3)
        self.assertAlmostEqual(way.waits[0], 20, delta=2)
        self.assertAlmostEqual(way.waits[1], 0, delta=1)
        self.assertAlmostEqual(way.us['generic_op  a.py:1  x'], 30, delta=2)
        self.assertAlmostEqual(way.us['all_gather  a.py:2  y'], 10, delta=2)

    def test_apart(self):
        """V4.1: the first card computes 100 us and sends, the other one computes 200 us with that and sends back. Its clock runs ahead, and not evenly."""
        steps, at = 400, np.arange(400)*320.
        first = [('crush  attention  a.py:1  f(x)', 0, 100), ('direct_send  attention  a.py:2  there(x)', 100, 105), ('direct_wait  sum  a.py:3  back(y)', 106, 314)]
        second = [('direct_wait  attention  a.py:2  there(x)', 0, 106), ('expert_products, Down  experts  a.py:9  g(x)', 107, 307), ('direct_send  sum  a.py:3  back(y)', 308, 313)]
        cards = [self.card(card, [(name, [(t+x, t+y) for t in at]) for name, x, y in some], steps, 1350, lambda t, card=card: t+card*(90+40*np.sin(t/2e4)), ('r0', 'r1')[card])
                 for card, some in enumerate((first, second))]
        way = self.way(cards)
        self.assertAlmostEqual(way.all, 320, delta=2)
        self.assertAlmostEqual(way.us['crush  attention  a.py:1  f(x)'], 100, delta=3)
        self.assertAlmostEqual(way.us['expert_products, Down  experts  a.py:9  g(x)'], 200, delta=3)
        self.assertAlmostEqual(way.on[0], 105, delta=8)
        self.assertAlmostEqual(way.on[1], 210, delta=8)
        self.assertAlmostEqual(way.waits[1], 106, delta=2)

    def test_groups(self):
        """Cards with the same programs are apart if they need another time for them."""
        cards = [self.card(i, [('generic_op  a.py:1  x', [(100*k, 100*k+took) for k in range(5)])], 5, 1350, lambda t: t) for i, took in enumerate((50, 51, 80, 50))]
        self.assertEqual([[c.card for c in some] for some in fpu.groups(cards, '1 x 1')], [[0, 1, 3], [2]])

    def test_difference(self):
        fed = [types.SimpleNamespace(rows=[dict(title=f'`nn_x` a.py:{line} > b.py:7', ms=ms, fpu=f, data=.5, room=0., works=.9)]) for line, ms, f in ((3, 2., .1), (8, 1.25, .4))]
        self.assertIn('| `nn_x` a.py > b.py | 2.00 → 1.25 | -0.75 | 10 → 40', ' '.join(fpu.difference(*fed).split()).replace(' |', ' |'))
        self.assertEqual(fpu.speed('8 x 1', 6560.), '1,220 トークン/秒')


class OnCards(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)

    def recorded(self, run):
        tt, mesh = self.cards.tt, self.cards.mesh
        run()
        tid = tt.begin_trace_capture(mesh, cq_id=0)
        run()
        tt.end_trace_capture(mesh, tid, cq_id=0)
        self.addCleanup(tt.release_trace, mesh, tid)
        return lambda: tt.execute_trace(mesh, tid, cq_id=0, blocking=False)

    def test_known_lengths(self):
        """Programs that wait for 10, 20 and 5 us: they are found with these lengths, and the sum is the time of the step."""
        from rapidtt.nn.launch import Launch
        c, tt = self.cards, self.cards.tt
        x = c.put(np.zeros((1, 1, 32, 1024), 'f'), tt.bfloat16)

        def wait(us):
            p = Launch(c)
            p.move('../../tests/measure_wait', p.all, clocks=us*US)
            p.run(x, x)

        def step():
            for _ in range(6):
                wait(10)
                wait(20)
                y = c.sum(tt.add(x, x))
            wait(5)
            return y
        found = measure.step(c, 'waiting', self.recorded(step), times=200)
        if found and measure.PASS == 'lines':               # the programs that wait lose the most time: their processor is in the line that waits
            long = [x['lines']['brisc']['middle'] for x in found['looked'] if x['program'] in (0, 1)]
            self.assertEqual(len(long), 2)
            for seen in long:
                there = sum(n for _, at, n in seen['lines'] if at == 'measure_wait.cpp:6')
                self.assertGreater(there, .95*seen['kernel'], seen)
            names = [p['name'] for p in look.read('time', 'waiting')['programs']]
            for m in found['moved']:
                for card in m['cards']:
                    if names[m['first']] == 'measure_wait':     # the dispatcher reads its commands: 1 kB on a card, 6 kB on each of two
                        self.assertLess(max(card['read'], card['wrote'], sum(card['links'])), 1e4)
                    if names[m['first']].startswith('all_reduce'):      # 64 kB to each neighbour, in two halves, and a head for every packet
                        self.assertEqual(m['programs'], 2*c.n//2)
                        self.assertAlmostEqual(sum(card['links'])/(65536*c.n//2), 1.1, delta=.05)
            for x in found['looked']:                       # what is not in the firmware is in a line that is known
                if names[x['program']] == 'measure_wait':
                    for seen in (seen for cores in x['lines'].values() for seen in cores.values()):
                        self.assertLess(seen['other'], .02*(seen['kernel']+seen['firmware']), seen)
        if found is None or measure.PASS != 'time':
            return
        waits = [[p for p in found.programs if f'wait({n})' in p.line] for n in (10, 20, 5)]
        self.assertEqual([len(w) for w in waits], [6, 6, 1])
        ten, twenty, five = (np.mean([p.clocks for p in w], 0) for w in waits)
        for card in range(c.per_host):
            self.assertAlmostEqual(twenty[card]-ten[card], 10*US, delta=20)
            self.assertAlmostEqual(ten[card]-five[card], 5*US, delta=20)
            self.assertAlmostEqual(five[card], 5*US+floors.LAUNCH, delta=30)
            self.assertLess(abs(sum(p.time[card]+p.gap[card] for p in found.programs)/found.heard-1), .01)
        self.assertLess(abs(found.heard/found.wall-1), .02)

    def test_late(self):
        """The tables take one host longer than a card waits for the cards of the other one, 15 s. Both go on together."""
        if self.cards.hosts == 1:
            self.skipTest('one host waits for nobody')
        c, report = self.cards, around.report
        x = c.put(np.zeros((1, 1, 32, 1024), 'f'), c.tt.bfloat16)
        run = self.recorded(lambda: c.sum(c.tt.add(x, x)))

        def late(*args, **kw):
            time.sleep(20*c.rank)
            return report(*args, **kw)
        with mock.patch.object(around, 'report', late):
            for name in 'first', 'second':
                measure.step(c, name, run, times=200)

    def test_cores(self):
        """All cores, seen from beside while programs of known lengths run: which line each processor is at, and how long each program takes. The programs do
        not take longer for that."""
        from rapidtt.nn.launch import Launch
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.skipTest('nobody but the simulator sees its cards')
        c, tt = self.cards, self.cards.tt
        x = c.put(np.zeros((1, 1, 32, 1024), 'f'), tt.bfloat16)

        def wait(us, cores):
            p = Launch(c)
            p.move('../../tests/measure_wait', cores, clocks=us*US)
            p.run(x, x)

        def step():
            wait(10, range(110))
            wait(20, range(110))
            wait(40, range(50, 60))
            return tt.matmul(x, tt.transpose(x, -2, -1))
        run = self.recorded(step)

        def timed(times):
            start = time.perf_counter()
            for _ in range(times):
                run()
            tt.synchronize_device(c.mesh)
            return (time.perf_counter()-start)/times*1e6
        timed(1000)
        before = timed(20000)
        with measure.cores(c, 'programs of known lengths', steps=60000) as seen:
            during = timed(60000)
        after = timed(20000)
        print(f'{before:.2f} us a step, {during:.2f} while somebody looks, {after:.2f} after that', file=sys.stderr)
        self.assertLess(abs(2*during/(before+after)-1), .01)
        for _, entries in seen['cards']:
            ten, twenty, forty = (next(e for e in entries if f'wait({n}, ' in e['line']) for n in (10, 20, 40))
            self.assertEqual([(e['share'] > 0).sum() for e in (ten, twenty, forty)], [110, 110, 10])
            for e, length in (ten, 10), (twenty, 20), (forty, 40):
                there = e['share'] > 0
                line = sum(by for at, by in e['where']['brisc'].items() if at.startswith('measure_wait.cpp:6'))
                self.assertGreater(line[there].min(), 1-4/length)           # the firmware needs 1.5 us around a kernel
                self.assertAlmostEqual(np.median(e['share'][there])*during, length+1, delta=1+.08*length)
                self.assertLess(e['share'][there].std()/e['share'][there].mean(), .12)

    def test_stuck(self):
        """Some cores wait for a flag that nobody raises. What TT-Metal runs when it gives up says which ones, for what, and at which line. Then the flag
        is raised by hand, so that the card can go on. The same for a recording, whose kernels are at other places."""
        from rapidtt.nn.cards import Recording
        from rapidtt.nn.launch import Launch
        c, tt = self.cards, self.cards.tt
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.skipTest('nobody but the simulator sees its cards')
        x, some = c.put(np.zeros((1, 1, 32, 1024), 'f'), tt.bfloat16), range(3, 8)
        p = Launch(c)
        p.semaphore(1)
        p.buffer(0, some, 'bfp8', pages=1)
        p.move('../../tests/measure_stuck', some, noc=1)
        p.compute('../../tests/measure_stuck', some)

        def run():
            p.run(x, x)                                     # here
        here = next(line for line, text in enumerate(Path(__file__).read_text().splitlines(), 1) if text.endswith('p.run(x, x)                                     # here'))
        for kind in 'sent', 'recorded':
            run() if kind == 'sent' else Recording(c, run).run()
            said = subprocess.run(os.environ['TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE'], shell=True, capture_output=True, text=True).stderr
            print(kind, said, file=sys.stderr)
            for number in os.environ['TT_VISIBLE_DEVICES'].split(','):
                chip = stuck.Chip(number, Path(tt.__file__).parent)
                for core in (core for core in stuck.cores(chip)[0] if core.name != 'dispatcher'):
                    for address, value in core.flags.items():
                        chip.write(core.at, address, value+1)
            tt.synchronize_device(c.mesh)
            with self.subTest(kind):
                self.assertEqual(said.count(f': 5 of {len(p.all)} cores have not finished'), c.per_host)
                self.assertEqual(said.count('via NoC 1: 120 cores, scans: 1'), c.per_host)
                for text in ('| 5 | NCRISC | measure_stuck | measure_stuck.cpp:16 > nn_io.hpp:63  `while (static_cast<int32_t>(*flag-value) < 0);` | 3-7 |',
                             '| 5 | TRISC0 | measure_stuck | measure_stuck.cpp:8  `cb_wait_front(0, 1);`', f'test_measure.py:{here}', 'Semaphores: 0: 1 on 3-7.'):
                    self.assertEqual(' '.join(said.split()).count(' '.join(text.split())), c.per_host, text)

    def test_left(self):
        """Kernels that end before all is done are found, each with what it has left, and so is the kernel behind that gets the rest of it. Only in the pass
        left: with TT-Metal as it is, the latter would wait for ever."""
        from rapidtt.nn.launch import Launch
        if measure.PASS != 'left':
            self.skipTest('the cards would stand still')
        c, some = self.cards, range(10)
        x = c.put(np.zeros((1, 1, 32, 1024), 'f'), c.tt.bfloat16)

        def send(kernel, **constants):
            p = Launch(c)
            p.semaphore()
            p.buffer(0, some, 'bfp8', pages=1, page=16384)
            p.move(f'../../tests/{kernel}', some, noc=1, **constants)
            p.run(x, x)
        for leaves in range(5):
            run = self.recorded(lambda: (send('measure_left', leaves=leaves), send('measure_next')))
            for _ in range(9):
                run()
        c.tt.synchronize_device(c.mesh)
        if 'RAPIDTT_SIMULATED' in os.environ:
            return
        names, reads, gone, there, atomics = left.numbers(['measure_left', 'measure_next']), 1, 2, 4, 8
        for chip in left.chips():
            late = 0
            for i in some:
                seats = {names[s.name]: s for s in left.seats(('', i), chip.read(stuck.CORES[i], left.PLACE, left.HEAD+2*left.SEATS*left.SEAT)) if s.name in names}
                first, behind = seats['measure_left'], seats['measure_next']
                self.assertEqual((first.runs, behind.runs, first.nocs, first.place[2]), (50, 50, 2, 1))
                self.assertEqual((first.left, first.nobody, first.asks), (reads+gone+there+atomics, reads+gone+there+atomics, reads+gone+there+atomics+32))
                self.assertEqual([first.counts[k] for k in (0, 1, 3)], [10, 10, 10])
                self.assertGreater(first.counts[2], 10)
                self.assertEqual((behind.left, behind.nobody, behind.asks, behind.before), (0, 0, reads, 1 << first.index))
                self.assertIn((behind.late, behind.prior), ((reads, 1+first.index), (0, 0)))
                late += behind.lates
            self.assertGreater(late, 50)                    # of 100 times that the reads were left: 78 when it was measured

    def test_products(self):
        """What a product of known size takes from the FPU, clock by clock, and from the GDDR."""
        c, tt = self.cards, self.cards.tt
        rows, inputs, outputs = 256, 2048, 4096
        a, b = c.put(np.ones((1, 1, rows, inputs), 'f'), tt.bfloat16), c.put(np.ones((1, 1, inputs, outputs), 'f'), tt.bfloat8_b)
        tiles, read, wrote = rows*inputs*outputs//32**3, rows*inputs//1024*2048+inputs*outputs//1024*1088, rows*outputs//1024*2048
        for fidelity, phases, together in ('LoFi', 1, True), ('HiFi2', 2, True), ('HiFi4', 4, True), ('LoFi', 1, False), ('HiFi2', 2, False):
            # TT-NN takes the inputs in 32 parts. The FPU copies the partial sums back to DST, 8 clocks for a tile, before each part but the first, or
            # before the last one only, if the packer adds them up in L1 (`together`; bmm_large_block_zm_fused_bias_activation.cpp).
            config = tt.init_device_compute_kernel_config(c.mesh.arch(), math_fidelity=getattr(tt.MathFidelity, fidelity), math_approx_mode=False,
                                                          fp32_dest_acc_en=False, packer_l1_acc=together)
            found = measure.program(c, f'product, {fidelity}'+', sums in DST'*(not together), lambda: tt.matmul(a, b, compute_kernel_config=config),
                                    reads=read, writes=wrote, macs=rows*inputs*outputs, fidelity=fidelity)
            if found is None:                               # in the simulator
                return
            if measure.PASS == 'counters':
                for card in found['programs'][0]:
                    self.assertEqual(card['math']['fpu'], tiles*16*phases+(1 if together else 31)*rows*outputs//1024*8)
            if measure.PASS == 'lines':
                for card in found['moved'][0]['cards']:
                    self.assertAlmostEqual(card['read']/read, 1, delta=.02)
                    self.assertAlmostEqual(card['wrote']/wrote, 1, delta=.02)

    def test_slow_clock(self):
        """Three seconds of nothing but products, and the card has lowered its clock. The programs still take as many clocks, and the times add up."""
        from tests.test_card_clock import Clock
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.skipTest('a simulated card has no clock')
        run, _ = Clock.products(self, 'HiFi4', 110)
        cold, hot = (measure.program(self.cards, f'products, {name}', run, times=48, warm=n) for name, n in (('cold', 3), ('hot', 3500)))
        if measure.PASS == 'time':
            for card in range(self.cards.per_host):
                self.assertGreater(cold.mhz[card], 1300)
                self.assertLess(hot.mhz[card], 1100)
                self.assertAlmostEqual(hot.programs[0].clocks[card]/cold.programs[0].clocks[card], 1, delta=.01)
                self.assertLess(abs((hot.programs[0].time[card]+hot.programs[0].gap[card])/hot.heard-1), .01)

    def test_matrix(self):
        """A program of our own kernels: 8 rows times a matrix as large as those of a model."""
        from rapidtt.nn.matrix import Matrix
        from rapidtt.nn.weights import Weights, Writer
        from tests.test_nn_matrix import large, put
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.skipTest('too large')
        c, inputs, outputs = self.cards, 4096, 14080
        with tempfile.TemporaryDirectory() as folder:
            writer = Writer(Path(folder)/'set', {})
            large(writer, np.random.default_rng(0), 'w', inputs, outputs)
            writer.close()
            net = Matrix(c, Weights(Path(folder)/'set'), 'w')
        x, needs = put(c, [np.zeros((8, inputs), 'f')]*c.n), measure.product(8, inputs, outputs, 'bfp4', 'HiFi4', cards=c.n)
        found = measure.program(c, 'matrix, 8 rows', lambda: net.step(x), **needs)
        if measure.PASS == 'counters':                      # an MVMUL of 8 rows for each quarter of a tile and phase
            for card in found['programs'][0]:
                self.assertAlmostEqual(card['math']['fpu']/(needs['macs']/2048*4), 1, delta=.01)
        if measure.PASS == 'lines':
            for card in found['moved'][0]['cards']:
                self.assertAlmostEqual(card['read']/needs['reads'], 1, delta=.02)

    def test_threads(self):
        """What a thread reads from the RAM: 512 MB once, sixteen times as much as the cache can keep."""
        x = np.ones(64 << 20)
        with ThreadPoolExecutor(1, 'reads') as pool:
            pool.submit(int).result()                       # now there is a thread
            with host.Watch() as seen:
                start = time.perf_counter()
                pool.submit(x.sum).result()
                rate = x.nbytes/(time.perf_counter()-start)/1e9
        rows = {who: rate for _, rate, who in seen.rows}
        print(f'\n{table.host(seen.rows)}\nknown: {rate:.2f} GB/s')
        self.assertAlmostEqual(rows['reads_0']/rate, 1, delta=.05)

    def test_host(self):
        """The RAM of the host, read by a program that says how much it reads."""
        from rapidtt.nn.launch import Launch
        from rapidtt.weight_dma import DMASegments
        c, size = self.cards, 4 << 20
        if c.n > 1 or 'RAPIDTT_SIMULATED' in os.environ:
            self.skipTest('it needs a card')
        memory = DMASegments(c.tt, types.SimpleNamespace(get_device_ids=c.mesh.get_device_ids), [size], 0)
        self.addCleanup(memory.close)
        memory.add(0, 0, np.zeros(size, np.uint8))
        x, p = c.put(np.zeros((1, 1, 32, 32), 'f'), c.tt.bfloat16), Launch(c)
        p.buffer(0, range(4), 'uint32', 1, page=8*16384)
        p.move('../../tests/measure_host', range(4), args=lambda i: [i],
               common=[*memory.table[0, :2], size, size//16384, 16384, 8, 4, size//16384, 16384, size, 1, 0])
        found = measure.program(c, 'RAM of the host', lambda: p.run(x, x), host=size)
        if measure.PASS == 'lines':
            self.assertAlmostEqual(found['moved'][0]['cards'][0]['host']/size, 1, delta=.01)

    def test_engine(self):
        """A step of an engine with what the host does for it, one table after the other: the engine has recorded its steps, and nothing that the tool
        does may get into their way."""
        from rapidtt.v41.reference_model import Sequence
        from rapidtt.nn.engine import StepEngine
        from rapidtt.nn.link import MeshLink
        from rapidtt.link import Alone
        from tests.nn_small import Small
        c = self.cards
        e = StepEngine(c, MeshLink(c, None, None) if c.hosts > 1 else Alone(), Small, None, slots=2, pool_tokens=1 << 16)
        s = Sequence()
        e.reserve([s])
        for n in (1, 8, 1):
            e.paged_kv.allocate_for_slot(e.slots[s], len(s.tokens)+400*n)
            found = measure.step(c, f'the small model, {n} rows', lambda: e.run([s], [[5]*n], True), times=100)
            if measure.PASS == 'time':
                self.assertEqual(len(found.programs[0].time), c.per_host)
        e.close()


if __name__ == '__main__':
    unittest.main()
