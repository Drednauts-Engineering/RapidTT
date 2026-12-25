"""What decides how fast a card reads the RAM of its host:
bin/rapidtt python -m tests.on_cards tests.test_speed_host_card.Speed.test_quiet --cards 2

It opens all cards of the host (--cards), so that nobody else works there, and uses the first one. One thing at a time is changed, and all the others stay as
they are in BASE. The kinds are measured in turn, round after round, so that what else happens on the host meanwhile hits all of them alike. Each
number is GB/s, by the clock of the host, over 5 ms or more. It asserts nothing about them."""
from collections import defaultdict
import ctypes
import json
import mmap
import os
from pathlib import Path
import signal
import subprocess
import time
import unittest

import numpy as np

from rapidtt import weight_dma
from tests import on_cards
from tools.measure import host

MB, HUGE, GIGA = 1 << 20, 2 << 20, 1 << 30
# A run reads much more than the IOMMU can remember pages of 4 KiB, as it is with 100 GB of experts.
# matrix: from one to the next, and each: its pieces. Without them all is one matrix. turn: how many are read in turn. See measure_host.cpp.
# useful: the part of the bytes that counts.
BASE = dict(where='100 % a', size=128*MB, burst=16384, together=8, cores=(0, 1, 2, 3), step=16384, start=0, each=0, matrix=0, turn=1, dictionary=0,
            useful=1, queued=2)
LONG = dict(size=480*MB, queued=1)
ALL = tuple(range(110))
MATRIX, WORD = 1440*1792+1024, 1024                         # of an expert of DeepSeek V4.1 in the RAM: its pages and, behind them, its dictionary


def stripes(count, together):
    """How V4.1 reads its experts: all cores take a stripe of a matrix each, and with it the dictionary of the matrix, which does not count here."""
    burst = (MATRIX-WORD)//count
    return dict(cores=ALL, each=count, burst=burst, step=burst, matrix=MATRIX, together=together, dictionary=WORD, size=190*count*burst, queued=1)


GATE, DOWN = stripes(72, 2), stripes(160, 4)                # of 20 and 9 pages. GATE: also Up
ROUNDS = 7
SPIN = 'sh', '-c', 'while :; do :; done'
FILL = 'dd', 'if=/dev/zero', 'of=/dev/null', 'bs=64M'        # writes 64 MB of RAM again and again
MADV_HUGEPAGE, MADV_NOHUGEPAGE = 14, 15


class Memory:
    """RAM that a card can read, with as many 2 MiB pages as wanted."""
    def __init__(self, tt, chip, size, share=1.):
        """share: of the blocks of 2 MiB that shall be one page, evenly spread. The others have pages of 4 KiB."""
        self.lib, self.dev, self.size, libc = weight_dma._driver(tt), ctypes.c_void_p(), size, ctypes.CDLL(None, use_errno=True)
        weight_dma._check(self.lib.tt_device_open(weight_dma.device_file(tt, chip).encode(), ctypes.byref(self.dev), 0), 'open')
        self.map = mmap.mmap(-1, size+HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        start = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        self.at = -(-start//HUGE)*HUGE
        blocks = np.arange(size//HUGE)
        large = np.floor((blocks+1)*share) > np.floor(blocks*share)
        for i in blocks:
            if libc.madvise(ctypes.c_void_p(self.at+int(i)*HUGE), ctypes.c_size_t(HUGE), MADV_HUGEPAGE if large[i] else MADV_NOHUGEPAGE):
                raise OSError(ctypes.get_errno(), 'madvise')
        np.frombuffer(self.map, np.uint8, size, self.at-start)[:] = 1
        self.large = self._large()
        dma = ctypes.c_uint64()
        weight_dma._check(self.lib.tt_pin_pages(self.dev, self.at, size, 1 << 3, ctypes.byref(dma), None), 'pin')
        self.dma = dma.value

    def _large(self):
        """The share that is in pages of 2 MiB."""
        found, inside = 0, False
        for line in Path('/proc/self/smaps').read_text().splitlines():
            head = line.split(None, 1)[0]
            if '-' in head and not head.endswith(':'):
                low, high = (int(x, 16) for x in head.split('-'))
                inside = low < self.at+self.size and self.at < high
            elif head == 'AnonHugePages:' and inside:
                found += int(line.split()[1])
        return found*1024/self.size

    def close(self):
        weight_dma._check(self.lib.tt_unpin_pages(self.dev, self.at, self.size), 'unpin')
        weight_dma._check(self.lib.tt_device_close(self.dev), 'close')


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator has no RAM of a host to pin')
class Speed(unittest.TestCase):
    def open(self):
        if on_cards.JOB is None:
            self.skipTest('cards')
        from rapidtt.nn.cards import Cards
        self.cards = Cards(trace_bytes=64 << 20)            # the first card, for only that one can read what is pinned for it
        self.memory, self.traces = {}, {}
        self.x = self.cards.put(np.zeros((1, 1, 32, 32), 'f'), self.cards.tt.bfloat16)

    def close(self):
        """The card has done its last read before its memory goes."""
        self.cards.tt.synchronize_device(self.cards.mesh)
        for m in self.memory.values():
            m.close()
        self.cards.close()

    def pin(self, name, size, **kind):
        self.memory[name] = m = Memory(self.cards.tt, self.cards.mesh.get_device_ids()[0], size, **kind)
        return m

    def speed(self, queued=16, **kind):
        """GB/s of one kind of reading. queued: programs one behind the other, or 0: each alone, with a pause."""
        from rapidtt.nn.launch import Launch
        tt, mesh, key = self.cards.tt, self.cards.mesh, tuple(kind.items())
        if key not in self.traces:
            m, cores, p = self.memory[kind['where']], list(kind['cores']), Launch(self.cards)
            low, burst, more, there = m.dma+kind['start'], kind['burst'], kind['dictionary'], (m.size-kind['start'])//kind['burst']
            p.buffer(0, cores, 'uint32', 1, page=(burst+more)*kind['together'])
            p.move('../../tests/measure_host', cores, args=lambda i: [cores.index(i)],
                   common=[low & 0xffffffff, low >> 32, m.size-kind['start'], kind['size']//burst, burst, kind['together'], len(cores), kind['each'] or there,
                           kind['step'], kind['matrix'] or there*burst, kind['turn'], more])
            p.run(self.x, self.x)
            self.traces[key] = tt.begin_trace_capture(mesh, cq_id=0)
            p.run(self.x, self.x)
            tt.end_trace_capture(mesh, self.traces[key], cq_id=0)

        def wait():
            tt.event_synchronize(tt.record_event(mesh, 0))

        def run():
            tt.execute_trace(mesh, self.traces[key], cq_id=0, blocking=False)
        took = []
        for _ in range(1 if queued else 8):
            wait()
            time.sleep(0 if queued else .0005)
            start = time.perf_counter()
            for _ in range(queued or 1):
                run()
            wait()
            took.append(time.perf_counter()-start)
        return kind['useful']*kind['size']*(queued or 1)/np.median(took)/1e9

    def turn(self, note, kinds, rounds=ROUNDS):
        """kinds: {name: what differs from BASE}. Prints the median, the lowest and the highest of the rounds."""
        found = {name: [] for name in kinds}
        with host.Watch() as seen:
            for _ in range(rounds):
                for name, more in kinds.items():
                    found[name].append(self.speed(**{**BASE, **more}))
        print(f'\n{note} (the others of the host used {seen.others:.1f} cores)')
        for name, v in found.items():
            print(f'| {name:40} | {np.median(v):5.1f} | {min(v):5.1f} | {max(v):5.1f} | {" ".join(f"{x:.1f}" for x in v)} |', flush=True)
        self.rows[note] = dict(found, others=seen.others)

    def test_quiet(self):
        """What counts for the engine: the pages, the way of reading, and whether it is the same every time."""
        self.rows = {}
        for i in range(3):
            self.open()
            try:
                shares = {f'{p} %': p/100 for p in ((0, 25, 50, 75, 100) if i == 0 else (0, 100))}
                for name, share in {**shares, '100 % again': 1.}.items():
                    self.pin(name, 512*MB, share=share)
                ways = {'V4.1, Gate and Up': GATE, 'V4.1, Down': DOWN, '4 cores, 16 KB, 8 on their way': LONG,
                        '4 cores, 16 KB, each in another 2 MiB': dict(LONG, step=HUGE+16384)}
                for way, kind in ways.items():
                    self.turn(f'{way}; opened for the {i+1}. time', {n: dict(kind, where=n) for n in self.memory}, 15)
                if i == 0:
                    where = dict(where='100 %')
                    self.turn('Bytes of a request, 8 of 4 cores', {f'{b}': dict(where, burst=b, step=b, size=128*MB//b*b, together=8)
                                                                  for b in (1024, 3456, 6912, 13824, 16384)}, 15)
                    self.turn('Bytes of a request, one of each of 110 cores', {f'{b}': dict(where, cores=ALL, burst=b, step=b, together=1, size=128*MB//b*b)
                                                                               for b in (3456, 31104, 69120)}, 15)
                    self.turn('Cores, 16 KB, 8 on their way', {f'{n}': dict(where, cores=ALL[:n]) for n in (1, 2, 3, 4, 8, 110)}, 15)
                    self.turn('One behind the other or alone', {'16 MB, 16 programs queued': dict(where, size=16*MB, queued=16),
                                                                '16 MB, each program alone': dict(where, size=16*MB, queued=0)}, 15)
            finally:
                self.close()
        print('RAMSPEED '+json.dumps(self.rows, default=float), flush=True)

    def test_order(self):
        """Other ways to read the experts of V4.1: without the dictionaries, or in another order."""
        self.rows = {}
        self.open()
        self.addCleanup(self.close)
        for name, share in ('100 %', 1), ('0 %', 0):
            self.pin(name, 512*MB, share=share)
        for where in self.memory:
            for name, now in ('Gate and Up', dict(GATE, where=where)), ('Down', dict(DOWN, where=where)):
                burst, whole = now['burst'], now['burst']+WORD
                beside = dict(step=whole, matrix=now['each']*whole, dictionary=0, burst=whole, size=180*now['each']*whole, useful=burst/whole)
                self.turn(f'{name}, {where} in pages of 2 MiB', {
                    'as it is': now, 'without the dictionary': dict(now, dictionary=0),
                    'the dictionary beside every stripe': dict(now, **beside), 'one stripe at a time': dict(now, together=1),
                    **{f'{n} matrices in turn': dict(now, turn=n) for n in (2, 4, 8, 16)},
                    '8 in turn, without the dictionary': dict(now, turn=8, dictionary=0)}, 15)
        print('RAMSPEED '+json.dumps(self.rows, default=float), flush=True)

    def test_all(self):
        self.rows = {}
        print(f'\n{os.uname().nodename}', flush=True)
        self.open()
        self.addCleanup(self.close)
        for name, share in ('0 %', 0), ('25 %', .25), ('50 %', .5), ('75 %', .75), ('100 % a', 1), ('100 % b', 1), ('100 % c', 1), ('100 % d', 1):
            print(f'{name}: {100*self.pin(name, 512*MB, share=share).large:.0f} % are in pages of 2 MiB', flush=True)
        shares = list(self.memory)
        self.turn('Share of 2 MiB pages: 4 cores, 16 KB requests', {n: dict(LONG, where=n) for n in shares})
        self.turn('Share of 2 MiB pages: Gate and Up of V4.1', {n: dict(GATE, where=n) for n in shares})
        self.turn('Share of 2 MiB pages: Down of V4.1', {n: dict(DOWN, where=n) for n in shares})
        self.turn('The same, every request in another block of 2 MiB', {n: dict(where=n, step=HUGE+16384) for n in shares})
        self.turn('Mode', {'2 programs of 128 MB': {}, '16 of 16 MB': dict(size=16*MB, queued=16), '64 of 4 MB': dict(size=4*MB, queued=64),
                           '16 MB, each program alone': dict(size=16*MB, queued=0), '4 MB, each program alone': dict(size=4*MB, queued=0)})
        self.turn('Places in the RAM', {f'{n}, from {at} MB': dict(where=n, start=at*MB) for n in ('100 % a', '100 % b', '100 % c', '100 % d') for at in (0, 256)})
        self.turn('Bytes of a request', {f'{b} bytes': dict(burst=b, step=b, size=128*MB//b*b, together=min(8, 131072//b))
                                         for b in (1024, 3456, 6912, 13824, 16384, 65536)})
        self.turn('Requests of a core on their way', {f'{n}': dict(together=n) for n in (1, 2, 4, 8, 16)})
        self.turn('Cores', {f'{n}': dict(cores=ALL[:n]) for n in (1, 2, 3, 4, 8, 16, 32, 110)})
        self.turn('Where the cores are', {str(c): dict(cores=c) for c in ((0, 1, 2, 3), (5, 6, 7, 8), (99, 100, 101, 102), (106, 107, 108, 109),
                                                                          (0, 10, 99, 109), (44, 55, 66, 77))})
        kinds = {'100 %': {}, '0 %': dict(where='0 %'), 'V4.1, 100 %': GATE, '16 MB, each program alone': dict(size=16*MB, queued=0)}
        # A file without a name, so that it goes with this process.
        path = Path('/dev/shm/rapidtt-ram-speed')
        with path.open('wb+') as file:
            path.unlink()
            file.write(bytes(GIGA))
            file.flush()
            read = 'sh', '-c', f'while :; do dd if=/proc/{os.getpid()}/fd/{file.fileno()} of=/dev/null bs=1M 2>/dev/null; done'
            for what, command in ('spin', SPIN), ('write to RAM', FILL), ('read RAM', read):
                for count in (0, 1, 2, 4, 6):
                    made = [subprocess.Popen(command, stderr=subprocess.DEVNULL, start_new_session=True) for _ in range(count)]
                    time.sleep(.3)
                    try:
                        self.turn(f'{count} processes that {what}', kinds, 5)
                    finally:
                        for m in made:
                            os.killpg(m.pid, signal.SIGKILL)
                            m.wait()
        print('RAMSPEED '+json.dumps(self.rows, default=float), flush=True)

    def test_again(self):
        """The mesh and the memory are opened anew, four times."""
        self.rows = defaultdict(dict)
        for i in range(4):
            self.open()
            try:
                self.pin('100 % a', 512*MB)
                self.pin('0 %', 512*MB, share=0)
                self.turn(f'Opened anew, {i}', {'100 %': {}, '0 %': dict(where='0 %'), 'V4.1, 100 %': GATE, 'V4.1, 0 %': dict(GATE, where='0 %')}, 5)
            finally:
                self.close()


if __name__ == '__main__':
    unittest.main()
