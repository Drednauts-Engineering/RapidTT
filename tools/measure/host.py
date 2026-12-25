"""Who works on this host while a model runs: the threads of this process, with what each of them reads from the RAM, and the other processes. The cards
share the RAM with all of them: a card gets 50 GB/s of it alone, and 30 beside one process that writes to it without a pause (docs/measure.md).

    with host.Watch() as seen:
        ...
    print(table.host(seen.rows))
"""
from collections import Counter, defaultdict
import ctypes
import os
from pathlib import Path
import struct
import threading
import time

PROC = Path('/proc')
# What a core of AMD's family 25 (Zen 3 and 4) counts of the lines of 64 bytes that it gets from the RAM: those that its L1 is filled with (PMCx044,
# DRAM), and those that the prefetchers of its L2 fetch (PMCx072, without the prefetchers of the L1, whose lines are in the first number already).
LINES, FAMILY = (0x4844, 0x1f72), 'cpu family\t: 25\n'
OPEN, RAW, USER_ONLY, CLOSE_ON_EXEC = 298, 4, 1 << 5 | 1 << 6, 8           # perf_event_open. To count in the kernel, too, one has to be root
LEAST, OTHER = .02, 'another process: '                     # cores that are worth a line


def tasks(process='[0-9]*'):
    """{(process, thread): ns that it has run}."""
    found = {}
    for path in PROC.glob(f'{process}/task/[0-9]*/schedstat'):
        try:
            found[int(path.parts[-4]), int(path.parts[-2])] = int(path.read_text().split()[0])
        except (FileNotFoundError, ProcessLookupError):         # it has ended meanwhile
            pass
    return found


def busy():
    """ns that all cores together have worked, in steps of 10 ms. The kernel is quick to forget who has ended, but not this."""
    user, nice, system, _, _, *rest = map(int, (PROC/'stat').read_text().split('\n', 1)[0].split()[1:9])
    return 10**9//os.sysconf('SC_CLK_TCK')*(user+nice+system+sum(rest))


def disks():
    """Bytes that have come from the disks."""
    return 1024*next(int(line.split()[1]) for line in (PROC/'vmstat').read_text().splitlines() if line.startswith('pgpgin '))


class Lines:
    """The bytes that a thread reads from the RAM from now on, as the counters of its core see them."""
    def __init__(self, thread):
        libc, self.files = ctypes.CDLL(None, use_errno=True), []
        for event in LINES:
            what = struct.pack('IIQQQQQIIQ', RAW, 64, event, 0, 0, 0, USER_ONLY, 0, 0, 0)
            file = libc.syscall(OPEN, what, thread, -1, -1, ctypes.c_ulong(CLOSE_ON_EXEC))
            if file < 0:
                self.close()
                raise OSError(ctypes.get_errno(), 'perf_event_open')
            self.files.append(file)

    def read(self):
        return 64*sum(int.from_bytes(os.read(f, 8), 'little') for f in self.files)

    def close(self):
        while self.files:
            os.close(self.files.pop())


def called(process):
    """The program of a process, and of Python also what it runs, or the name of a thread of the kernel."""
    try:
        words = [Path(w).name for w in (PROC/str(process)/'cmdline').read_text().split('\0') if w]
        if len(words) > 1 and words[0].startswith('ld-linux'):  # it loads the program that comes next
            del words[0]
        if words and words[0].startswith('python'):
            text = ' '.join(' '.join(w for w in words if w[0] != '-').split())
            return text if len(text) < 70 else text[:67]+'...'
        return words[0] if words else (PROC/str(process)/'comm').read_text().strip()
    except (FileNotFoundError, ProcessLookupError):
        return 'a process that has ended'


class Watch:
    """rows: [cores, GB/s from the RAM or None if nobody counted, who], the threads of this process first. What a thread writes is not there: it may be
    as much again."""
    def __enter__(self):
        self.me, self.lines = os.getpid(), {}
        if FAMILY in (PROC/'cpuinfo').read_text():
            for _, thread in tasks(self.me):
                try:
                    self.lines[thread] = Lines(thread)
                except OSError:                             # the kernel does not allow it, or the thread has ended
                    pass
        self.early = time.perf_counter()                    # it takes some 10 ms to ask for all others
        others = tasks()
        self.before = {**others, **tasks(self.me)}
        self.at = time.perf_counter(), busy(), disks()
        return self

    def __exit__(self, *_):
        took, whole, read = (b-a for a, b in zip(self.at, (time.perf_counter(), busy(), disks())))
        took *= 1e9
        own = tasks(self.me)
        lines = {thread: c.read() for thread, c in self.lines.items()}
        ran = {who: ns-self.before.get(who, 0) for who, ns in {**tasks(), **own}.items()}
        longer = 1e9*(time.perf_counter()-self.early)
        for c in self.lines.values():
            c.close()
        names, plain = {t.native_id: t.name for t in threading.enumerate()}, (PROC/'self/comm').read_text()

        def name(thread):
            comm = (PROC/f'self/task/{thread}/comm').read_text()
            return names.get(thread) or (comm.strip() if comm != plain else 'a thread without a name')
        threads, processes = [], Counter()
        for (process, thread), ns in ran.items():
            if process == self.me:
                threads.append([ns/took, lines[thread]/took if thread in lines else None, name(thread)])
            else:
                processes[process] += ns/longer
        rest = whole/took-sum(cores for cores, *_ in threads)-sum(processes.values())
        others = [[cores, None, called(p)] for p, cores in processes.items()]+[[rest, None, 'processes that have ended meanwhile']]*(rest > .1)
        self.rows = few(threads, 'the other threads')+few(others, 'the other processes', OTHER)
        self.others = sum(cores for cores, *_ in others)        # cores that the other processes used
        if read/took > .05:
            self.rows.append([None, read/took, 'the disks, to the RAM'])


def few(rows, rest, before=''):
    """The same names together, the busiest first, and in one line all that did next to nothing."""
    same = defaultdict(list)
    for cores, rate, who in rows:
        same[who].append((cores, rate))
    found = [[sum(c for c, _ in v), None if any(r is None for _, r in v) else sum(r for _, r in v), who+(f', {len(v)} of them' if len(v) > 1 else '')]
             for who, v in same.items()]
    large = sorted((r for r in found if r[0] >= LEAST or (r[1] or 0) > .05), key=lambda r: -r[0])
    small = [r for r in found if r not in large]
    last = [[sum(r[0] for r in small), None if any(r[1] is None for r in small) else sum(r[1] for r in small), rest]] if small else []
    return [[cores, rate, before+who] for cores, rate, who in large+last]
