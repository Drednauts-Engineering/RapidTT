"""Which buffers are empty or full while a model works, who waits for them, and when in a step.

    from tools import measure
    with measure.flow(cards, 'Nano, 1 row', engine):        # any steps of the engine, for ten seconds or more
        for _ in range(2000):
            engine.run(...)

Nothing changes on the cards: around.py looks at the cores from beside, and the real-time profiler tells when each program ran. The numbers go to the folder
of the job, and flowpage.py makes the tables and the pages of them.

A kernel waits for data in an empty buffer (cb_wait_front) or for room in a full one (cb_reserve_back). Which buffer that is stands in the code: the loop
reads a counter at an address that belongs to it. How full a buffer is says the difference of its two counters, which is read in the same visit of a core.
"""
import bisect
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import functools
import gzip
import importlib.util
import json
import linecache
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from . import around, programs
from .around import DONE, OUTSIDE, short
from .calls import noted
from .probe import FIRMWARE
from .stuck import LIBRARY, RISCS, shown

# What the processor waits for, by the function that it is in, from the inside out.
WAITS = [(what, re.compile(names)) for what, names in dict(
    data='cb_wait_front|llk_wait_tiles|llk_wait_blocks|cb_pages_available_at_front',
    room='cb_reserve_back|llk_wait_for_free_tiles|llk_wait_for_free_blocks|cb_pages_reservable_at_back',
    read=r'noc_async_read_barrier\w*|ncrisc_noc_reads_flushed|ncrisc_noc_read_with_transaction_id_flushed',
    write=r'noc_async_write_barrier\w*|noc_async_writes?_flushed\w*|noc_async_posted_writes_flushed|ncrisc_noc_nonposted_\w+|ncrisc_noc_posted_\w+|noc_async_atomic_barrier\w*|noc_async_full_barrier\w*',
    noc='noc_cmd_buf_ready',
    flag=r'noc_semaphore_wait\w*|invalidate_l1_cache|there',                             # there: experts from the RAM, kernels/nn_experts.hpp
    dst=r'\w*wait_for_math_done\w*|\w*wait_for_dest_available\w*|tile_regs_acquire|tile_regs_wait|math_dest_wait|packer_wait\w*',
    unit=r'wait_for_next_context|wait_for_idle|tensix_sync|mop_sync|wait_\w*unpack\w*').items()]
# The registers of the interfaces of the NoC, and those of the streams: 4 KB for each buffer, with the pages put in at +0x28 and those taken out at +0x20.
NOC, FROM, UP = 0xffb20000, 0xffb40000, 0xffb80000


# ---- in the job: what was sent ---------------------------------------------------------------------------------------------------------------
class Sent:
    """Takes the place of the functions of TT-NN that record and replay, and knows the numbers of the programs that each recording has. numbers: those of all
    programs that the cards get, in their order, while somebody wants them."""
    ours = None                                             # of this process, see __init__.py

    def __init__(self, tt, calls):
        begin, end, execute = tt.begin_trace_capture, tt.end_trace_capture, tt.execute_trace
        self.traces, self.open, self.numbers, count = {}, None, None, sys.modules['ttnn._ttnn'].get_device_operation_id

        def begun(*args, **how):
            trace = begin(*args, **how)
            self.open = count()
            return trace

        def ended(mesh, trace, *args, **how):
            self.traces[int(trace)] = [n & 0xffff for n in range(self.open, count())]
            self.open = None
            return end(mesh, trace, *args, **how)

        def executed(mesh, trace, *args, **how):
            if self.numbers is not None:
                self.numbers += self.traces.get(int(trace), ())
            return execute(mesh, trace, *args, **how)

        def alone(numbers):
            if self.numbers is not None and self.open is None:
                self.numbers += numbers
        tt.begin_trace_capture, tt.end_trace_capture, tt.execute_trace, calls.sent = begun, ended, executed, calls.sent or alone


@contextmanager
def flow(cards, name, engine, sent=None, label=None, wait=None, first=None):
    """What the cards of this host do while the block runs, for main(). engine: its run(sequences, chunks, ...) makes the steps. For an engine that sends each
    card its own programs: sent, a list for each card that gets (number, note) of every program, label(note), the line about it, wait() for the cards, and the
    number of the first card."""
    if 'RAPIDTT_SIMULATED' in os.environ:
        yield
        return
    if sent is None:
        Sent.ours.numbers = []
    lists = sent or [Sent.ours.numbers]*cards.per_host
    first = cards.first if first is None else first
    shapes, starts, plain = [], [], engine.run

    def run(sequences, chunks, *args, **how):
        rows = [len(x) for x in chunks]
        shapes.append(f'{len(rows)} x {rows[0]}' if len(set(rows)) == 1 else f'{len(rows)} with {sum(rows)}')
        starts.append([len(x) for x in lists])
        return plain(sequences, chunks, *args, **how)
    try:
        with programs.Listener(cards, wait) as listener:
            engine.run = run
            watch = around.Watch.begin(cards, measure=True)
            try:
                yield
                listener.wait()
            finally:
                del engine.run
                found = watch.end()
    finally:
        if Sent.ours:
            Sent.ours.numbers = None
    try:
        rows, kernels = listener.rows()
        for i, ((samples, info), mine) in enumerate(zip(found, rows)):
            numbers = [x[0] for x in lists[i]] if sent else lists[i]
            _keep(name, first+i, samples, dict(info, rings=watch.rings), mine, numbers, [s[i] for s in starts], shapes, kernels,
                  {n: label(note) for n, note in dict(lists[i]).items()} if sent else noted(np.unique(mine[:, 0] & 0xffff).tolist()))
    finally:
        cards.meet()                                        # this may take the other host longer than a card waits for it


def _keep(name, card, samples, info, rows, sent, starts, shapes, kernels, names):
    """The numbers of a card, in the folder of the results of the job."""
    if not (out := os.environ.get('RAPIDTT_TTTOOLS_OUT')):
        return
    n = len(list(Path(out).glob(f'flow-*-c{card}.npz')))
    np.savez_compressed(Path(out, f'flow-{n}-c{card}.npz'), samples=samples, rows=rows, sent=np.array(sent, np.uint16), starts=np.array(starts, np.int64), **info.get('meters', {}))
    f = around.fields(samples[(samples >> 55 & 0xf) < 5])
    group = np.full((1 << 16, len(around.CORES)), -1, np.int64)
    for (number, core), index in info['of'].items():
        group[number, core] = index
    f['group'] = group[f['number'], f['core']]
    good = (f['runs'] | (f['sync'] != 0)) & (f['group'] >= 0)
    keys = np.unique(f['group'][good] << 40 | f['what'][good].astype(np.int64) << 32 | f['value'][good] & 0x3fffffff)
    home = Path(importlib.util.find_spec('ttnn').origin).parent
    at, used = sites(info['groups'], [(k >> 40, k >> 32 & 0xff, k & 0xffffffff) for k in map(int, keys)], home, around.kernels())
    data = dict(name=name, card=card, seconds=info['seconds'], both=info['both'], shapes=shapes, names={int(n): x for n, x in names.items()}, kernels={int(n): list(k) for n, k in kernels.items()},
                groups={g: [[used.get((g, r), ''), size] for r, (_, size, _) in enumerate(parts)] for g, parts in info['groups'].items()}, of=[[*k, g] for k, g in info['of'].items()],
                held=[[*k, t] for k, t in info['held'].items()], tables=info['tables'], sites=[[*k, *x] for k, x in at.items()], trouble=info['trouble'], rings=info['rings'])
    if info.get('dispatchers'):
        from .meters import sources
        data['dispatchers'] = sources(info['dispatchers'], info['meters']['dispatch'])
    with gzip.open(Path(out, f'flow-{n}-c{card}.json.gz'), 'wt', compresslevel=5) as file:
        json.dump(data, file)


# ---- in the job: what a processor waits for at an address ------------------------------------------------------------------------------------
def sites(groups, asked, home, roots):
    """{(group, processor, address): (what it waits for there, one of WAITS or ''; the buffers whose counters the loop reads; the line of C++)}, and
    {(group, processor): the name of the kernel}. As around.texts()."""
    codes = {(group, risc): (RISCS[risc], size, tuple(sorted(marks.items()))) for group, risc in {(group, risc) for group, risc, _ in asked}
             for _, size, marks in [groups[group][risc]] if size}
    around.known(set(codes.values()), home, roots)
    offsets = defaultdict(set)
    for group, risc, pc in asked:
        start, size, _ = groups[group][risc]
        if start <= pc < start+size and around.KNOWN[codes[group, risc]]:
            offsets[codes[group, risc]].add(pc-start)
    with ThreadPoolExecutor(8) as pool:
        found = dict(zip(offsets, pool.map(lambda key: waits(around.KNOWN[key], sorted(offsets[key])), offsets)))
    out = {}
    for group, risc, pc in asked:
        start, size, _ = groups[group][risc]
        inside = start <= pc < start+size
        out[group, risc, pc] = ('done', [], DONE) if pc in FIRMWARE[RISCS[risc]] else found.get(codes.get((group, risc)), {}).get(pc-start) if inside else ('?', [], OUTSIDE)
        if not out[group, risc, pc]:
            out[group, risc, pc] = '?', [], f'byte {pc-start} of a kernel that is not among the compiled ones'
    return out, {key: around.KNOWN[code].name for key, code in codes.items() if around.KNOWN[code]}


def waits(lines, offsets):
    """{offset in the code of a kernel: (what, buffers, line)}. lines: Lines of the kernel."""
    code = subprocess.run([lines.lookup.with_name('riscv-tt-elf-objdump'), '-d', '--no-show-raw-insn', '-j', '.text', lines.elf], capture_output=True, text=True).stdout
    loop, out = Loops(code, lines.start), {}
    for k, frames in lines.of(offsets).items():
        what = next((what for frame in reversed(frames) for what, those in WAITS if those.fullmatch(function(*frame))), '')
        data, room, looks = loop.at(k)
        if frames and all(LIBRARY.search(file) for file, _ in frames) or not frames:        # a kernel that is there waits until its program begins
            what, data, room = 'done' if looks else '', set(), set()
        elif looks == 'poll':                               # a loop that has several things to do, and does what it can
            what = 'poll'
        elif looks and len(data | room) == 1:
            what = 'data' if data else 'room'
        elif looks:
            what = what or ('unit' if lines.elf.stem.rpartition('-')[2].startswith('trisc') else looks)
        elif what not in ('data', 'room'):
            data = room = set()
        out[k] = what, sorted(data | room), short(shown(frames)) if frames else 'the frame around the kernel'
    return out


@functools.lru_cache(None)
def functions(file):
    """[(line, name)] of the functions of a file whose definitions begin in the first column. The code of a kernel has only places, and no names."""
    found = []
    for i, line in enumerate(linecache.getlines(file), 1):
        if (m := re.match(r'(?!template|static_assert|#|//|using|namespace)[A-Za-z_][^;=]*?(\w+)\s*\(', line)) and not line.rstrip().endswith(';'):
            found.append((i, m[1]))
    return found


def function(file, line):
    some = functions(file)
    i = bisect.bisect_right(some, (line, chr(0x10ffff)))
    return some[i-1][1] if i else ''


class Loops:
    """The small loops of a kernel, and which counters of buffers each reads. code: of objdump."""
    LINE, FAR = re.compile(r'^\s*([0-9a-f]+):\s+(\S+)(?:\s+([^#<]*))?'), 600
    WRITES_NOTHING = re.compile(r'^(s[bhw]|b\w+|j|jr|ret|fence|nop|ecall|ebreak|tt\w*|sfp\w*)$')

    def __init__(self, code, start):
        self.start, self.code = start, []
        for line in code.splitlines():
            if m := self.LINE.match(line):
                self.code.append((int(m[1], 16), m[2], [x.strip() for x in (m[3] or '').split(',')]))
        self.place = {at: i for i, (at, _, _) in enumerate(self.code)}
        self.loops = []                                     # (the index of its first instruction, that of the jump back)
        for i, (at, name, args) in enumerate(self.code):
            if (name.startswith('b') or name == 'j') and args[-1:] and re.fullmatch('[0-9a-f]+', args[-1]) and (j := self.place.get(int(args[-1], 16))) is not None and j <= i < j+250:
                self.loops.append((j, i))
        self.known = {}

    def at(self, offset):
        """(the buffers for whose pages the smallest loop around this place waits, those for whose room, and what it looks at if it does nothing else: the
        interface of the NoC, or a word of L1). A long loop that looks at several things and does what it can is 'poll'."""
        i = self.place.get(self.start+offset)
        some = [(b-a, a, b) for a, b in self.loops if i is not None and a <= i <= b]
        if not some:
            return set(), set(), ''
        _, a, b = min(some)
        if (a, b) not in self.known:
            self.known[a, b] = self.look(a, b)
        return self.known[a, b]

    def look(self, a, b):
        data, room, noc, others = set(), set(), 0, 0
        for i in range(a, b+1):
            _, name, args = self.code[i]
            if name in ('lw', 'lhu', 'lh', 'lbu', 'lb') and (m := re.fullmatch(r'(-?\d+)\((\w+)\)', args[-1])):
                base = self.value(m[2], i, a, b)
                place = 0 if base is None else base+int(m[1]) & 0xffffffff
                if FROM <= place < UP and place & 0xfff in (0x20, 0x28):
                    (data if place & 0xfff == 0x28 else room).add(place-FROM >> 12)
                else:
                    noc, others = noc+(NOC <= place < FROM), others+1
        if b-a > 14 or any(re.match('s[bhw]$|tt|sfp|jal|call', self.code[i][1]) for i in range(a, b+1)):
            looks = bool(data | room)+(noc > 0)+any(self.code[i][1] == 'fence' for i in range(a, b+1))
            return data, room, 'poll' if looks > 1 and b-a > 14 else ''
        return data, room, 'look' if data | room else 'noc' if noc else 'flag' if others else ''

    def value(self, register, i, a, b, deep=3):
        """What a register holds at instruction i, if it is a constant: from the last instruction before it, in the order of the file, that writes it."""
        for k in [*range(i-1, a-1, -1), *range(b, i, -1), *range(a-1, max(-1, a-self.FAR), -1)]:
            _, name, args = self.code[k]
            if args[:1] == [register] and not self.WRITES_NOTHING.match(name):
                if name == 'lui':
                    return int(args[1], 16) << 12
                if deep and name == 'mv':
                    return self.value(args[1], k, k, k, deep-1)
                if deep and name == 'addi' and re.fullmatch(r'-?\d+', args[2]):
                    base = self.value(args[1], k, k, k, deep-1)
                    return None if base is None else base+int(args[2])
                return None
        return None
