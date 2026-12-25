"""Where all processors of all cores are while the real work runs: a step again and again, a chunk, a server. Nothing runs twice for it, and nothing waits.

    with measure.cores(cards, 'a step for 8 people'):
        for _ in range(5000):
            engine.run(...)

For every card of this host a process of its own goes from core to core, through the driver, beside TT-Metal. At each core it reads which program runs there
(the mailboxes of the core), where its five processors are, and what its math waits for (the debug bus). It keeps what belongs to one program for sure: the
core must still be in the same one afterwards. When it sees a program on a core for the first time it also reads where the kernels are, and their code, from
which stuck.py finds the lines of C++. Behind the work the samples of each program are put together: what the core that ends last does all the time, the
ones in the middle, and the first one.

In the same visit it reads how full the circular buffers of the program are (the counters of the pages that somebody has put in and taken out, as the kernels
have them), and the clock of the core before and behind. flow.py makes of these which buffer is empty or full when in a step, and who waits for it.

A sample is a word of 64 bits: what was read (32), the program (16), the core (7), what was read (4), whether the program runs there (1), and which of the
other four processors have not finished (4). That of a buffer has its number in the place of the last two, see visit().
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as c
import glob
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
import time

import numpy as np

from rapidtt.weight_dma import device_file

from .calls import noted
from .probe import BITS, FIRMWARE, L1, PC, SELECT, SHOWN, STATE
from .stuck import BOX, CORES, GO, LAUNCH, RISCS, RUNS, SIZES, SYNC, Chip, Lines, few, segments, shown
from .table import table, us

WINDOW, REGISTERS = 2 << 20, 0xffa00000                     # bytes of a window of the driver, and where that with the debug registers begins
ASKED = [PC[risc] for risc in RISCS]+list(STATE[:3])       # of the debug bus: those that BITS has
# What else a sample can be: the clock of the core, a buffer, and a ring of rapidtt/nn/ahead.py. 32 more buffers have the next number, and 2 more says that
# pages came in meanwhile.
CLOCK, BUFFER, RING = 9, 10, 14
TIME, IN, OUT, STREAM = ((at-REGISTERS)//4 for at in (0xffb121f0, 0xffb40028, 0xffb40020, REGISTERS+0x1000))     # words: the clock, the counters of buffer 0, a buffer
BUFFERS = 6                                                 # at most in a visit
MOST = 40_000_000                                           # samples
DONE, OUTSIDE = 'the firmware, before its kernel or behind it', 'not in its code'           # or it has none; the address was read while the program changed


# ---- the process beside the work -----------------------------------------------------------------------------------------------------------
class Noc(c.Structure):
    """tt_noc_addr_config_t"""
    _fields_ = [('addr', c.c_uint64), *((name, c.c_uint16) for name in ('x_end', 'y_end', 'x_start', 'y_start')),
                *((name, c.c_uint8) for name in ('noc', 'mcast', 'ordering', 'static_vc'))]


class Window:
    """2 MiB of the addresses of a core, in the memory of this process. words, doubles: of 32 and 64 bits. whole: for memory, of which it reads many at once."""
    def __init__(self, chip, base, whole=False, *, noc=0, cores=CORES):
        lib, self.dev, self.tlb, there = chip.lib, chip.dev, c.c_void_p(), c.c_void_p()
        lib.tt_tlb_alloc.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.POINTER(c.c_void_p)]
        lib.tt_tlb_get_mmio.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
        lib.tt_tlb_map.argtypes = [c.c_void_p, c.c_void_p, c.POINTER(Noc)]
        if lib.tt_tlb_alloc(self.dev, WINDOW, int(whole), c.byref(self.tlb)) or lib.tt_tlb_get_mmio(self.tlb, c.byref(there)):
            raise OSError(f'{chip.file} has no window left')
        self.map, self.base = lib.tt_tlb_map, there.value
        self.places = [Noc(addr=base, x_end=x, y_end=y, noc=noc, ordering=1) for x, y in cores]
        self.words = (c.c_uint32*(WINDOW//4)).from_address(there.value)
        self.doubles = (c.c_uint64*(WINDOW//8)).from_address(there.value)

    def to(self, core):
        if self.map(self.dev, self.tlb, self.places[core]):
            raise OSError('a window cannot be moved')


class Sampler:
    def __init__(self, number):
        self.chip = Chip(number, Path(importlib.util.find_spec('ttnn').origin).parent)
        self.l1, self.registers, self.memory = Window(self.chip, 0), Window(self.chip, REGISTERS), Window(self.chip, 0, True)
        self.samples, self.n = np.zeros(MOST, np.uint64), 0
        self.groups, self.of, self.seen, self.trouble = {}, {}, set(), {}                   # see learn()
        self.held, self.tables, self.used, self.looks = {}, {}, set(), defaultdict(int)     # see buffers() and chosen()
        self.asked, self.rings = [], []                     # see told()

    def told(self, rings):
        """The rings with weights that the memory brings: [(the address of the page about it on every core, how many cores have it)]. The page says where the
        counters are of what has come, and of what has been used (kernels/nn_ring.hpp)."""
        if rings != self.asked:
            self.asked, self.rings = rings, []
            self.l1.to(0)
            for page, cores in rings:
                sent, taken = self.l1.words[page//4+7], self.l1.words[page//4+8]
                if 0 < page+sent < L1 and 0 < page+taken < L1:
                    self.rings.append(((page+sent)//4, (page+taken)//4, cores))

    def learn(self, core, number, slot, enabled):
        """Where the kernels of a program are on a core. of: {(program, core): group}. groups: {what the launch message says: (its number, [(address, size, {offset:
        64 bytes there}) of the code of each processor])}. The message stays until the eighth program behind it. The code is read only at a few places, which
        with its size is enough to find it among the compiled kernels: a program is over in 10 us, and in that time nobody can read more. enabled: a bit for each
        processor that has a kernel. When the core is done it sets them to 0 in the message, and that can be before all of it is read here."""
        self.memory.to(core)
        words = np.frombuffer(c.string_at(self.memory.base+BOX+LAUNCH+SIZES['launch']*slot, 132), np.uint32)
        # Of a processor that has no kernel the message can say anything.
        sizes = [int(size)*bool(enabled >> i & 1) for i, size in enumerate(words[18:23])]
        starts = [int(words[0])+int(at) & 0xffffffff for at in words[13:18]]                # as the firmware adds them: a recording has its code in front of the rest
        # Somebody may be writing the message just now.
        if words[27] & 0xffff != number or not any(sizes) or any(not 0 < at < at+size <= L1 for at, size in zip(starts, sizes) if size):
            self.trouble.setdefault(number, words.tolist())
            return None
        if self.l1.words[(BOX+LAUNCH+SIZES['launch']*slot)//4+27] & 0xffff != number:
            return None
        said = (number, *starts, *sizes, *words[30:33].tolist())                             # the last ones are names of the host for the kernels
        group = self.groups.setdefault(said, (len(self.groups), [(at, size, {}) for at, size in zip(starts, sizes)]))
        self.of[number, core] = group
        self.buffers(core, number, slot, words)
        return group

    def buffers(self, core, number, slot, words):
        """The circular buffers of a program on a core: held {(program, core): their table}, tables {((buffer, address, size, pages, size of a page)...): its
        number}. Four words tell each to the firmware, behind the message."""
        mask, at = int(words[24]) | int(words[25]) << 32, int(words[0])+(int(words[6]) & 0xffff)
        if not mask or not 0 < at < L1-1024:
            return
        said = np.frombuffer(c.string_at(self.memory.base+at, 16*mask.bit_length()), np.uint32).reshape(-1, 4).tolist()
        found = tuple((i, *row) for i, row in enumerate(said) if mask >> i & 1)
        # Another program may have its own there already.
        if self.l1.words[(BOX+LAUNCH+SIZES['launch']*slot)//4+27] & 0xffff == number and all(0 < a < a+size <= L1 and size == n*page for _, a, size, n, page in found):
            self.held[number, core] = self.tables.setdefault(found, len(self.tables)), [i for i, *_ in found]

    def chosen(self, group, held):
        """The buffers that a visit reads: at most BUFFERS, others every time. Some only have an address, and nobody ever counts their pages."""
        used = [i for i in held if (group, i) in self.used]
        rest = [i for i in held if (group, i) not in self.used]
        self.looks[group] += 1
        some = random.sample(used, min(len(used), BUFFERS-1))
        return some+random.sample(rest, min(len(rest), 1 if self.looks[group] > 40 else BUFFERS-len(some)))

    def look(self, core, group, slot):
        """Some bytes of the code of a group, while the program is there."""
        self.memory.to(core)
        for start, size, marks in group[1]:
            for at in {size//4 & ~31, size//2 & ~31, size*3//4 & ~31} if size else ():
                if at not in marks:
                    some = c.string_at(self.memory.base+start+at, 64)
                    if self.l1.doubles[(BOX+SYNC)//8] >> 32 != slot:
                        return
                    marks[at] = some
        self.seen.add(group[0])

    def visit(self, core):
        l1, registers, samples, n = self.l1, self.registers, self.samples, self.n
        l1.to(core)
        registers.to(core)
        words, doubles, bus = l1.words, l1.doubles, registers.words
        select, value, place = (SELECT-REGISTERS)//4, (SHOWN-REGISTERS)//4, (BOX+SYNC)//8
        samples[n] = bus[TIME] | core << 48 | CLOCK << 55
        n += 1
        now = doubles[place]
        slot, number, runs, group = -1, 0, False, None
        for what, asked in enumerate(ASKED):
            before, bus[select] = now, asked
            shown_, now = bus[value], doubles[place]
            if now >> 32 != before >> 32:                   # another program
                continue
            if now >> 32 != slot:
                slot, runs = now >> 32, False
                if slot > 7:
                    break
                number = words[(BOX+LAUNCH+SIZES['launch']*slot+108)//4] & 0xffff
            if not runs:
                # Until its program starts, a core shows the one before, for which it has nothing to do any more. A program that is not for this core tells it to
                # start, too, but sends it no message: then an old one is there, that enables nothing.
                enabled = words[(BOX+LAUNCH+SIZES['launch']*slot+112)//4]
                runs = enabled != 0 and words[(BOX+GO+4*slot)//4] >> 24 == RUNS
                if enabled:                                 # the message comes before the program begins, and most programs take less time than it takes to learn
                    group = self.of.get((number, core)) or self.learn(core, number, slot, enabled)
                if runs:
                    if group and group[0] not in self.seen:
                        self.look(core, group, slot)
                        now = doubles[place]
                        continue
            sync = sum((now >> 8*i & 0xff != 0) << i for i in range(4))
            samples[n] = shown_ | number << 32 | core << 48 | what << 55 | int(runs) << 59 | sync << 60
            n += 1
        if runs and group and (number, core) in self.held:
            for i in self.chosen(group[0], self.held[number, core][1]):
                before, taken, behind = bus[IN+STREAM*i], bus[OUT+STREAM*i], bus[IN+STREAM*i]
                if doubles[place] >> 32 != slot:
                    break
                there = (before-taken & 0xffff)+(behind-taken & 0xffff)                     # twice the pages in it, at the moment between the two
                if taken or there:
                    self.used.add((group[0], i))
                samples[n] = there & 0xffff | (taken & 0xffff) << 16 | number << 32 | core << 48 | BUFFER+(i >> 5)+2*(before != behind) << 55 | (i & 31) << 59
                n += 1
        if 0 <= slot < 8:
            for i, (sent, taken, cores) in enumerate(self.rings):
                if core < cores:
                    before, used, behind = words[sent], words[taken], words[sent]
                    if doubles[place] >> 32 != slot:
                        break
                    samples[n] = ((before-used & 0xffffffff)+(behind-used & 0xffffffff))//2 & 0xffffffff | number << 32 | core << 48 | RING << 55 | i << 59
                    n += 1
        samples[n] = bus[TIME] | core << 48 | CLOCK << 55
        self.n = n+1

    def run(self, stopped, meters=None):
        """The cores in another order each time: a step can last just as long as a round, and every core would be seen at the same place of it again and again."""
        start, order, self.both = time.monotonic(), np.random.default_rng(), [self.clocks()]
        while self.n < MOST-(len(ASKED)+BUFFERS+2)*len(CORES) and not stopped():
            for core in order.permutation(len(CORES)).tolist():
                self.visit(core)
                if meters:
                    meters.visit(core)
        self.both.append(self.clocks())
        return time.monotonic()-start

    def clocks(self):
        """(ns by the clock of the host, that of the cores), at the same moment: so what two cards of a host do at the same time is known."""
        self.registers.to(0)
        some = []
        for _ in range(20):
            before = time.time_ns()
            clock = self.registers.words[TIME]
            some.append((time.time_ns()-before, before, clock))
        took, before, clock = min(some)
        return before+took//2, clock


def beside(number):
    """Samples a card whenever somebody wants it: a line, [[a page, how many cores]...] for told(), and a byte begin it, and another byte ends it. Then a line
    says where the samples are."""
    import select
    sampler, extra = Sampler(number), None
    if os.environ.get('RAPIDTT_TOOL_FLOW'):
        from .meters import Meters
        extra = Meters(sampler)
    print('ready', flush=True)
    while line := b''.join(iter(lambda: os.read(0, 1).strip(b'\n'), b'')):
        rings, measure = json.loads(line)
        sampler.told([tuple(ring) for ring in rings])
        meters = extra if measure else None
        sampler.n = 0
        seconds = sampler.run(lambda: bool(select.select([0], [], [], 0)[0]), meters)
        os.read(0, 1)
        with tempfile.NamedTemporaryFile(prefix='cores-', delete=False) as file:
            np.save(file, sampler.samples[:sampler.n])
            pickle.dump(dict(seconds=seconds, both=sampler.both, **(meters.take() if meters else {}), trouble={n: words for n, words in sampler.trouble.items() if not any(k == n for k, _ in sampler.of)},
                             of={k: group for k, (group, _) in sampler.of.items()}, groups=dict(sampler.groups.values()),
                             held={k: table for k, (table, _) in sampler.held.items()}, tables={i: table for table, i in sampler.tables.items()}), file)
        print(file.name, flush=True)


# ---- what the samples say ------------------------------------------------------------------------------------------------------------------
def fields(samples):
    return dict(value=(samples & 0xffffffff).astype(np.uint32), number=(samples >> 32 & 0xffff).astype(np.uint16), core=(samples >> 48 & 0x7f).astype(np.uint8),
                what=(samples >> 55 & 0xf).astype(np.uint8), runs=(samples >> 59 & 1).astype(bool), sync=(samples >> 60 & 0xf).astype(np.uint8))


KNOWN, FOLDER = {}, []                                       # {(processor, size, its bytes at some places): its kernel, or None}, and where they are with their lines


def named(risc, codes, roots):
    """{(size, ((offset, bytes)...)): the file of the kernel}, for the codes that are among the kernels that TT-Metal has compiled into these directories. Of
    several the newest, see stuck.compiled()."""
    sizes, found = defaultdict(list), {}
    for code in codes:
        sizes[code[0]].append(code)
    for root in roots:
        for path in glob.iglob(f'{root}/*/kernels/*/*/{risc}/{risc}.elf.xip.elf'):
            with open(path, 'rb') as file:
                parts = segments(file.read(4096))
                if some := sizes.get(sum(size for _, size in parts)):
                    whole, when = b''.join(os.pread(file.fileno(), size, at) for at, size in parts), os.fstat(file.fileno()).st_mtime_ns
                    found.update((code, max(found.get(code, (0, '')), (when, path.removesuffix('.xip.elf')))) for code in some
                                 if all(whole[k:k+64] == there[:len(whole)-k] for k, there in code[1]))
    return {code: path for code, (_, path) in found.items()}


def known(codes, home, roots):
    """The kernels of these {(processor, size, marks)}, as Lines or None, in KNOWN."""
    new = defaultdict(set)
    for risc, *code in codes-KNOWN.keys():
        new[risc].add(tuple(code))
    FOLDER[:] = FOLDER or [tempfile.TemporaryDirectory()]

    def lines(path):
        try:
            return Lines(path, home, FOLDER[0].name)
        except Exception:                                   # noqa: BLE001 - the others still have lines
            return None
    with ThreadPoolExecutor(8) as pool:
        files = {(risc, *code): path for risc, found in zip(new, pool.map(lambda risc: named(risc, new[risc], roots), new)) for code, path in found.items()}
        KNOWN.update({(risc, *code): None for risc, some in new.items() for code in some})
        KNOWN.update(zip(files, pool.map(lines, files.values())))


def texts(groups, asked, home, roots):
    """{(group, processor, address): the line of C++}, and {(group, processor): the name of the kernel}. groups: {group: [(start, size, marks) of each
    processor]}."""
    codes = {(group, risc): (RISCS[risc], size, tuple(sorted(marks.items()))) for group, risc in {(group, risc) for group, risc, _ in asked}
             for _, size, marks in [groups[group][risc]] if size}
    known(set(codes.values()), home, roots)
    offsets = defaultdict(set)
    for group, risc, pc in asked:
        start, size, _ = groups[group][risc]
        if start <= pc < start+size and KNOWN[codes[group, risc]]:
            offsets[codes[group, risc]].add(pc-start)
    with ThreadPoolExecutor(8) as pool:
        found = dict(zip(offsets, pool.map(lambda key: KNOWN[key].of(sorted(offsets[key])), offsets)))
    out = {}
    for group, risc, pc in asked:
        start, size, _ = groups[group][risc]
        frames = found.get(codes.get((group, risc)), {}).get(pc-start)
        if pc in FIRMWARE[RISCS[risc]]:
            out[group, risc, pc] = DONE
        elif frames is None:
            out[group, risc, pc] = f'byte {pc-start} of a kernel that is not among the compiled ones' if start <= pc < start+size else OUTSIDE
        else:
            out[group, risc, pc] = short(shown(frames)) if frames else 'the frame around the kernel'
    return out, {key: KNOWN[code].name for key, code in codes.items() if KNOWN[code]}


def short(line, most=3):
    """The last lines of a way into a kernel."""
    way, dash, text = line.partition('  `')
    parts = way.split(' > ')
    return ' > '.join((['…'] if len(parts) > most else [])+parts[-most:])+dash+text


def programs(samples, info, home, roots, names, most):
    """What belongs together: all programs that one line of Python has sent. names: {number: line}. [dict(line, kernels, share: of the time of each core that it ran
    these, where: {processor: {line of C++: share of that time on each core}}, state: {what the math waits for: share})], the longest `most` of them."""
    f, groups, wide = fields(samples), info['groups'], len(CORES)
    every = np.bincount(f['core'], minlength=wide)*5/len(ASKED)
    group = np.full((1 << 16, wide), -1, np.int64)          # of a program on a core. What nobody knows has not been there long enough
    for (number, core), index in info['of'].items():
        group[number, core] = index
    f['group'] = group[f['number'], f['core']]
    good, is_pc = f['runs'] & (f['group'] >= 0), f['what'] < 5
    pcs, states = ({k: v[good & some] for k, v in f.items()} for some in (is_pc, ~is_pc))
    numbers = defaultdict(list)
    for n in map(int, np.unique(pcs['number'])):
        numbers[names.get(n, f'program {n}')].append(n)
    kind = np.full(1 << 16, -1, np.int64)
    for i, some in enumerate(numbers.values()):
        kind[some] = i
    pcs['kind'], states['kind'] = kind[pcs['number']], kind[states['number']]
    share = np.bincount(pcs['kind']*wide+pcs['core'], minlength=wide*len(numbers)).reshape(-1, wide)/np.maximum(every, 1)
    chosen = np.argsort(-share.max(1))[:most] if len(numbers) else []
    pcs = {k: v[np.isin(pcs['kind'], chosen)] for k, v in pcs.items()}
    keys = pcs['group'] << 40 | pcs['what'].astype(np.int64) << 32 | pcs['value'] & 0x3fffffff
    unique, back = np.unique(keys, return_inverse=True)
    asked = [(k >> 40, k >> 32 & 0xff, k & 0xffffffff) for k in map(int, unique)]
    said, kernels_ = texts(groups, asked, home, roots)
    at = {text: i for i, text in enumerate(sorted(set(said.values())))}
    line = np.array([at[said[k]] for k in asked], np.int64)[back] if len(unique) else np.zeros(0, np.int64)
    entries, every_text, lists = [], list(at), list(numbers.items())
    for i in map(int, chosen):
        mine, theirs = pcs['kind'] == i, states['kind'] == i
        where = {}
        for r, risc in enumerate(RISCS):
            own = mine & (pcs['what'] == r)
            counts = np.bincount(line[own]*wide+pcs['core'][own], minlength=wide*len(every_text)).reshape(-1, wide)
            where[risc] = {every_text[k]: counts[k]/np.maximum(counts.sum(0), 1) for k in np.flatnonzero(counts.any(1))}
        state = {}
        for key, (word, mask) in BITS.items():
            own = theirs & (states['what'] == 5+word)
            state[key] = float(np.mean((states['value'][own] & mask) != 0)) if own.any() else None
        own = theirs & (states['what'] == 5)
        without = states['value'][own][(states['value'][own] & BITS['math'][1]) == 0]
        for key in 'a', 'b':
            state[f'no {key}'] = float(np.mean((without & BITS[key][1]) == 0)) if len(without) else None
        members, (name, some) = np.unique(pcs['group'][mine]), lists[i]
        entries.append(dict(line=name, kernels=sorted({kernels_[int(g), r] for g in members for r in range(5) if (int(g), r) in kernels_}),
                            numbers=len(some), samples=int(mine.sum()), share=share[i], where=where, state=state))
    return entries


def bands(share):
    """The cores of a program by how long they run it: the one that ends last, some in the middle, and the first one. For few samples each is a few cores."""
    order = np.argsort(-share)
    order = order[share[order] > 0]
    n = len(order)
    if n < 6:
        return [('all', order)]
    wide = max(1, n//20)
    return [('last', order[:wide]), ('middle', order[(n-max(wide, 5))//2:][:max(wide, 5)]), ('first', order[-wide:])]


def page(entry, card, wall=None, least=.05):
    """All about a program on a card. wall: us of a step, or None."""
    share, some = entry['share'], bands(entry['share'])
    there = np.flatnonzero(share)
    text = f'{100*share.max():.1f} % of the time'+(f', {us(share.max()*wall)} us a step' if wall else '')+f' on the core that needs the longest, {100*np.median(share[there]):.1f} % '
    text += f'on the one in the middle, {100*share[there].min():.1f} % on the first one to end. {len(there)} cores of card {card}, {entry["samples"]:,} samples'
    if entry['numbers'] > 1:
        text += f', {entry["numbers"]} programs of the same line'
    rows = []
    for risc, lines in entry['where'].items():
        seen = [(at, [100*float(np.mean(by[cores])) for _, cores in some], few(map(str, np.flatnonzero(by > .5))) if (by > .5).any() else '') for at, by in lines.items()]
        seen = [x for x in sorted(seen, key=lambda x: -max(x[1])) if max(x[1]) >= 100*least and (x[0] != DONE or min(x[1]) < 99)]
        for i, (at, shares, most) in enumerate(seen[:7]):
            rows.append([risc.upper() if not i else '', *(f'{s:.0f}' for s in shares), at, most])
    out = [f'#### {"+".join(entry["kernels"]) or "?"}   {entry["line"]}', text+'.']
    out.append(table(['', *(f'%, {name} ({few(map(str, cores))})' for name, cores in some), 'where', 'more than half of the time there'], rows, left=(0, len(some)+1, len(some)+2)))
    s = entry['state']
    if s['math'] is not None:
        waits = f' When there is none, SrcA is empty in {100*s["no a"]:.0f} % and SrcB in {100*s["no b"]:.0f} %.' if s.get('no a') is not None else ''
        rest = ', '.join(f'{text} {100*s[key]:.0f} %' for key, text in (('unpacking', 'the unpacker works in'), ('unpack_empty', 'the unpack thread has no instruction in'))
                         if s[key] is not None)
        out.append(f'All cores: the math has an instruction in {100*s["math"]:.0f} % of the time.{waits} {rest[:1].upper()+rest[1:]}.')
    return '\n\n'.join(out)


# ---- in the process of the work --------------------------------------------------------------------------------------------------------------
class Watch:
    """A process beside this one for each card of this host, in the order of the mesh. They wait until somebody wants to look."""
    ours = None

    def __init__(self, cards):
        ids = [cards.mesh.get_device_id(cards.tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1]))) for i in range(cards.per_host)]
        numbers = [device_file(cards.tt, i).rsplit('/', 1)[-1] for i in ids]
        self.log = tempfile.TemporaryFile()
        # It gets no file of this process, above all not the lock with which the job holds the cards.
        self.processes = [subprocess.Popen(['./python', '-W', 'ignore', '-B', '-m', 'tools.measure.around', n], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                           env=dict(os.environ, RAPIDTT_MEASURE='probe')) for n in numbers]
        for process in self.processes:
            if process.stdout.readline() != b'ready\n':
                raise self.trouble()

    @classmethod
    def begin(cls, cards, measure=False):
        """Those of this process start to look."""
        cls.ours = cls.ours or cls(cards)
        ahead = getattr(cards, 'ahead', None)               # not every mesh is one of nn/cards.py
        cls.ours.rings = [dict(cores=r.cores, size=r.size, page=int(r.space.config_address())) for r in ahead.rings] if ahead else []
        for process in cls.ours.processes:
            process.stdin.write(json.dumps([[[r['page'], r['cores']] for r in cls.ours.rings], measure]).encode()+b'\n')
            process.stdin.flush()
        cls.ours.start = time.monotonic()
        return cls.ours

    def end(self):
        """[(the samples of a card, what is known about its programs)]."""
        self.seconds = time.monotonic()-self.start
        for process in self.processes:
            try:
                process.stdin.write(b'e')
                process.stdin.flush()
            except BrokenPipeError:
                raise self.trouble() from None
        found = []
        for process in self.processes:
            if not (path := process.stdout.readline().decode().strip()):
                raise self.trouble()
            with open(path, 'rb') as file:
                found.append((np.load(file), pickle.load(file)))
            os.remove(path)
        return found

    def trouble(self):
        self.log.seek(0)
        return RuntimeError('nobody can look at the cards: '+self.log.read().decode(errors='replace')[-1500:])


def kernels():
    """Where TT-Metal has compiled the kernels of this process."""
    roots = [root for name in ('TT_METAL_CACHE', 'TT_METAL_CACHE_DIR') if (root := os.environ.get(name)) and os.path.isdir(root)]
    return [str(p.parent.parent) for root in dict.fromkeys(roots) for some in ('*', '*/*') for p in Path(root).glob(f'{some}/kernels')]


def summary(chosen, wall):
    """chosen: [(card, entry)]. A line for each program: where the processors of the core are that ends last, and in how many % of the time that it runs there."""
    def place(entry, risc, cores):
        lines = {at: 100*float(np.mean(by[cores])) for at, by in entry['where'][risc].items()}
        at = max((x for x in lines if x != DONE), key=lines.get, default=None)
        if at is None or lines.get(DONE, 0) > 90:
            return ''
        return f'{" > ".join(at.partition("  `")[0].partition("  in ")[0].split(" > ")[-2:])} {lines[at]:.0f}'
    rows = []
    for i, (card, e) in enumerate(chosen, 1):
        _, cores = bands(e['share'])[0]
        last, middle = e['share'].max(), np.median(e['share'][e['share'] > 0])
        rows.append([i, '+'.join(e['kernels']) or '?', e['numbers'], us(last*wall) if wall else '', f'{100*last:.1f}', f'{100*middle:.1f}', f'{card}: {few(map(str, cores))}',
                     *(place(e, risc, cores) for risc in RISCS), '' if e['state']['math'] is None else f'{100*e["state"]["math"]:.0f}'])
    return table(['#', 'program', 'x', 'us a step', '%, last', '%, middle', 'the last cores', *(risc.upper() for risc in RISCS), 'math, %'], rows, left=(1, 6, 7, 8, 9, 10, 11))


def report(name, found, names=None, wall=None, most=8, first=0):
    """found: of Watch.end(). names: for each card {number of a program: the line that sent it}, if it is not in the notes of calls.py. wall: us of a step.
    Returns [(card, entries)] and the text, which shows of each program the card where a core needs the longest."""
    home, roots = Path(importlib.util.find_spec('ttnn').origin).parent, kernels()
    text, all_, best = [f'### Where the cores are: {name}'], [], {}
    for i, (samples, info) in enumerate(found):
        samples = samples[(samples >> 55 & 0xf) < CLOCK]
        f = fields(samples)
        entries = programs(samples, info, home, roots, names[i] if names else noted(np.unique(f['number']).tolist()), most)
        all_.append((first+i, entries))
        for e in entries:
            if e['line'] not in best or e['share'].max() > best[e['line']][1]['share'].max():
                best[e['line']] = first+i, e
        idle, unknown = (100*np.mean(x) if len(samples) else 0 for x in (~f['runs'], f['runs'] & ~np.isin(f['number'].astype(int)*256+f['core'], [n*256+k for n, k in info['of']])))
        text.append(f'Card {first+i}: {len(samples):,} samples in {info["seconds"]:.1f} s, {info["seconds"]*len(CORES)*len(ASKED)/max(1, len(samples))*1e3:.1f} ms for a round of all '
                    f'cores. In {idle:.0f} % of them the core had no program to do, in {unknown:.1f} % nobody knows its kernels.')
        if unknown > 5:
            text.append('Messages that make no sense: '+'; '.join(f'{n}: {words}' for n, words in list(info.get('trouble', {}).items())[:3]))
    chosen = sorted((x for x in best.values() if x[1]['share'].max() > .01), key=lambda x: -x[1]['share'].max())[:most]
    if chosen:
        text += ['How long the core that ends last and the one in the middle run each program, and where the processors of the last ones are most of that time, and in how '
                 'many % of it (nothing: the kernel is done):',
                 summary(chosen, wall), *(page(e, card, wall) for card, e in chosen)]
    return all_, '\n\n'.join(text)


def keep(name, found, seconds, steps=None):
    """For the folder of the results of a run, if there is one."""
    if out := os.environ.get('RAPIDTT_TTTOOLS_OUT'):
        rows = [dict(card=card, entries=[dict(e, share=e['share'].round(4).tolist(), where={r: {t: by.round(3).tolist() for t, by in lines.items() if by.max() > .01}
                                                                                         for r, lines in e['where'].items()}) for e in some]) for card, some in found]
        Path(out, f'cores-{len(list(Path(out).glob("cores-*.json")))}.json').write_text(json.dumps(dict(name=name, seconds=seconds, steps=steps, cards=rows)))


@contextmanager
def cores(cards, name, steps=None, most=8):
    """What all cores do while the block runs. steps: how many steps it does, if the times shall be those of a step."""
    if 'RAPIDTT_SIMULATED' in os.environ:
        yield None
        return
    found, watch = dict(cards=[]), Watch.begin(cards)
    try:
        yield found
        cards.tt.synchronize_device(cards.mesh)
    finally:
        seen = watch.end()
    try:
        found['cards'], text = report(name, seen, None, 1e6*watch.seconds/steps if steps else None, most, cards.first)
        print('\n'+text+'\n', file=sys.stderr, flush=True)
        keep(name, found['cards'], watch.seconds, steps)
    finally:
        cards.meet()                                        # this may take the other host longer than a card waits for it


if __name__ == '__main__':
    beside(*sys.argv[1:])
