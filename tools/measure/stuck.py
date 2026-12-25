"""Where the cards stand when the host has waited too long: which cores have not finished, what they run, and at which line of it each processor is.

    bin/rapidtt serve and tools.measure have TT-Metal run this as soon as it gives up waiting. That is before the host learns of it, and so before
    anybody resets a card. What it prints goes to the log. Until then it costs nothing: no kernel is another one, and nobody looks at the cards.
    By hand, while a process that has the cards still waits: RAPIDTT_MEASURE=probe bin/rapidtt python -B -m tools.measure.stuck

It reads the memory of the cores and their debug bus through the driver, beside TT-Metal. The mailboxes of a core say what it runs and which of its processors
have not finished. The kernels that run have no line numbers. So the code in the memory of a core is looked up among the compiled kernels, and that one is
linked once more, with line numbers: the code stays the same to the byte, and that is checked.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import glob
import importlib.util
import linecache
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple

from rapidtt.weight_dma import _check, _driver

from .calls import noted
from .probe import FIRMWARE, PC, SELECT, SHOWN, sections
from .table import table

# The cores that compute, as the NoC of a card calls them, in the order of nn/launch.py. The column behind them is of the dispatcher.
WIDE = 11
CORES = [(x, y) for y in range(2, 12) for x in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13)]
DISPATCHER = [(14, y) for y in range(2, 12)]
RISCS = 'brisc', 'ncrisc', 'trisc0', 'trisc1', 'trisc2'
# The mailboxes in the L1 of a core, and where things are in them: offsetof(mailboxes_t, ...) of the compiler for the cards, with the headers of TT-Metal
# 0.84.0 (hw/inc/hostdev/dev_msgs.h). SYNC has a byte for each processor but the first, 0 when it has finished. A program is in one of 8 slots.
BOX, SYNC, SLOT, LAUNCH, GO, RING = 96, 8, 12, 16, 1168, 1472
PLACE, MAGIC, WORKERS = 3163, 3172, (0x50ec09a3, 0x4021fa16)                    # x and y in the grid, and what a core that computes, or dispatches, has there
SIZES = dict(launch=144, ring=32)
RUNS = 0x80                         # RUN_MSG_GO
LOOKS, OUTSIDE = 8, 'in the firmware'                       # at each processor
# Not the files of a kernel: what they are made with.
LIBRARY = re.compile(r'/tt_metal/(hw|tt-llk|hostdevcommon|api|third_party)/|/sfpi/|/compiler/')
WRAPPERS = 'brisck.cc', 'ncrisck.cc', 'trisck.cc', 'substitutes.cpp', 'firmware_common.h', 'chlkc_list.h'                  # of TT-Metal, around the main function
FLAGS = ('-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 -flto-partition=one -ffast-math -fno-finite-math-only -fsigned-zeros '
         '-fno-associative-math -fno-exceptions -fno-rtti -fno-use-cxa-atexit -fno-tree-loop-distribute-patterns --param=min-pagesize=0 -nostartfiles '
         '-Wl,-z,max-page-size=16 -Wl,-z,common-page-size=16 -Wl,--emit-relocs -g').split()


# ---- a card ----------------------------------------------------------------------------------------------------------------------------
class Chip:
    def __init__(self, number, home):
        """home: of TT-NN, whose driver this is."""
        self.file, self.lib, self.dev = f'/dev/tenstorrent/{number}', _driver(SimpleNamespace(__file__=str(home/'__init__.py'))), c.c_void_p()
        _check(self.lib.tt_device_open(self.file.encode(), c.byref(self.dev), 0), f'open {self.file}')

    def read(self, at, address, size):
        buffer = c.create_string_buffer(size)
        _check(self.lib.tt_noc_read(self.dev, *at, address, buffer, size), f'read from {self.file}')
        return buffer.raw

    def fill(self, at, address, data):
        _check(self.lib.tt_noc_write(self.dev, *at, address, data, len(data)), f'write to {self.file}')

    def write(self, at, address, word):
        _check(self.lib.tt_noc_write32(self.dev, *at, address, word), f'write to {self.file}')

    def register(self, at, address):
        """32 bits at once: read() goes through memory in other pieces, and gets zeros from the registers."""
        word = c.c_uint32()
        _check(self.lib.tt_noc_read32(self.dev, *at, address, c.byref(word)), f'read from {self.file}')
        return word.value

    def pc(self, at, risc):
        """Every access goes its own way, and what is read can be older than what was written before."""
        self.write(at, SELECT, PC[risc])
        for _ in range(100):
            if self.register(at, SELECT) == PC[risc]:
                break
        return self.register(at, SHOWN) & 0x3fffffff


class Core(NamedTuple):
    name: str                       # its number, or what it is
    at: tuple
    program: int                    # host_assigned_id: the lower 16 bits are the number under which the real-time profiler reports it
    code: dict                      # {processor: (address, bytes)} of the kernels that have not finished
    flags: dict                     # {address: value} of its semaphores


def cores(chip):
    """(the cores that run a program, how many have none, the names of those that make no sense)."""
    running, rest, odd = [], 0, []
    for name, at in [(str(i), at) for i, at in enumerate(CORES)]+[('dispatcher', at) for at in DISPATCHER]:
        box = chip.read(at, BOX, MAGIC+4)
        x, y, (magic,) = box[PLACE], box[PLACE+1], struct.unpack_from('<I', box, MAGIC)
        slot, ring = (struct.unpack_from('<I', box, k)[0] for k in (SLOT, RING))
        if magic not in WORKERS or (x, y) != (CORES.index(at) % WIDE if at in CORES else WIDE, at[1]-2) or slot > 7 or ring > 8:
            odd.append(f'{at[0]}-{at[1]}')
            continue
        if box[GO+SIZES['ring']*ring+4*slot+3] != RUNS:
            rest += name != 'dispatcher'
            continue
        config = LAUNCH+SIZES['launch']*slot
        base, = struct.unpack_from('<I', box, config)
        flags, buffers = struct.unpack_from('<H', box, config+16)[0], struct.unpack_from('<H', box, config+24)[0]
        offsets, sizes = (struct.unpack_from('<5I', box, config+k) for k in (52, 72))
        program, enabled = struct.unpack_from('<2I', box, config+108)
        starts = [base+k & 0xffffffff for k in offsets]     # as the firmware adds them: the code of a recorded program can be in front of the rest
        code = {risc: (starts[i], chip.read(at, starts[i], sizes[i]+3 & ~3)[:sizes[i]]) for i, risc in enumerate(RISCS)
                if enabled >> i & 1 and 0 < sizes[i] < 1 << 18 and (not i or box[SYNC+i-1])}
        words = chip.read(at, base+flags, buffers-flags) if 0 < buffers-flags <= 1024 else b''
        running.append(Core(name, at, program, code, {base+flags+k: struct.unpack_from('<I', words, k)[0] for k in range(0, len(words), 16)}))
    return running, rest, odd


# ---- the lines of code -------------------------------------------------------------------------------------------------------------------
def segments(head):
    """[(offset in the file, size)] of what TT-Metal puts into the memory of a core for a kernel, one behind the other: its code, and then what its variables
    begin with. head: the start of the file, for a RISC-V."""
    if head[:4] != b'\x7fELF':
        return [(0, 0)]
    start, size, count = struct.unpack_from('<I', head, 28)[0], *struct.unpack_from('<2H', head, 42)
    some = [struct.unpack_from('<8I', head, start+i*size) for i in range(count)]
    return [(offset, length+3 & ~3) for kind, offset, _, _, length, *_ in some if kind == 1 and length] or [(0, 0)]


def compiled(risc, codes, roots):
    """{code: the file of the kernel}, for those that are among the kernels that TT-Metal has compiled into these directories. Several can have the same code,
    from other files or from earlier versions of this one, with other lines. TT-Metal writes the file again whenever it loads a kernel: the newest one runs."""
    first, found = defaultdict(list), {}
    for code in codes:
        first[code[:64]].append(code)
    for root in roots:
        for path in glob.iglob(f'{root}/*/kernels/*/*/{risc}/{risc}.elf.xip.elf'):
            with open(path, 'rb') as file:
                head = file.read(4096)
                offset, size = segments(head)[0]
                if some := first.get(head[offset:offset+64]):
                    code, when = (head+file.read())[offset:offset+size], os.fstat(file.fileno()).st_mtime_ns
                    found.update((x, max(found.get(x, (0, '')), (when, path.removesuffix('.xip.elf')))) for x in some if x[:size] == code[:len(x)])
    return {code: path for code, (_, path) in found.items()}


class Lines:
    """The same kernel with line numbers. path: <cache>/<key>/kernels/<name>/<hash>/<processor>/<processor>.elf"""
    def __init__(self, path, home, folder):
        path = Path(path)
        risc, key, tools = path.stem, path.parents[4], home/'runtime/sfpi/compiler/bin'
        self.name, self.lookup, self.elf = path.parents[2].name, tools/'riscv-tt-elf-addr2line', Path(folder)/f'{path.parents[1].name}-{risc}.elf'
        symbols = next(p for p in (key/f'firmware/{risc}/{risc}_weakened.elf', home/f'tt_metal/pre-compiled/{key.name}/{risc}/{risc}_weakened.elf') if p.exists())
        scripts, first = home/'runtime/hw/toolchain/blackhole', sections(path)['.text']
        for level in ('-O3', '-O2') if risc.startswith('trisc') else ('-O2', '-O3'):
            said = subprocess.run([tools/'riscv-tt-elf-g++', *FLAGS, level, '-mcpu=tt-bh'+'-tensix'*risc.startswith('trisc'), f'-Wl,--just-symbols={symbols}',
                                   f'-T{scripts}/kernel_{risc}.ld', f'-L{scripts}', *path.parent.glob('*.o'), home/'runtime/hw/lib/blackhole/substitutes.o',
                                   '-o', self.elf], capture_output=True, text=True, cwd=folder)
            if said.returncode:
                raise RuntimeError(f'{self.name} cannot be linked: {said.stderr[-300:]}')
            again = sections(self.elf)['.text']
            self.start, self.exact = again[0], again[1] == first[1]
            if self.exact:
                break

    def of(self, offsets):
        """{offset in the code: [(file, line)...] from the main function inwards}."""
        said = subprocess.run([self.lookup, '-a', '-i', '-e', self.elf, *(hex(self.start+k) for k in offsets)], capture_output=True, text=True, check=True).stdout
        found = {}
        for line in said.splitlines():
            if re.fullmatch('0x[0-9a-f]+', line):
                found[int(line, 16)-self.start] = frames = []
            else:
                file, _, number = line.partition(' ')[0].rpartition(':')
                frames.insert(0, (file, int(number) if number.isdigit() else 0))
        return {k: [f for f in frames if os.path.basename(f[0]) not in WRAPPERS] for k, frames in found.items()}


def shown(frames, source=linecache.getline):
    """nn_wire.cpp:120 > nn_wire.cpp:88 > nn_tell.hpp:40  while (*flag < n) {}: the lines of the kernel, and the text of the last one."""
    own = [f for f in frames if not LIBRARY.search(f[0])] or frames[:1]
    if not own:
        return 'the frame that TT-Metal puts around a kernel'
    names, inside = [f'{os.path.basename(file)}:{line}' for file, line in own], next((f for f in frames if f not in own), None)
    text = ' '.join(source(*own[-1]).split())
    return ' > '.join(dict.fromkeys(names))+(f'  `{text[:90]}`' if text else '')+(f'  in {os.path.basename(inside[0])}:{inside[1]}' if inside else '')


# ---- the report --------------------------------------------------------------------------------------------------------------------------
def few(names):
    """0-35, 37 of the numbers of cores."""
    numbers, out = sorted(int(n) for n in names if n.isdigit()), [n for n in dict.fromkeys(names) if not n.isdigit()]
    for n in numbers:
        if out and isinstance(out[-1], list) and out[-1][1] == n-1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ', '.join(x if isinstance(x, str) else f'{x[0]}-{x[1]}' if x[1] > x[0] else str(x[0]) for x in out)


def report(file, running, rest, odd, where, names):
    """where: {(name of a core, its place, processor): (kernel, line, how many of LOOKS)}. names: {number: the line of Python that sent this program}."""
    busy = [core for core in running if core.name != 'dispatcher']
    text = [f'### {file}: {len(busy)} of {len(busy)+rest} cores have not finished']
    if odd:
        text.append(f'The mailboxes of {len(odd)} cores make no sense, as if somebody had written over them: {", ".join(odd)}.')
    if not busy:
        text.append('So nobody computes. The dispatcher, a link between the cards or the host waits for something else.')
    for program in dict.fromkeys(core.program for core in running):
        some, rows = [core for core in running if core.program == program], defaultdict(list)
        for core in some:
            for risc in core.code:
                rows[risc, *where.get((core.name, core.at, risc), ('?', '?', 0))[:2]].append(core)
        body = [[len(those), risc.upper(), kernel, line, few([core.name for core in those])] for (risc, kernel, line), those in
                sorted(rows.items(), key=lambda x: (RISCS.index(x[0][0]), len(x[1])))]
        what = 'the dispatcher' if some[0].name == 'dispatcher' else f'program {program & 0xffff}: {names.get(program & 0xffff, "nobody has noted the line that sent it")}'
        text += [what, table(['cores', 'processor', 'kernel', 'is at', 'which'], body, left=(1, 2, 3, 4)) if body else 'All kernels have finished, but not the firmware.']
        flags = []
        for i in range(max((len(core.flags) for core in some), default=0)):
            values = defaultdict(list)
            for core in some:
                if i < len(core.flags):
                    values[list(core.flags.values())[i]].append(core.name)
            flags.append(f'{i}: '+', '.join(f'{value} on {few(those)}' for value, those in sorted(values.items(), key=lambda x: len(x[1]))))
        if flags and some[0].name != 'dispatcher':
            text.append('Semaphores: '+'; '.join(flags)+'.')
    return '\n\n'.join(text)


def look(chip, home, roots):
    """The report of a card."""
    running, rest, odd = cores(chip)
    at = defaultdict(Counter)
    for _ in range(LOOKS):
        for core in running:
            for risc in core.code:
                at[core.name, core.at, risc][chip.pc(core.at, risc)] += 1
    where, codes = {}, defaultdict(set)
    for core in running:
        for risc, (_, code) in core.code.items():
            codes[risc].add(code)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(8) as pool:
        files = dict(zip(codes, pool.map(lambda risc: compiled(risc, codes[risc], roots), codes)))
        paths = sorted({path for some in files.values() for path in some.values()})

        def linked(path):
            try:
                return Lines(path, home, folder)
            except Exception as exc:                        # noqa: BLE001 - the other kernels still have lines
                return exc
        lines, offsets = dict(zip(paths, pool.map(linked, paths))), defaultdict(set)
        for core in running:
            for risc, (start, code) in core.code.items():
                offsets[files[risc].get(code)].update(pc-start for pc in at[core.name, core.at, risc] if 0 <= pc-start < len(code))
        found = {path: lines[path].of(sorted(some)) for path, some in offsets.items() if some and isinstance(lines.get(path), Lines)}
        for core in running:
            for risc, (start, code) in [*core.code.items()]:
                path, seen = files[risc].get(code), Counter()
                for pc, n in at[core.name, core.at, risc].items():
                    k = pc-start
                    seen[shown(found[path][k]) if path in found and k in found[path] else f'byte {k} of {len(code)}' if 0 <= k < len(code) else
                         OUTSIDE if pc in FIRMWARE[risc] else f'address {pc:#x}, and its code begins at {start:#x}'] += n
                if risc == 'brisc' and seen[OUTSIDE] == LOOKS:                          # its kernel is done, and it waits for the other processors
                    del core.code[risc]
                    continue
                line, n = seen.most_common(1)[0]
                kernel = lines.get(path, 'not among the compiled ones')
                name = kernel.name+' (another code: the lines can be wrong)'*(not kernel.exact) if isinstance(kernel, Lines) else str(kernel)
                where[core.name, core.at, risc] = name, line, n
    numbers = sorted({core.program & 0xffff for core in running if core.name != 'dispatcher'})
    return report(chip.file, running, rest, odd, where, noted(numbers))


# ---- the report of all cards of this host -------------------------------------------------------------------------------------------------
def visible():
    """The numbers of the cards of this job. One that has all cards of a host gets no list of them."""
    return os.environ.get('TT_VISIBLE_DEVICES', '').split(',') if os.environ.get('TT_VISIBLE_DEVICES') else sorted(
        name for name in os.listdir('/dev/tenstorrent') if name.isdigit())


def main():
    from . import niu
    home = Path(importlib.util.find_spec('ttnn').origin).parent
    roots = [root for name in ('TT_METAL_CACHE', 'TT_METAL_CACHE_DIR') if (root := os.environ.get(name)) and os.path.isdir(root)]
    roots = [found for root in dict.fromkeys(roots) for found in (root, f'{root}/tt-metal-cache') if glob.glob(f'{found}/*/kernels')]
    for number in visible():
        for way in niu.Probe, Chip:                         # by NoC 1, and if a card does not answer there any more, by NoC 0
            try:
                chip = way(number, home)
                print(niu.report(chip), file=sys.stderr, flush=True)
                print('\n'+look(chip, home, roots)+'\n', file=sys.stderr, flush=True)
                break
            except Exception as exc:                        # noqa: BLE001 - the other card can still be looked at
                print(f'\n### /dev/tenstorrent/{number}: nobody can say where it stands: {type(exc).__name__}: {exc}\n', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
