"""Which kernels end before all that they have asked of the NoC is done: those of all programs of a run at once.

    python3 -B -m tools.measure --passes left --cards 1 --test tests.test_x.Net.test_step

A kernel that moves data starts with the counters that the hardware has at that time. If the one before it has left something under way, that is counted
later, and the barriers of the new one wait for ever. This happens rarely, and never twice in the same place. TT-Metal can check it (the ASSERTs of
brisck.cc), but it stops at the first kernel, and it does not look whether the writes have arrived.

This pass runs the test with a copy of TT-Metal whose frames around the kernels count instead (left.hpp), in the L1 of the cores. passes/env.sh calls
make() before the test, clear() too, and report() behind it. Nothing stops, also not a kernel that would have waited for ever.
"""
from collections import Counter, defaultdict
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import NamedTuple

from .calls import noted
from .stuck import CORES, Chip, few, visible
from .table import table

HERE = Path(__file__).parent
FRAMES, API = 'tt_metal/hw/firmware/src/tt-1xx/', 'tt_metal/hw/inc/internal/tt-1xx/blackhole/'
COMPILER = 'runtime/sfpi/compiler/bin/riscv-tt-elf-g++'
# The mailbox of the profiler (offsetof(mailboxes_t, profiler) behind the 96 bytes before the mailboxes), and struct Table of left.hpp in it.
PLACE, HEAD, SEAT, SEATS = 96+3200, 64, 80, 64
KINDS = 'reads', 'writes (gone)', 'writes (there)', 'atomics', 'posted writes (gone)'                   # enum Kind of left.hpp
RISCS = 'BRISC', 'NCRISC'


# ---- a copy of TT-Metal ----------------------------------------------------------------------------------------------------------------
def changed(text, *pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise RuntimeError(f'TT-Metal is another one: {old!r} is there {text.count(old)} times')
        text = text.replace(old, new)
    return text


def files(home):
    """{path in TT-NN: what is in it instead}."""
    api = (home/API/'noc_nonblocking_api.h').read_text()
    for kind, counter, sent in (('READS', 'RD_RESP_RECEIVED', 'reads_num_issued'), ('SENT', 'NONPOSTED_WR_REQ_SENT', 'nonposted_writes_num_issued'),
                                ('ACKS', 'WR_ACK_RECEIVED', 'nonposted_writes_acked'), ('ATOMICS', 'ATOMIC_RESP_RECEIVED', 'nonposted_atomics_acked'),
                                ('POSTED', 'POSTED_WR_REQ_SENT', 'posted_writes_num_issued')):
        api = changed(api, (f'return (NOC_STATUS_READ_REG(noc, NIU_MST_{counter}) == noc_{sent}[noc]);',
                            f'return tt_left::asked(tt_left::{kind}, noc, NOC_STATUS_READ_REG(noc, NIU_MST_{counter}), noc_{sent}[noc]);'))
    for counter in 'REQS_OUTSTANDING_ID', 'WRITE_REQS_OUTGOING_ID':
        api = api.replace(f'return (NOC_STATUS_READ_REG(noc, NIU_MST_{counter}(transcation_id)) == 0);',
                          f'return tt_left::by_id(noc, transcation_id, NOC_STATUS_READ_REG(noc, NIU_MST_{counter}(transcation_id)) == 0);')
    number = '    NOC_CMD_BUF_WRITE_REG(noc, cmd_buf, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(trid));\n}\n'               # ncrisc_noc_set_transaction_id
    api = changed(api, (number, '    tt_left::gives(noc, cmd_buf, trid);\n'+number))
    first = 'inline __attribute__((always_inline)) bool ncrisc_dynamic_noc_reads_flushed(uint32_t noc) {\n'
    found = {API+'left.hpp': (HERE/'left.hpp').read_text(), API+'noc_nonblocking_api.h': changed(api, (first, '#include "left.hpp"\n'+first))}
    for name in 'brisck.cc', 'ncrisck.cc':
        found[FRAMES+name] = changed((home/FRAMES/name).read_text(), ('noc_local_state_init(NOC_INDEX);\n', 'noc_local_state_init(NOC_INDEX);\n        tt_left::begin();\n'),
                                     (' kernel_main();\n', ' kernel_main();\n    if constexpr (NOC_MODE == DM_DEDICATED_NOC) tt_left::end(LEFT_NAME);\n'))
    # Every kernel learns its name, as a number. The headers that TT-Metal compiles beforehand must not know it, or they are of no use.
    found[COMPILER] = f'''#!/bin/sh
case $PWD in
*/kernels/*/*/*)                    # NAME/HASH/PROCESSOR
    kernel=${{PWD%/*/*}}
    set -- "-DLEFT_NAME=$(printf %s "${{kernel##*/}}" | cksum | cut -d ' ' -f 1)u" "$@"
esac
exec {home/COMPILER} "$@"
'''
    return found


def copy(source, place, own):
    """A directory with all that `source` has, but other files at these paths: {path: text}."""
    place.mkdir(parents=True)
    inside = defaultdict(dict)
    for path, text in own.items():
        first, _, rest = path.partition('/')
        inside[first][rest] = text
    for entry in source.iterdir():
        if entry.name not in inside:
            (place/entry.name).symlink_to(entry)
    for name, some in inside.items():
        if '' in some:
            (place/name).write_text(some[''])
            (place/name).chmod(0o755)
        else:
            copy(source/name, place/name, some)


def make(place):
    home = Path(importlib.util.find_spec('ttnn').origin).resolve().parent
    copy(home, Path(place), files(home))


# ---- what the cores have counted ---------------------------------------------------------------------------------------------------------
class Seat(NamedTuple):
    """struct Seat of left.hpp. The kinds are bits: what was left at the end, what nobody had asked for, what was late from the one before, what it asks for."""
    place: tuple                    # (card, number of the core, processor)
    index: int                      # among all of the core
    name: int
    runs: int
    left: int
    nobody: int
    late: int
    asks: int
    nocs: int
    counts: tuple                   # runs that left some of each kind
    lates: int
    program: int                    # of the last run that got something late, and
    prior: int                      # 1 + the index of the one before it
    before: int                     # bits
    programs: tuple


def seats(place, memory):
    """All kernels that a core has counted. memory: struct Table."""
    for index in range(2*SEATS):
        words = struct.unpack_from('<15I8H', memory, HEAD+SEAT*index)
        name, runs, kinds, nocs, *counts, lates, last = words[:11]
        if name:
            yield Seat((*place, index//SEATS), index, name, runs, *kinds.to_bytes(4, 'little'), nocs, tuple(counts), lates, last & 0xffff, last >> 16,
                       sum(w << 32*i for i, w in enumerate(words[11:15])), tuple(p for p in words[15:] if p))


def chips():
    home = Path(importlib.util.find_spec('ttnn').origin).parent
    return [Chip(number, home) for number in visible()]


def clear():
    for chip in chips():
        for at in CORES:
            chip.fill(at, PLACE, bytes(HEAD+2*SEATS*SEAT))


# ---- the report --------------------------------------------------------------------------------------------------------------------------
def kinds(bits):
    return ', '.join(name for i, name in enumerate(KINDS) if bits >> i & 1)


def rows(found, names):
    """found: the seats of all cores. One entry for the kernels of one name on one processor, the dangerous ones first: {'kernel': ...}."""
    groups, of = defaultdict(list), {}
    for seat in found:
        groups[names.get(seat.name, str(seat.name)), seat.place[2]].append(seat)
        of[seat.place[:2], seat.index] = seat
    behind, late = defaultdict(lambda: defaultdict(int)), defaultdict(Counter)
    for seat in found:
        for index in range(2*SEATS):
            if seat.before >> index & 1 and (first := of.get((seat.place[:2], index))):
                behind[names.get(first.name, str(first.name)), first.place[2]][names.get(seat.name, str(seat.name))] |= seat.asks
        if seat.lates and (first := of.get((seat.place[:2], seat.prior-1))):
            late[names.get(first.name, str(first.name)), first.place[2]][names.get(seat.name, str(seat.name)), kinds(seat.late), seat.program] += seat.lates
    entries = []
    for key, some in groups.items():
        left, nobody = (sum({1 << k for s in some for k in range(len(KINDS)) if getattr(s, what) >> k & 1}) for what in ('left', 'nobody'))
        if not left | nobody | bool(late[key]):
            continue
        waits = {name: asks & (left | nobody) for name, asks in behind[key].items()}
        entries.append(dict(kernel=key[0], processor=RISCS[key[1]], nocs=sorted({n for s in some for n in (0, 1) if s.nocs >> n & 1}), cores=len(some),
                            runs=sum(s.runs for s in some), left={KINDS[k]: sum(s.counts[k] for s in some) for k in range(len(KINDS)) if (left | nobody) >> k & 1},
                            nobody=[KINDS[k] for k in range(len(KINDS)) if nobody >> k & 1], by_id=any(s.asks >> len(KINDS) & 1 for s in some),
                            late=[dict(kernel=k, kinds=what, program=program, runs=n) for (k, what, program), n in late[key].most_common()],
                            next={name: kinds(bits) for name, bits in sorted(waits.items()) if bits}, programs=sorted({p for s in some for p in s.programs})))
    return sorted(entries, key=lambda e: (-sum(x['runs'] for x in e['late']), not e['next'], -max([n/e['runs'] for n in e['left'].values()], default=0), e['kernel']))


def shown(entries, lines, full=0):
    """lines: {number of a program: the line of Python that sent it}."""
    def sent(numbers):
        some = list(dict.fromkeys(lines[n].split('  ', 1)[-1] for n in numbers if n in lines))
        return '; '.join(some[:2])+f'; and {len(some)-2} others'*(len(some) > 2) if some else ', '.join(map(str, numbers[:3]))
    text = ['### Kernels that end before all is done on the NoC']
    if full:
        text.append(f'{full} times a kernel found no room on its core, and nobody knows what it left: run fewer tests at once.')
    if not entries:
        return '\n\n'.join([*text, 'There are none.'])
    text.append('In a run a kernel `left` something if the hardware had not finished it when the kernel ended. `nobody asks`: no barrier has looked for it since the last '
                'one was sent, whether it was done by then or not. A kernel that has the same NoC of the core next, and waits for the same kind, can then '
                'wait for ever: these are named, and those rows come first.')
    body = []
    for i, e in enumerate(entries, 1):
        what = '; '.join(f'{kind}: {n/e["runs"]:.0%} of the runs'+', nobody asks'*(kind in e['nobody']) for kind, n in e['left'].items())
        body.append([i, f'{e["kernel"]}', f'{e["processor"]}, NoC {"+".join(map(str, e["nocs"]))}', what+' (it also asks by number)'*e['by_id'],
                     e['cores'], f'{e["runs"]:,}', '; '.join(f'{name}: {bits}' for name, bits in e['next'].items()) or 'nobody', sent(e['programs'])])
    text.append(table(['#', 'kernel', 'on', 'left', 'cores', 'runs', 'who waits for it behind', 'some of the lines that sent it'], body, left=(1, 2, 3, 6, 7)))
    came = [[x['runs'], x['kernel'], x['kinds'], e['kernel'], sent([x['program']])] for e in entries for x in e['late']]
    text.append('#### What came late\n\n'+('These kernels had more from the NoC than they had asked for: it was from the one before them. With TT-Metal as it is, a '
                'barrier for this kind never ends.\n\n'+table(['runs', 'kernel', 'what', 'behind', 'sent by'], came, left=(1, 2, 3, 4)) if came else
                'Nothing, in this run.'))
    return '\n\n'.join(text)


def numbers(names):
    """{LEFT_NAME: name of the kernel}."""
    return {int(subprocess.run(['cksum'], input=name.encode(), capture_output=True, check=True).stdout.split()[0]): name for name in names}


def report(cache, out):
    """cache: where the kernels of this pass have been compiled."""
    names, found, full = numbers({p.name for some in ('*', '*/*') for p in Path(cache).glob(f'{some}/kernels/*')}), [], 0
    for chip in chips():
        for i, at in enumerate(CORES):
            memory = chip.read(at, PLACE, HEAD+2*SEATS*SEAT)
            full += int.from_bytes(memory[:4], 'little')
            found += seats((chip.file[-1], i), memory)
    entries = rows(found, names)
    lines = noted({p for e in entries for p in (*e['programs'], *(x['program'] for x in e['late']))})
    said = shown(entries, lines, full)
    Path(out, 'left.json').write_text(json.dumps(dict(entries=entries, lines=lines, full=full, kernels=len({(s.name, s.place[2]) for s in found}),
                                                      runs=sum(s.runs for s in found)), indent=1))
    Path(out, 'left.md').write_text(said+'\n')
    seen = sorted({names.get(s.name, str(s.name)) for s in found})
    print(f'\n{said}\n\n{sum(s.runs for s in found):,} runs of {len(seen)} kernels were looked at, on cores {few({str(s.place[1]) for s in found})}: '
          f'{", ".join(seen)}\n', file=sys.stderr, flush=True)


if __name__ == '__main__':
    dict(make=make, clear=clear, report=report)[sys.argv[1]](*sys.argv[2:])
