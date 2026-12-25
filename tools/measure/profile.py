"""What the cores did in a program: the times of their five processors and the counters of the hardware, from TT-Metal's device profiler.

It needs a build of TT-Metal with the profiler (passes/env.sh). There a core notes when its kernels start and end, and with
TT_METAL_PROFILE_PERF_COUNTERS=47 the math processor starts the counters with its kernel, and BRISC stops them when all five are done. The notes
of a core have room for 18 programs, and what comes after them is lost without a word. So whoever runs programs calls drain() every few of them.
"""
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

ROOM = 10                           # programs between two drains
RISCS = 'NCRISC', 'BRISC', 'TRISC_0', 'TRISC_1', 'TRISC_2'
THREADS = '0', '1', '2'
# The counters in the order in which BRISC reads them (tt_metal/tt-llk/tools/include/perf_counters/blackhole.h): 47 is FPU, PACK, UNPACK, L1_0, INSTRN.
# A count is the number of clocks in which the thing was so, and each comes with the clocks of the whole window.
COUNTERS = [
    'FPU', 'SFPU', 'MATH',
    'PACKER0_DEST_READ_REQ', 'PACKER_BUSY', 'DEST_READ_GRANTED_0', 'MATH_NOT_STALLED_DEST_WR_PORT', 'MATH_NOT_SCOREBOARD_STALLED',
    'MATH_SRC_DATA_READY', 'MATH_NOT_D2S_STALLED', 'MATH_INSTRN_STARTED', 'MATH_INSTRN_AVAILABLE', 'SRCB_WRITE_REQ', 'SRCA_WRITE_REQ',
    'UNPACK0_BUSY_THREAD0', 'UNPACK1_BUSY_THREAD0', 'UNPACK0_BUSY_THREAD1', 'UNPACK1_BUSY_THREAD1', 'SRCB_WRITE_NOT_BLOCKED_OVR',
    'SRCB_WRITE_NOT_BLOCKED_PORT', 'SRCA_WRITE_NOT_BLOCKED_OVR', 'SRCA_WRITE_NOT_BLOCKED_PORT', 'SRCA_WRITE_TID_EVEN', 'SRCB_WRITE_TID_EVEN',
    'SRCA_WRITE_TID_ODD', 'SRCB_WRITE_TID_ODD',
    *(f'L1_0_{port}{grant}' for grant in ('', '_GRANT') for port in (
        'UNPACKER_0', 'UNPACKER_1_ECC', 'TDMA_BUNDLE_0', 'TDMA_BUNDLE_1', 'NOC_RING0_OUTGOING_0', 'NOC_RING0_OUTGOING_1',
        'NOC_RING0_INCOMING_0', 'NOC_RING0_INCOMING_1')),
    *(f'{kind}_INSTRN_AVAILABLE_{t}' for kind in ('CFG', 'SYNC', 'THCON', 'MOVE', 'MATH', 'UNPACK', 'PACK') for t in THREADS),
    *(f'THREAD_STALLS_{t}' for t in THREADS),
    'WAITING_FOR_SRCA_CLEAR', 'WAITING_FOR_SRCB_CLEAR', 'WAITING_FOR_SRCA_VALID', 'WAITING_FOR_SRCB_VALID',
    *(f'WAITING_FOR_{what}_{t}' for t in THREADS for what in (
        'THCON_IDLE', 'UNPACK_IDLE', 'PACK_IDLE', 'MATH_IDLE', 'NONZERO_SEM', 'NONFULL_SEM', 'MOVE_IDLE', 'CFG_IDLE', 'SFPU_IDLE')),
    'THREAD_INSTRUCTIONS_0', 'THREAD_INSTRUCTIONS_1', 'THREAD_INSTRUCTIONS_2', 'ANY_THREAD_STALL']
AT = {name: i for i, name in enumerate(COUNTERS)}
COUNTER = '9090'                    # the number of the notes with the counters


class Run:
    """One run of one program on one card."""
    def __init__(self):
        self.zones = defaultdict(dict)              # processor -> {core: (start, end)} of its kernel, in clocks
        self.counts = defaultdict(list)             # core -> [(count, clocks of the window)...] in the order of COUNTERS


def parse(lines):
    """The lines of profile_log_device.csv -> {(chip, number of the program, which run): Run}. Cores have their physical places."""
    runs, starts = defaultdict(Run), {}
    for text in lines:
        row = text.split(',')
        if len(row) < 15 or not row[7].strip().isdigit():
            continue
        chip, x, y, risc, note, clock, data, program, trace, turn, zone, kind = (v.strip() for v in row[:12])
        key = int(chip), int(program) >> 10 & 0xffff, turn          # TT-Metal puts the chip in the lower 10 bits
        core = int(x), int(y)
        if note == COUNTER:
            value = int(data)
            runs[key].counts[core].append((value & 0xffffffff, value >> 32))
        elif zone.endswith('-KERNEL'):
            if kind == 'ZONE_START':
                starts[key, core, risc] = int(clock)
            elif (key, core, risc) in starts:
                runs[key].zones[risc][core] = starts.pop((key, core, risc)), int(clock)
    return runs


class Profiler:
    """The notes of all cards of this host."""
    def __init__(self, cards):
        self.tt, self.mesh = cards.tt, cards.mesh
        self.file = Path(os.environ['TT_METAL_PROFILER_DIR'])/'.logs/profile_log_device.csv'
        self.waiting, self.runs = 0, defaultdict(list)              # (chip, number) -> [Run]
        self.drain(keep=False)

    def ran(self, piece):
        """Behind every piece of a trace (pieces.py)."""
        self.waiting += len(piece.numbers) if piece else 0
        if self.waiting >= ROOM:
            self.drain()

    def drain(self, keep=True):
        self.tt.ReadDeviceProfiler(self.mesh)                       # TT_METAL_PROFILER_MID_RUN_DUMP=1: and write them down now
        self.waiting = 0
        if not self.file.exists():
            return
        if keep:
            with self.file.open() as f:
                for (chip, number, turn), run in parse(f).items():
                    self.runs[chip, number].append(run)
        self.file.unlink()


class cores:
    """The times of a run by core, in clocks. at: how long each of RISCS had a kernel, 0 without one. span: from the first start of one to the last end,
    counted from the first start on any core. whole: until the last end on any core."""
    def __init__(self, run):
        where = sorted({core for zones in run.zones.values() for core in zones})
        zero = min(s for zones in run.zones.values() for s, _ in zones.values()) if where else 0
        kernels = {core: [run.zones[r].get(core, (0, 0)) for r in RISCS] for core in where}
        self.at = {core: [e-s for s, e in ks] for core, ks in kernels.items()}
        self.span = {core: (min(s for s, e in ks if e)-zero, max(e for _, e in ks)-zero) for core, ks in kernels.items()}
        self.whole = max((e for _, e in self.span.values()), default=0)


def split(counts, window):
    """Where the clocks of the math processor's instructions went. counts: of one core or the sum of some, by COUNTERS; window: the clocks they are of. Shares
    of the window. The first four are all of it: no instruction was there; one was there and could not start; it started and the FPU did nothing (moves,
    settings, the start of the SFPU); the FPU worked."""
    c = lambda name: float(counts[AT[name]])
    there, started, fpu = c('MATH_INSTRN_AVAILABLE'), c('MATH_INSTRN_STARTED'), c('FPU')
    share = dict(nothing=window-there, stuck=there-started, idle=started-fpu, fpu=fpu,
                 # Of `nothing`: one waits at the head of the queue for SrcA or SrcB, or the queue is empty.
                 no_data=c('MATH_INSTRN_AVAILABLE_1')-there, no_work=window-c('MATH_INSTRN_AVAILABLE_1'),
                 # Of `stuck`.
                 scoreboard=there-c('MATH_NOT_SCOREBOARD_STALLED'), d2s=there-c('MATH_NOT_D2S_STALLED'), dest_port=there-c('MATH_NOT_STALLED_DEST_WR_PORT'),
                 sfpu=c('SFPU'), packer=c('PACKER_BUSY'), unpacker_a=c('UNPACK0_BUSY_THREAD0'), unpacker_b=c('UNPACK1_BUSY_THREAD0'),
                 unpack_stalled=c('THREAD_STALLS_0'), math_waits_for_pack=c('WAITING_FOR_NONFULL_SEM_1')+c('WAITING_FOR_NONZERO_SEM_1'),
                 pack_waits_for_math=c('WAITING_FOR_NONZERO_SEM_2'), l1_refused=refused(counts))
    return {k: max(0., v)/window if k != 'l1_refused' else v for k, v in share.items()} if window else {}


def refused(counts):
    """The largest share of requests to L1 that had to wait, of the ports that are in use at least 1 % of the time."""
    asked = np.array([counts[AT[n]] for n in COUNTERS if n.startswith('L1_0_') and not n.endswith('_GRANT')], float)
    given = np.array([counts[AT[n]] for n in COUNTERS if n.startswith('L1_0_') and n.endswith('_GRANT')], float)
    busy = asked > .01*max(1., asked.max())
    return float((1-given[busy]/asked[busy]).max()) if busy.any() and asked.max() else 0.
