"""Extra samples of a live flow, on request only. Same clock as the cores in around.py. Nothing is added to the kernels or to the trace."""
import importlib.util
import os
from pathlib import Path
import tempfile

import numpy as np

from . import around, stuck
from .around import REGISTERS, TIME
from .probe import DEBUG, PC, SELECT, SHOWN

# TT-LLK tools/include/perf_counters/{registers,hw,blackhole}.h. Start/stop this bank alone. Select 0 is FPU, not SFPU.
PERIOD, MODE, CONTROL, ELAPSED, ACTIVE = ((DEBUG+x-REGISTERS)//4 for x in (0x18, 0x1c, 0x20, 0x120, 0x124))
MASK = 0xffffffff


class Meters:
    def __init__(self, sampler):
        if os.environ.get('TT_METAL_PROFILE_PERF_COUNTERS', '0') not in ('', '0'):
            raise ValueError('the device profiler already owns the counters')
        self.s = sampler
        # With python -m ...around the sampler's Window is that of __main__, not that of the imported module.
        # Mixing the two would change tt_tlb_map.argtypes on the running sampler (two ctypes definitions of Noc).
        Window = type(sampler.registers)
        self.enabled = set(os.environ['RAPIDTT_TOOL_FLOW'].split(','))
        if others := self.enabled-{'fpu', 'dispatch'}:
            raise ValueError(f'unknown RAPIDTT_TOOL_FLOW: {others}')
        if 'dispatch' in self.enabled:
            self.codes, self.dispatch = [], []
            for core in stuck.cores(sampler.chip)[0]:
                if core.name != 'dispatcher':
                    continue
                window = Window(sampler.chip, REGISTERS, noc=1, cores=[core.at])
                window.to(0)
                for risc, (start, code) in core.code.items():
                    if risc in ('brisc', 'ncrisc'):
                        self.codes.append((core.at, risc, start, code))
                        self.dispatch.append((window, PC[risc]))
        self.reset()

    def reset(self):
        self.seen = {k: [] for k in self.enabled}

    def visit(self, core):
        bus = self.s.registers.words                         # still on this core
        if 'fpu' in self.enabled:
            bus[PERIOD], bus[MODE] = MASK, 0
            if bus[MODE] != 0:
                raise RuntimeError('FPU mode could not be set')
            bus[CONTROL], bus[CONTROL] = 0, 1
            t = bus[TIME]
            bus[CONTROL], bus[CONTROL] = 0, 2
            elapsed, active = bus[ELAPSED], bus[ACTIVE]
            self.seen['fpu'].append((t, core, elapsed, active))
        if 'dispatch' in self.enabled:
            for i, (window, choice) in enumerate(self.dispatch):
                words = window.words
                words[(SELECT-REGISTERS)//4] = choice
                if words[(SELECT-REGISTERS)//4] == choice:
                    self.seen['dispatch'].append((words[TIME], i, words[(SHOWN-REGISTERS)//4] & 0x3fffffff))

    def take(self):
        arrays = {k: np.asarray(v, np.uint32).reshape(-1, 3 if k == 'dispatch' else 4) for k, v in self.seen.items()}
        self.reset()
        return dict(meters=arrays, dispatchers=getattr(self, 'codes', []))


def sources(codes, samples):
    """As for the workers, look up each different PC just once; the command queue kernels stay in L1."""
    if not codes:
        return []
    home, roots, out = Path(importlib.util.find_spec('ttnn').origin).parent, around.kernels(), []
    with tempfile.TemporaryDirectory() as folder:
        for i, (xy, risc, start, code) in enumerate(codes):
            pcs = np.unique(samples[samples[:, 1] == i, 2]).tolist()
            path = stuck.compiled(risc, {code}, roots).get(code)
            name, of = Path(path).parents[2].name if path else '?', {}
            if path:
                try:
                    of = stuck.Lines(path, home, folder).of([p-start for p in pcs if start <= p < start+len(code)])
                except (OSError, RuntimeError, StopIteration):
                    pass
            out.append(dict(at=xy, risc=risc, name=name, sites={p: stuck.shown(of[p-start]) if of.get(p-start) else f'pc {p:#x}' for p in pcs}))
    return out


def clocks(stamps, first):
    """Only 32 low bits are sampled. Unwrap *before* selecting a program: a recording can span many wraps."""
    from .flowpage import half
    return first+np.cumsum(half(np.diff(np.r_[first, stamps.astype(np.int64)])))


def selected(data, card, rows, lead):
    """A processor of the command queue also runs *between* the programs. Match the first selected program that has not ended yet."""
    t = clocks(data[:, 0], card.rows[0, 1])
    end = card.rows[rows, 2]
    which = np.searchsorted(end, t, 'right')
    start = card.rows[rows[np.minimum(which, len(end)-1)], 1]
    inside = (which < len(end)) & (t >= start-lead*card.mhz)
    dt = t[inside]-start[inside]
    return dt/card.mhz, data[inside, 1:], dt/(end[which[inside]]-start[inside])


def fpu(phase, data):
    """Visits need not be uniform in time (a visit can take almost exactly a step). Give equal weight to each sixteenth.
    Return no summary where the recording does not cover the whole program; the observed bins are still useful."""
    _, elapsed, active = data.T
    inside = (phase >= 0) & (elapsed > 0) & (active <= elapsed)
    at = (phase[inside]*16).astype(int)
    n = np.bincount(at, minlength=16)
    if n.min() < 2:
        return None
    means = np.bincount(at, active[inside]/elapsed[inside])/n
    return float(means.mean()), int(n.min()), int(n.max())

# TT-Metal 0.84.0, impl/dispatch/kernels. Inlined loops often put the PC inside a shared helper (e.g. wrap_gt).
# Name only waits we can identify from that loop or its enclosing call. Nothing here determines the destination program of a write.
def waiting(line):
    sites = set(line.partition('  ')[0].split(' > '))
    if 'cq_common.hpp:513' in sites:
        return '下流のページの空き'
    if 'cq_common.hpp:664' in sites:
        return '上流からのページ'
    if 'cq_dispatch_subordinate.cpp:678' in sites or 'cq_dispatch_subordinate.cpp:679' in sites:
        return 'dispatch からの起動許可'
    if 'cq_dispatch_subordinate.cpp:532' in sites or 'cq_dispatch_subordinate.cpp:533' in sites:
        return '起動命令のページ'
    if 'cq_dispatch.cpp:1135' in sites or 'cq_dispatch_subordinate.cpp:484' in sites:
        return 'ワーカーの終了数'
    if 'cq_prefetch.cpp:935' in sites:
        return 'ホストの命令'
    if 'noc_async_write_barrier(' in line:
        if 'cq_dispatch.cpp:902' in sites:
            return '大きい配布の宛先を切り替える前の書き込み完了'
        if 'cq_dispatch.cpp:769' in sites:
            return '一斉配布の前の書き込み完了'
        if 'cq_dispatch.cpp:1256' in sites:
            return '起動許可の前の書き込み完了'
        return 'NoC 書き込み完了'
    if 'noc_async_read_barrier' in line:
        return 'NoC 読み完了'
    if 'noc_cmd_buf_ready(' in line:
        return 'NoC の受付'
    return '—'


def show(zoom, card, rows, lead):
    from collections import Counter, defaultdict
    with np.load(card.path) as kept:
        found = {k: selected(kept[k], card, rows, lead) for k in ('fpu', 'dispatch') if k in kept}
    zoom.note += ' '+'・'.join(title for k, title in [('fpu', 'FPU'), ('dispatch', '配る側'), ('dram', 'GDDR'), ('link', 'リンク')] if k not in found)+'は未計測。'
    if 'dispatch' in found:
        when, data, _ = found['dispatch']
        sources = card.info.get('dispatchers', [])
        count = defaultdict(Counter)
        for i, (k, pc) in zip(np.floor(when/zoom.width).astype(int), data.tolist()):
            count[i, k][sources[k]['sites'][str(pc)]] += 1
        detail = []
        for (i, k), tally in sorted(count.items()):
            s = sources[k]
            name = f'{s["name"]} {s["risc"]}（{s["at"][0]},{s["at"][1]}）'
            line, hits = tally.most_common(1)[0]
            zoom.add(i, name, line, waiting(line), f'標本 {hits}/{sum(tally.values())}')
            detail.extend([round(i*zoom.width, 5), name, waiting(text), text, n] for text, n in tally.most_common())
        zoom.csv['dispatch'] = ['us', 'processor', 'wait', 'source', 'samples'], detail
    if 'fpu' not in found:
        return
    when, data, phase = found['fpu']
    keys, elapsed, active = data.T
    good = (elapsed > 0) & (elapsed < 10*card.mhz) & (active <= elapsed)
    if not np.any(good):
        zoom.note += ' FPU の有効な標本なし。'
        return
    at = np.floor(when[good]/zoom.width).astype(int)
    ratios = active[good]/elapsed[good]
    windows = elapsed[good]/card.mhz
    zoom.note += f' FPU の窓の中央値 {np.median(windows):.2f} µs、窓内で時計を読んだ時刻で集計。'
    summary = fpu(phase[good], data[good])
    if summary:
        share, few, many = summary
        zoom.note += f' プログラム全体の FPU 推定 {100*share:.2f} %（時間の16等分、各 {few}〜{many} 標本）。'
    out = []
    for i in np.unique(at):
        take = at == i
        r, group, window = ratios[take], keys[good][take], windows[take]
        zoom.add(i, '全コア FPU', f'稼働 {100*r.mean():.1f} %', '—', f'計数器の標本 {len(r)}')
        for key in np.unique(group).tolist():
            use = group == key
            share = r[use].mean()
            if key in zoom.cores:
                zoom.add(i, f'{key} FPU', f'稼働 {100*share:.1f} %', '—', f'計数器の標本 {use.sum()}')
            out.append([round(i*zoom.width, 5), key, round(100*share, 3), int(use.sum()), round(window[use].mean(), 3)])
    zoom.csv['fpu'] = ['us', 'core', 'percent', 'samples', 'window_us'], out
