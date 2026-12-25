"""One occurrence of a program in a step. All timings are from its own start (not a fraction of its duration)."""
from collections import Counter, defaultdict
from html import escape
import math
from pathlib import Path

import numpy as np

from . import around
from .table import table


HEAD = ['時刻 µs（プログラムの始まりから）', 'コア・プロセッサ', '何をしている（カーネルの行）', '何を待っている', 'もと（測定、印か標本か）']


def arguments(p):
    p.add_argument('--program', type=int, help='instead, show one program (# in the page, from 1), with its last core on a common timeline')
    p.add_argument('--flow', type=int, default=0, help='which recording (flow-N-c*.npz)')
    p.add_argument('--card', type=int, default=0)
    p.add_argument('--shape', help='e.g. "8 x 1"; default: the most frequent shape')
    p.add_argument('--core', type=int, help='instead of estimating the last core')
    p.add_argument('--peer', type=int, help='also show this core on the same axis')
    p.add_argument('--pool', action='store_true', help='pool repetitions at the same source line with the same list of kernels')
    p.add_argument('--us', type=float, default=1, help='bin in microseconds (default: 1)')
    p.add_argument('--lead', type=float, default=0, help='also show the queue and counters this many us before the program')
    p.add_argument('--before', type=Path, help='also show this earlier job on the left')
    p.add_argument('--before-program', type=int, help='its program if numbered differently')


def last(points):
    """Best supported activity close to program end, not an exact finishing order. Never use a clipped timestamp from outside the program."""
    behind = defaultdict(list)
    for core, left in points:
        behind[core].append(left)
    if not behind:
        raise ValueError('no samples of a known active kernel: choose --core or add --pool')
    # Compare the third closest sample, so one or two stray points cannot decide. Fall back to fewer only when all have fewer.
    need = min(3, max(map(len, behind.values())))
    return min((sorted(x)[need-1], core) for core, x in behind.items() if len(x) >= need)


class Zoom:
    def __init__(self, card, shape, program, args):
        from .flowpage import KINDS
        self.width = args.us
        numbers, steps = card.shapes()[shape]
        if not 1 <= program <= len(numbers) or not 0 < self.width < math.inf:
            raise ValueError(f'expected --program from 1 to {len(numbers)} and positive --us')
        chosen = numbers[program-1]
        names = card.info['kernels']
        self.name = card.names.get(chosen) or ', '.join(Path(k).stem for k in names.get(str(chosen), [])) or '?'
        places = [program-1]
        if args.pool:
            if not card.names.get(chosen) or str(chosen) not in names:
                raise ValueError('no site or kernel list for --pool')
            places = [i for i, n in enumerate(numbers) if card.names.get(n) == self.name and names.get(str(n)) == names[str(chosen)]]
        rows = (np.array([a for _, a in steps])[:, None]+places).ravel()
        self.selected = np.zeros(len(card.rows), bool)
        self.selected[rows] = True
        self.us = float(np.mean(card.rows[rows, 2]-card.rows[rows, 1])/card.mhz)
        self.source = card.path.parents[2].name
        self.title = f'{self.source}　{shape}、カード {card.card}、#{program}、平均 {self.us:.2f} µs'
        f = card.f
        some = np.flatnonzero((card.row >= 0) & self.selected[card.row] & (f['what'] < around.CLOCK) & f['runs'] & (card.long < 400000))
        offset = (card.raw[some]-card.rows[card.row[some], 1])/card.mhz
        left = (card.rows[card.row[some], 2]-card.raw[some])/card.mhz
        seen, points = [], []
        for i, t, end in zip(some, offset, left):
            if t < 0 or end < 0:
                continue
            core, r = int(f['core'][i]), int(f['what'][i])
            g = int(card.group[f['number'][i], core])
            if g < 0:
                continue
            if r < 5:
                w, b, line = card.sites.get((g, r, int(f['value'][i]) & 0x3fffffff), ('?', [], '?'))
                if w in ('done', '?') or line == 'the frame around the kernel':
                    continue
                points.append((core, end))
                wait = KINDS.get(w, '不明') if w != 'work' else '—'
                if b and w in ('data', 'room'):
                    wait += ' CB '+','.join(map(str, b))
                seen.append((core, t, r, (line, wait)))
            elif r == 5+around.BITS['math'][0]:
                seen.append((core, t, 5, bool(int(f['value'][i]) & around.BITS['math'][1])))
        self.core = args.core
        if self.core is None:
            gap, self.core = last(points)
            how = f'推定：終了の {gap:.2f} µs 前に標本。終了順は確定できない'
        else:
            how = '指定'
        self.cores = list(dict.fromkeys(k for k in (self.core, args.peer) if k is not None))
        if any(k not in range(len(around.CORES)) for k in self.cores):
            raise ValueError('unknown core')
        self.note = f'{len(steps):,} ステップ × {len(places)} か所の標本。コア {self.core}（{how}）。時刻は訪問の前後の時計から補間。行がなければ標本なし。'
        self.data = defaultdict(dict)
        groups = defaultdict(Counter)
        for core, t, r, item in seen:
            if core in self.cores:
                groups[int(t/self.width), core, r][item] += 1
        noc = defaultdict(Counter)
        for (i, core, r), counts in groups.items():
            n = sum(counts.values())
            if r == 5:
                self.add(i, f'{core} math 命令', f'あり {100*counts[True]/n:.0f} %（FPU稼働率ではない）', '—', f'標本 {n}')
            else:
                if r < 2:
                    for (_, wait), hits in counts.items():
                        noc[i, core][wait] += hits
                (line, wait), hits = counts.most_common(1)[0]
                self.add(i, f'{core} {around.RISCS[r].upper()}', line, wait, f'標本 {hits}/{n}')

        for (i, core), waits in noc.items():
            n = sum(waits.values())
            what = '、'.join(f'{k} {100*waits[KINDS[w]]/n:.0f} %' for k, w in [('受付', 'noc'), ('読み', 'read'), ('書き', 'write')])
            self.add(i, f'{core} NoC 待ち', 'BRISC と NCRISC の標本中（回線の使用率ではない）', what, f'標本 {n}')
        self.csv = {}
        if args.lead > 0 and rows.min() > 0:
            gap = np.mean(card.rows[rows, 1]-card.rows[rows-1, 2])/card.mhz
            previous = np.mean(card.rows[rows, 1]-card.rows[rows-1, 1])/card.mhz
            self.note += f' 直前の開始は平均 −{previous:.2f} µs、終わりは平均 −{gap:.2f} µs。'
        from . import meters
        meters.show(self, card, rows, args.lead)

    def add(self, index, who, did, wait, source):
        self.data[index][who] = [who, did, wait, source]

    def rows(self):
        for i, events in sorted(self.data.items()):
            stamp = f'{i*self.width:g}–{(i+1)*self.width:g}'
            for who in sorted(events):
                yield [stamp, *events[who]]


def show(job, args):
    # Import here so the flow page can use the same reader and kernel names, also for old jobs.
    from .flowpage import Card, write_csv
    reports = []
    for folder, program in [(args.before, args.before_program or args.program), (job, args.program)]:
        if folder is None:
            continue
        paths = list(folder.glob(f'tttools/r*/flow-{args.flow}-c{args.card}.npz'))
        if len(paths) != 1:
            raise ValueError(f'{folder}: expected one flow-{args.flow}-c{args.card}.npz, got {len(paths)}')
        card = Card(paths[0])
        if not reports:
            shape = args.shape or max(card.shapes(), key=lambda s: len(card.shapes()[s][1]))
        if shape not in card.shapes():
            raise ValueError(f'{folder}: expected {shape}, have {list(card.shapes())}')
        report = Zoom(card, shape, program, args)
        reports.append(report)
        del card
    name = f'flow-{args.flow}-c{args.card}-p{args.program}'
    out = args.out or job
    out.mkdir(parents=True, exist_ok=True)
    parts = ['# 1. いまの実行順（測った時刻で）', '同じプログラムの始まりをそろえ、各欄に最多の行と標本数を示す。待ち相手の特定と、道すじ上かは `fpu.md` で確認する。']
    page = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>コアの時刻表</title>',
            '<style>body{font:14px/1.4 system-ui}table{border-collapse:collapse}td,th{padding:.3em;text-align:left;vertical-align:top;border:1px solid #ccd4dc}'
            'th{position:sticky;top:0;background:#edf2f5}td:first-child{white-space:nowrap}tr:nth-child(even){background:#f8fafc}</style>']
    for r in reports:
        for kind, (head, records) in r.csv.items():
            path = out/f'{name}{"-before" if r is not reports[-1] else ""}-{kind}.csv'
            write_csv(path, head, records)
            print(path, flush=True)
        parts += [f'## {r.title}', r.name, r.note, table(HEAD, list(r.rows()), left=range(5))]
        page += [f'<h3>{escape(r.title)}</h3><p>{escape(r.name)}<p>{escape(r.note)}']
    page += ['<table><tr><th>µs'+''.join('<th>'+prefix+x for prefix in (['前：', '後：'] if len(reports) == 2 else ['']) for x in HEAD[1:])]
    for i in sorted({i for r in reports for i in r.data}):
        # Different cores may be last: align by processor and time, not by the number of the core.
        def keyed(r):
            return {(r.cores.index(int(k.split()[0])), k.partition(' ')[2]) if k.split()[0].isdigit() else (-1, k): v for k, v in r.data[i].items()}
        at = [keyed(r) for r in reports]
        for key in sorted(set().union(*at)):
            page.append(f'<tr><td>{i*args.us:g}–{(i+1)*args.us:g}'+''.join('<td>'+escape(x) for a in at for x in a.get(key, ['']*4)))
    page.append('</table>')
    for ext, text in [('md', '\n\n'.join(parts)), ('html', '\n'.join(page))]:
        path = out/f'{name}.{ext}'
        path.write_text(text+'\n')
        print(path, flush=True)
