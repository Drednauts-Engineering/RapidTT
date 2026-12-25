"""What flow.py has kept of a run: which buffers are empty or full, who waits for them, and when in a step. Without cards:

    bin/rapidtt python -m tools.measure.flowpage build/measure/<name>

For each kind of step it makes, in that folder: flow.md, the tables; flow-*.html, a page with the line of time of the step, that needs nothing else;
flow-*-line.csv, a program of the step in every row; and flow-*-buffers.csv, every buffer of every kind of program and of its cores, and who waits for it.
"""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import functools
import gzip
import json
from pathlib import Path
import re
import shlex
import zlib

import numpy as np

from . import around, programs
from .around import BUFFER, CLOCK, RING
from .table import table

KINDS = dict(data='データ待ち（空）', room='空き待ち（満杯）', read='NoC の読み待ち', write='NoC の書き待ち', noc='NoC の受付待ち', flag='他のコアの合図待ち',
             dst='math と pack の受け渡し', unit='Tensix の中の待ち', poll='いくつかを見て回る', work='仕事', done='始まる前か後')
ORDER = [*KINDS]
HAND = 'BRISC', 'NCRISC', 'unpack', 'math', 'pack'


class Card:
    """What flow() has kept of a card. For every sample of a processor or of a buffer: when it was (at, in clocks), and where in the reports of the card (row)."""
    def __init__(self, path):
        self.path = Path(path)
        kept = np.load(path)
        with gzip.open(str(path).removesuffix('.npz')+'.json.gz', 'rt') as file:
            self.info = info = json.load(file)
        self.sites = {(group, risc, pc): (what or 'work', buffers, line) for group, risc, pc, what, buffers, line in info['sites']}
        samples, self.rows, self.sent, self.starts = (kept[k] for k in ('samples', 'rows', 'sent', 'starts'))
        self.name, self.card, self.names = info['name'], info['card'], {int(n): x for n, x in info['names'].items()}
        self.f = f = around.fields(samples)
        ticks = np.flatnonzero(f['what'] == CLOCK)
        clock = f['value'][ticks].astype(np.int64)
        start, end = self.rows[:, 1], self.rows[:, 2]
        first = start[0]+half(clock[0]-start[0]) if len(ticks) and len(start) else 0            # the lower 32 bits are known, and it began beside the first program
        clock = first+np.r_[0, np.cumsum(half(np.diff(clock)))]
        self.mhz = (clock[-1]-clock[0])/1e6/info['seconds']
        # A visit reads one behind the other: for a buffer twice as much as for a processor, and at the beginning which program is there.
        cost = np.array([2]*CLOCK+[1]+[4]*6)[f['what']]
        cost[ticks[::2]+1] += 4
        cost = np.cumsum(cost)
        at = np.interp(cost, cost[ticks], clock).astype(np.int64)
        each = np.diff(np.r_[ticks[::2], len(samples)])     # samples of each visit
        self.long = np.repeat(np.r_[np.diff(clock)[::2], 0][:len(ticks)//2], each)              # clocks of the whole visit
        # For how much time a sample stands: that since the visit before it. Where a core has much to read about, the visits take longer.
        self.stands = np.repeat(np.diff(np.r_[clock[0], clock[::2]])/np.maximum(np.add.reduceat(f['what'] < 5, ticks[::2]), 1), each)
        row = np.searchsorted(start, at, 'right')-1
        for other in 1, -1, 2, -2, 3, -3, 4, -4:            # the number says for sure which program that was, the time only nearly
            there = np.clip(row+other, 0, len(start)-1)
            row = np.where((self.rows[row, 0] & 0xffff != f['number']) & (self.rows[there, 0] & 0xffff == f['number']), there, row)
        self.row = np.where((row >= 0) & (self.rows[row, 0] & 0xffff == f['number']) & (f['what'] != CLOCK), row, -1)
        self.at, self.raw = np.clip(at, start[row], end[row]), at
        self.group = np.full((1 << 16, len(around.CORES)), -1, np.int64)
        for number, core, group in info['of']:
            self.group[number, core] = group
        self.held = {(number, core): table for number, core, table in info['held']}
        self.kernels = self._kernels()
        # Whether the core works on its program: the message says it, but that is read some us later, when a short program is over. Which processors have not
        # finished was read at the moment of the sample. But a kernel that is there and waits for its program to begin has not finished either.
        maybe = np.flatnonzero((f['what'] < 5) & ~f['runs'] & (f['sync'] != 0))
        group = self.group[f['number'][maybe], f['core'][maybe]]
        maybe, group = maybe[group >= 0], group[group >= 0]
        keys, back = np.unique(group << 40 | f['what'][maybe].astype(np.int64) << 32 | f['value'][maybe] & 0x3fffffff, return_inverse=True)
        works = np.array([self.sites.get((k >> 40, k >> 32 & 0xff, k & 0xffffffff), ('?',))[0] not in ('?', 'done') for k in keys.tolist()], bool)
        f['runs'][maybe] = works[back] if len(keys) else False
        self.step = self._steps()
        self._shapes = self._works = None

    def works(self):
        """[number of a program, core]: us that the core works on it, each time."""
        if self._works is None:
            f, wide = self.f, len(around.CORES)
            pc = f['what'] < 5
            every = np.bincount(f['core'][pc], self.stands[pc], minlength=wide)
            busy = pc & f['runs']
            seen = np.bincount(f['number'][busy].astype(np.int64)*wide+f['core'][busy], self.stands[busy], minlength=wide << 16).reshape(-1, wide)
            times = np.bincount(self.rows[:, 0] & 0xffff, minlength=1 << 16)
            self._works = seen/np.maximum(every, 1)*1e6*self.info['seconds']/np.maximum(times, 1)[:, None]
        return self._works

    def _kernels(self):
        """{group: its five kernels}. Where nobody has seen a processor in its code, the name is that of another group with code of the same sizes."""
        groups, sizes = {int(g): [x if isinstance(x, list) else [x, 1] for x in some] for g, some in self.info['groups'].items()}, {}
        for some in groups.values():
            for r, (name, _) in enumerate(some):
                if name:
                    sizes.setdefault((r, *(size for _, size in some)), name)
        return {g: tuple(name or size and sizes.get((r, *(size for _, size in some)), '?') or '' for r, (name, size) in enumerate(some)) for g, some in groups.items()}

    def _steps(self):
        """Of every report the step that it belongs to, or -1."""
        places = programs.matched(self.sent.tolist(), (self.rows[:, 0] & 0xffff).tolist())
        known = np.maximum.accumulate([-1 if i is None else i for i in places]) if places else np.zeros(0, int)
        step = np.searchsorted(self.starts, known, 'right')-1
        return np.where([i is not None for i in places], step, -1) if places else step

    def shapes(self):
        """{shape of a step: [the first report of each step that has the same programs as most of them]}, and the numbers of these programs."""
        if self._shapes:
            return self._shapes
        ways, first = defaultdict(list), {}
        edges = np.flatnonzero(np.diff(np.r_[-2, self.step]))
        for a, b in zip(edges, [*edges[1:], len(self.step)]):
            if (k := int(self.step[a])) >= 0 and k not in first:
                first[k] = a
                ways[self.info['shapes'][k], tuple((self.rows[a:b, 0] & 0xffff).tolist())].append((k, int(a)))
        best = {}
        for (shape, numbers), some in ways.items():
            if shape not in best or len(some) > len(best[shape][1]):
                best[shape] = numbers, some
        self._shapes = best
        return best


def alike(cards, shape):
    """The cards in groups that ran the same programs in the steps of a shape. V4.1 sends each card its own ones."""
    groups = defaultdict(list)
    for card in cards:
        groups[tuple(card.names.get(n) for n in card.shapes()[shape][0])].append(card)
    return list(groups.values())


def half(x):
    """The difference of two clocks of 32 bits."""
    return (np.asarray(x, np.int64)+(1 << 31) & 0xffffffff)-(1 << 31)


@functools.lru_cache(None)
def named(kernel, folder=Path(__file__).resolve().parents[2]/'rapidtt/kernels'):
    """{number of a buffer: its name} in one of our kernels, and in the files that it includes."""
    found, files, seen = {}, [kernel+'.cpp'], set()
    while files:
        file = files.pop()
        if file in seen or not (folder/file).is_file():
            continue
        seen.add(file)
        text = (folder/file).read_text()
        files += re.findall(r'#include\s+"([\w./]+)"', text)
        for name, number in re.findall(r'\b([Cc][Bb]_?\w*)\s*=\s*(\d+)\s*[,;]', re.sub(r'//.*', '', text)):
            found.setdefault(int(number), name)
    return found


def numbered(kernel, text):
    """The number of the buffer that a line of a kernel waits for, by its name there: cb_x, or cb_x+1. None if that says nothing."""
    if not (m := ASKS.search(text)):
        return None
    name, _, more = (m[1] or m[2]).replace(' ', '').rpartition('::')[2].partition('+')
    number = {n: i for i, n in named(kernel).items()}.get(name, int(name) if name.isdigit() else None)
    return None if number is None or more and not more.isdigit() else number+int(more or 0)


ASKS = re.compile(r'(?:cb_wait_front|cb_reserve_back|cb_pages_available_at_front|cb_pages_reservable_at_back)\s*\(\s*([^,]+),|(\w+)\.(?:wait_front|reserve_back)\(')


def blocks(counts):
    """The largest number that all of these are multiples of."""
    some = np.unique(counts[counts > 0])
    return int(np.gcd.reduce(some)) if len(some) else 0


class Shape:
    """The steps of a shape, on the cards that did them. A kind is what the programs of one line do on the cores that have the same kernels.

    names: of the programs of a step in their order. start, took: us from its beginning, and us of each: the mean of the cards. all: us of a step.
    keys: [(name of the program, its five kernels)] of the kinds. pc: the samples of the processors: place (of the program in the step), part (of its
    time that is over), kind, risc, what (ORDER), buffer, line (texts), card, core. pages: those of the buffers: place, part, kind, buffer, inside, taken, came, room.
    ring: those of the rings: place, part, ring, inside (which part of it is full). state: those of the engines: place, kind, word, value (around.BITS), core.
    until[kind, place]: which part of the time of the program each of the cores of a kind works on it."""
    def __init__(self, name, cards, shape):
        self.name, self.shape, self.cards = name, shape, cards
        found = [(card, *card.shapes()[shape]) for card in cards]
        first = found[0][0]
        self.names = [first.names.get(n) or programs.name(first.info['kernels'].get(str(n), ['?'])) for n in found[0][1]]
        n, whole, start, took = len(self.names), [], [], []
        for card, numbers, steps in found:
            if len(numbers) != n:
                raise RuntimeError(f'{name}, {shape}: the cards ran {n} and {len(numbers)} programs')
            at = np.array([a for _, a in steps])[:, None]+np.arange(n)
            begin, end = card.rows[at, 1], card.rows[at, 2]
            start.append((begin-begin[:, :1]).mean(0)/card.mhz)
            took.append((end-begin).mean(0)/card.mhz)
            follows = [i for i in range(len(steps)-1) if steps[i+1][0] == steps[i][0]+1]
            whole.append(np.median(begin[1:, 0][follows]-begin[:-1, 0][follows])/card.mhz if follows else (start[-1]+took[-1]).max())
        self.steps, self.start, self.took, self.all = [len(s) for *_, s in found], np.mean(start, 0), np.mean(took, 0), float(np.mean(whole))
        self.number, self.line, self.until = {}, {}, {}     # of the kinds, and of the lines
        parts = [self.take(*some) for some in found]
        self.pc, self.pages, self.state, self.ring = ({k: np.concatenate([p[i][k] for p in parts]) for k in parts[0][i]} for i in range(4))
        self.rings = first.info.get('rings', [])            # those of rapidtt/nn/ahead.py: dict(size=bytes, cores=...)
        self.keys, self.texts = list(self.number), list(self.line)

    def take(self, card, numbers, steps):
        f, n, wide = card.f, len(numbers), len(around.CORES)
        place = np.full(len(card.rows), -1, np.int64)       # of a report in its step
        for _, a in steps:
            place[a:a+n] = np.arange(n)
        k = np.where(card.row >= 0, place[card.row], -1)
        some = np.flatnonzero((k >= 0) & (card.long < 4e5))
        k, row, x = k[some], card.row[some], {key: v[some] for key, v in f.items()}
        group = card.group[x['number'], x['core']]
        part = np.clip((card.at[some]-card.rows[row, 1])/np.maximum(card.rows[row, 2]-card.rows[row, 1], 1), 0, 1)
        kernels = card.kernels
        both, back = np.unique(k*(1 << 20)+np.maximum(group, 0), return_inverse=True)
        kind = np.array([self.number.setdefault((self.names[key >> 20], kernels.get(key & 0xfffff, ('?',)*5)), len(self.number)) for key in both.tolist()], np.int64)[back]
        pc, runs, there = x['what'] < 5, x['runs'], group >= 0
        # How much of the time of a program each core works on it: from how often it was seen there in all the time.
        works = card.works()
        for i in range(n):
            groups = card.group[numbers[i]]
            for g in np.unique(groups[groups >= 0]).tolist():
                cores = groups == g
                if (key := self.number.get((self.names[i], kernels.get(g, ('?',)*5)))) is not None:
                    self.until.setdefault((key, i), []).append(np.minimum(works[numbers[i]][cores]/max(self.took[i], .1), 1))
        own = pc & runs & there
        keys, back = np.unique(group[own] << 40 | x['what'][own].astype(np.int64) << 32 | x['value'][own] & 0x3fffffff, return_inverse=True)
        sites = []
        for key in keys.tolist():
            w, some_, text = card.sites.get((key >> 40, key >> 32 & 0xff, key & 0xffffffff), ('?', [], '?'))
            if w in ('data', 'room') and (told := numbered(kernels.get(key >> 40, ('',)*5)[key >> 32 & 0xff], text)) is not None:
                some_ = [told]
            sites.append((w, some_, text))
        what = np.array([ORDER.index(w) if w in KINDS else -1 for w, *_ in sites], np.int64)[back]
        buffer = np.array([b[0] if len(b) == 1 else -1 for _, b, _ in sites], np.int64)[back]
        line = np.array([self.line.setdefault((w, tuple(b), text), len(self.line)) for w, b, text in sites], np.int64)[back]
        pcs = dict(place=k[own], part=part[own], kind=kind[own], risc=x['what'][own], what=what, buffer=buffer, line=line, card=np.full(own.sum(), card.card), core=x['core'][own])
        state = (x['what'] >= 5) & (x['what'] < CLOCK) & runs & there
        states = dict(place=k[state], kind=kind[state], word=x['what'][state]-5, value=x['value'][state], core=card.card*wide+x['core'][state].astype(np.int64))
        flow = (x['what'] >= BUFFER) & (x['what'] < BUFFER+4) & there
        number = x['sync'][flow].astype(np.int64) << 1 | runs[flow] | (x['what'][flow]-BUFFER & 1).astype(np.int64) << 5
        tables = {int(t): {i: (pages, page) for i, _, _, pages, page in table} for t, table in card.info['tables'].items()}
        held = np.full((1 << 16)*wide, -1, np.int64)
        for (a, core), t in card.held.items():
            held[a*wide+core] = t
        table = held[x['number'][flow].astype(np.int64)*wide+x['core'][flow]]
        keys, back = np.unique(np.maximum(table, 0) << 8 | number, return_inverse=True)
        room, page = (np.array([tables.get(key >> 8, {}).get(key & 0xff, (0, 0))[i] for key in keys.tolist()], np.int64)[back]*(table >= 0) for i in range(2))
        # How far the core is with its own part of the program.
        own_part = part[flow]*self.took[k[flow]]/np.maximum(works[x['number'][flow], x['core'][flow]], .1)
        inside, taken = (x['value'][flow] & 0xffff)/2, (x['value'][flow] >> 16).astype(np.int64)
        pages = dict(place=k[flow], part=part[flow], kind=kind[flow], buffer=number, inside=np.minimum(inside, np.maximum(room, 1)), taken=taken,
                     came=np.where(x['what'][flow] < BUFFER+2, taken+inside.astype(np.int64), 0), room=room, all=taken+inside, bytes=page, late=own_part > .8,
                     core=card.card*wide+x['core'][flow].astype(np.int64))
        of_ring, sizes = x['what'] == RING, np.array([r['size'] for r in card.info.get('rings', [])] or [1])
        ring = np.minimum(x['sync'][of_ring].astype(np.int64) << 1 | runs[of_ring], len(sizes)-1)
        rings = dict(place=k[of_ring], part=part[of_ring], ring=ring, inside=np.minimum(16*x['value'][of_ring].astype(float)/sizes[ring], 1))
        return pcs, {key: v[room > 0] for key, v in pages.items()}, states, rings

    def us(self, kind):
        """us of a step for the programs of this name, how many they are, which part of that time the cores of this kind work, and how many cores these are."""
        some = {i: float(np.concatenate(x).mean()) for (k, i), x in self.until.items() if k == kind}
        mine = [i for i, name in enumerate(self.names) if name == self.keys[kind][0]]
        return (sum(self.took[i] for i in mine), len(mine), sum(self.took[i]*u for i, u in some.items())/max(sum(self.took[i] for i in some), 1e-9),
                max([len(some) for (k, _), x in self.until.items() if k == kind for some in x] or [0]))


# ---- what limits the cores of a kind ---------------------------------------------------------------------------------------------------------
class Kind:
    """What the cores of a kind do, from a Shape."""
    def __init__(self, shape, number):
        (self.name, self.kernels), self.number = shape.keys[number], number
        self.us, self.programs, self.until, self.cores = shape.us(number)
        pc, pages = ({k: v[some['kind'] == number] for k, v in some.items()} for some in (shape.pc, shape.pages))
        self.samples = len(pc['risc'])
        known = pc['what'] >= 0
        self.seen = np.zeros((5, len(ORDER)))
        np.add.at(self.seen, (pc['risc'][known], pc['what'][known]), 1)
        self.share = self.seen/np.maximum(self.seen.sum(1, keepdims=True), 1)
        self.state = {k: v[shape.state['kind'] == number] for k, v in shape.state.items()}
        math = self.bit('math')
        self.math = float(math.mean()) if len(math) else 0.
        self.lines = [[(float(n)/max(self.seen[r].sum(), 1), *shape.texts[i]) for i, n in Counter(pc['line'][pc['risc'] == r].tolist()).most_common(6)] for r in range(5)]
        self.buffers = [self.buffer(b, pc, {k: v[pages['buffer'] == b] for k, v in pages.items()}, shape) for b in np.unique(pages['buffer']).tolist()]
        self.buffers = [b for b in self.buffers if b['block'] or b['waits']]
        # A buffer whose number is only known while the kernel runs, such as that of two which it uses in turn: its name in the source, and nothing about its pages.
        loose = defaultdict(lambda: defaultdict(float))
        for r in range(5):
            for i, n in Counter(pc['line'][(pc['risc'] == r) & (pc['buffer'] < 0) & np.isin(pc['what'], (ORDER.index('data'), ORDER.index('room')))].tolist()).items():
                what, _, text = shape.texts[i]
                m = ASKS.search(text)
                loose[(m[1] or m[2]).strip() if m else '?'][what, r, text] += n/max(self.seen[r].sum(), 1)
        for name, some in loose.items():
            waits = {}
            for (what, r, text), share in sorted(some.items(), key=lambda x: x[1]):
                waits[what, r] = waits.get((what, r), (0,))[0]+share, text
            if max(share for share, _ in waits.values()) >= .02:
                self.buffers.append(dict(buffer='?', name=name, through=0., room=0, block=0, puts=0, waits=waits, samples=0, mean=0., empty=0., full=0.))

    def bit(self, key):
        """Of each sample of that word of the state of the engine whether this bit is set."""
        word, mask = around.BITS[key]
        return self.state['value'][self.state['word'] == word] & mask != 0

    def buffer(self, b, pc, pages, shape):
        room, inside = int(np.median(pages['room'])), pages['inside']
        whole = pages['taken'][pages['taken'] > 0], pages['came'][pages['came'] > 0]
        block, puts = blocks(whole[0]), blocks(whole[1])
        waits = {}
        for state, what in enumerate(('data', 'room')):
            for r in range(5):
                some = (pc['buffer'] == b) & (pc['what'] == ORDER.index(what)) & (pc['risc'] == r)
                if some.any():
                    line = Counter(pc['line'][some].tolist()).most_common(1)[0][0]
                    waits[what, r] = float(some.sum()/max(self.seen[r].sum(), 1)), shape.texts[line][2]
        name = next((n for k in dict.fromkeys(self.kernels) if k and (n := named(k).get(b))), '')
        if not name:
            said = Counter(m[1] or m[2] for _, text in waits.values() if (m := ASKS.search(text)))
            name = said.most_common(1)[0][0].strip() if said else ''
        least = max(1, puts or block)
        # What goes through it in a program on all cores of a card: from what has come when a core is nearly done.
        late, through = pages['late'], 0.
        if late.any():
            who, back = np.unique(pages['core'][late], return_inverse=True)
            each = np.bincount(back, pages['all'][late])/np.bincount(back)
            through = float(each.mean()*self.cores*np.median(pages['bytes']))
        return dict(through=through, buffer=b, name=name, room=room, block=block, puts=puts, waits=waits, samples=len(inside), mean=float(inside.mean()), empty=float((inside < 1).mean()),
                    full=float((inside > room-least).mean()))

    def verdict(self):
        """(which side limits these cores, and why), in the words of KINDS."""
        s, at = self.share, ORDER.index
        if any(self.kernels[2:]) and self.seen[2:].sum():
            data, room = s[2, at('data')], s[4, at('room')]
            if data >= .35 and data >= room:
                b = max((b for b in self.buffers if ('data', 2) in b['waits']), key=lambda b: b['waits']['data', 2][0], default=None)
                return '供給', f'unpack の {100*data:.0f} % が空の {self.title(b)} 待ち。'*bool(b)+self.source(b)
            if room >= .35:
                b = max((b for b in self.buffers if ('room', 4) in b['waits']), key=lambda b: b['waits']['room', 4][0], default=None)
                return '出力', f'pack の {100*room:.0f} % が満杯の {self.title(b)} 待ち。'*bool(b)+self.sink(b)
            return '計算', f'math に命令がある時間 {100*self.math:.0f} %、unpack のデータ待ち {100*data:.0f} %、pack の空き待ち {100*room:.0f} %'
        movers = [r for r in (0, 1) if self.seen[r].sum() and s[r, at('done')] < .9]
        return '運び', '。'.join(f'{HAND[r]}：{self.most(r)}' for r in movers)

    def title(self, b):
        return f'{b["name"]}（{b["buffer"]}）' if b and b['name'] else f'バッファ {b["buffer"]}' if b else '?'

    def most(self, r, count=2):
        """What a processor does most of the time."""
        s = self.share[r]
        return '、'.join(f'{KINDS[ORDER[i]]} {100*s[i]:.0f} %' for i in np.argsort(-s)[:count] if s[i] > .1)

    def source(self, b):
        """What the one who fills this buffer does."""
        if not b:
            return ''
        who = [r for (what, r) in b['waits'] if what == 'room']
        return f'入れる側は {HAND[who[0]]}：{self.most(who[0])}' if who else ' と '.join(f'{HAND[r]}：{self.most(r)}' for r in (0, 1) if self.seen[r].sum() and self.kernels[r])

    def sink(self, b):
        if not b:
            return ''
        who = [r for (what, r) in b['waits'] if what == 'data']
        return f'取り出す側は {HAND[who[0]]}：{self.most(who[0])}' if who else ' と '.join(f'{HAND[r]}：{self.most(r)}' for r in (0, 1) if self.seen[r].sum() and self.kernels[r])


def kinds(shape, least=.002):
    """Those of a step that take a part of it, in the order of their time. Of a program first the cores that work on it the longest."""
    some = [k for i in range(len(shape.keys)) if (k := Kind(shape, i)).samples > 20]
    whole = {k.name: max(x.us for x in some if x.name == k.name) for k in some}
    return sorted((k for k in some if whole[k.name] > least*shape.all), key=lambda k: (-whole[k.name], k.name, -k.until))


# ---- what a reader gets ----------------------------------------------------------------------------------------------------------------------
def slug(text):
    return re.sub(r'[^\w.]+', '-', text).strip('-').lower()


def label(name):
    """The kernels of a program without what each does there, and the line that sent it."""
    kernels, _, line = name.partition('  ')
    return kernels, ' '.join(line.split())


def short_name(kernels):
    return '+'.join(dict.fromkeys(re.sub('_(io|compute|vector)$', '', k) for k in kernels if k)) or '?'


def percent(x):
    return f'{100*x:.0f}'


def stages(b):
    """How full a buffer is, in what is put in at a time: 0.4/2 is less than a half of two."""
    if not b['samples']:
        return ''
    unit = b['puts'] or b['block'] or 1
    return f'{b["mean"]/unit:.1f}/{b["room"]/unit:g}'


def waiting(b, what):
    return '、'.join(f'{HAND[r]} {percent(share)} %' for (w, r), (share, _) in sorted(b['waits'].items(), key=lambda x: -x[1][0]) if w == what and share >= .005)


def where(b, what):
    some = [(share, text) for (w, _), (share, text) in b['waits'].items() if w == what]
    return max(some)[1] if some else ''


def tables(shape, some):
    """The text about the steps of a shape."""
    out = [f'### {shape.name}：{shape.shape}（人 x 行）、1ステップ {shape.all/1e3:.2f} ms', f'プログラム {len(shape.names)} 個、カード {", ".join(str(c.card) for c in shape.cards)}、{min(shape.steps):,} ステップ以上、'
           f'標本 {len(shape.pc["risc"]):,}（プロセッサー）と {len(shape.pages["inside"]):,}（バッファ）。プログラムの合計 {shape.took.sum()/1e3:.2f} ms。']
    rows, last = [], None
    for k in some:
        side, why = k.verdict()
        rows.append(['' if k.name == last else f'{k.us/1e3:.2f}', '' if k.name == last else f'{100*k.us/shape.all:.1f}', '' if k.name == last else k.programs, short_name(k.kernels), k.cores,
                     percent(k.until), *(k.most(r, 1) for r in range(5)), percent(k.math) if k.seen[3].sum() else '', side, why, '' if k.name == last else label(k.name)[1]])
        last = k.name
    if long := gaps(shape):
        out += [f'プログラムの間のすきまは、合わせて {(shape.all-shape.took.sum())/1e3:.2f} ms（{100*(1-shape.took.sum()/shape.all):.1f} %）。1 µs より長いもの：',
                table(['ms', '%', '回', 'その後のプログラム'], [[f'{us/1e3:.3f}', f'{100*us/shape.all:.1f}', n, ' '.join(label(name))] for us, n, name in long[:8]], left=(3,))]
    out += ['プログラムの種類ごと（時間の長い順。同じプログラムの中では、長く働くコアの組から）：',
            table(['ms', '%', '個', 'カーネル', 'コア', '働く時間 %', *HAND, 'math 命令 %', '律速', '理由', '送った行'], rows, left=(3, 6, 7, 8, 9, 10, 12, 13, 14))]
    rows = []
    for k in some:
        for b in k.buffers:
            rows.append([f'{k.us/1e3:.2f}', short_name(k.kernels), f'{b["name"]} ({b["buffer"]})' if b['name'] else b['buffer'], b['room'], b['puts'] or b['block'] or '', stages(b), *((percent(b['empty']), percent(b['full'])) if b['samples'] else ('', '')),
                         waiting(b, 'data'), waiting(b, 'room'), where(b, 'data'), where(b, 'room')])
    out += ['バッファごと（埋まり方は「平均の段数／全部の段数」。1段は1回に入れる量。空・満は、そのプログラムが動いている時間のうち、1ページもない／次の1段が入らない割合）：',
            table(['ms', 'カーネル', 'バッファ', 'ページ', '1段', '埋まり方', '空 %', '満 %', 'データを待つ', '空きを待つ', 'データを待つ行', '空きを待つ行'], rows, left=(1, 2, 8, 9, 10, 11))]
    return '\n\n'.join(out)


def gaps(shape, least=1.):
    """[(us of a step, how many, the program that comes then)] of the gaps between two programs, where the card has waited for the dispatcher or for the host: the
    longest first."""
    end, found = shape.start+shape.took, defaultdict(list)
    for i, gap in enumerate(np.r_[shape.start[1:], shape.all]-end):
        if gap > least:
            found[shape.names[i+1] if i+1 < len(end) else 'つぎのステップの最初'].append(float(gap))
    return sorted(((sum(some), len(some), name) for name, some in found.items()), reverse=True)


def write_csv(path, head, rows):
    with open(path, 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(head)
        out.writerows(rows)


def buffers_csv(path, shape, some):
    rows = []
    for k in some:
        for b in k.buffers:
            for (what, r), (share, text) in b['waits'].items() or {('', 0): (0, '')}.items():
                rows.append([shape.name, shape.shape, round(shape.all, 1), *label(k.name), '+'.join(x for x in k.kernels if x), k.programs, round(k.us, 1), k.cores, round(k.until, 3), b['buffer'], b['name'], b['room'],
                             b['puts'] or b['block'], round(b['mean'], 2), round(b['empty'], 3), round(b['full'], 3), KINDS.get(what, ''), HAND[r] if what else '', round(share, 3), text])
    write_csv(path, 'name,shape,us_step,program,line,kernels,programs,us,cores,works,buffer,buffer_name,pages,pages_at_once,mean_pages,empty,full,waits_for,processor,share_of_its_time,source'.split(','), rows)


def line_csv(path, shape):
    """A program of the step in every row, in their order: what the cores that work the longest do, and how full their buffers are."""
    rows, wide = [], max(len(HAND), 1)
    pc, pages = shape.pc, shape.pages
    for i, name in enumerate(shape.names):
        until = {k: np.concatenate(x).mean() for (k, j), x in shape.until.items() if j == i}
        if not until:
            continue
        key = max(until, key=until.get)
        own, mine = (pc['place'] == i) & (pc['kind'] == key), (pages['place'] == i) & (pages['kind'] == key)
        most = []
        for r in range(wide):
            what = pc['what'][own & (pc['risc'] == r)]
            what = what[what >= 0]
            top = Counter(what.tolist()).most_common(1)
            most.append(f'{KINDS[ORDER[top[0][0]]]} {100*top[0][1]/len(what):.0f}%' if top else '')
        full = []
        for b in np.unique(pages['buffer'][mine]).tolist():
            those = mine & (pages['buffer'] == b)
            inside, room = pages['inside'][those], pages['room'][those].max()
            if inside.any() or pages['taken'][those].any():
                names = [n for k in shape.keys[key][1] if k and (n := named(k).get(b))]
                full.append(f'{names[0] if names else "cb"}({b}) {inside.mean():.1f}/{room} 空{100*(inside < 1).mean():.0f}% 満{100*(inside >= room).mean():.0f}%')
        gap = (shape.start[i+1] if i+1 < len(shape.names) else shape.all)-shape.start[i]-shape.took[i]
        rows.append([i+1, round(shape.start[i], 1), round(shape.took[i], 2), round(gap, 2), *label(name), short_name(shape.keys[key][1]), *most, ' | '.join(full)])
    write_csv(path, ['no', 'start_us', 'us', 'gap_us', 'program', 'line', 'cores_that_end_last', *HAND, 'buffers'], rows)


def html(path, shape, some, most=4000):
    """The page with the line of time of a step."""
    pc, pages, wide = shape.pc, shape.pages, len(ORDER)
    every = max(.5, shape.all/most)
    best = {}                                               # of each program the kind of its cores that works on it the longest
    for (k, i), x in shape.until.items():
        best[i] = max(best.get(i, (-1, 0)), (np.concatenate(x).mean(), k))
    details, listed, first, cores, fill = {k.number: k for k in some}, [], 0, [], []
    used = {}                                               # {kind: its buffers}: at most twelve, those that change the most
    for k in {k for _, k in best.values()}:
        kind = details.get(k) or Kind(shape, k)
        chosen = sorted((b for b in kind.buffers if b['samples']), key=lambda b: -(b['block'] > 0)*(1+max([s for s, _ in b['waits'].values()] or [0])))[:12]
        used[k] = kind, sorted(chosen, key=lambda b: b['buffer'])
    rows = max([len(b) for _, b in used.values()] or [1])
    folded, rings = {}, []
    for i, name in enumerate(shape.names):
        if i not in best:
            continue
        k, us = best[i][1], shape.took[i]
        kind, buffers = used[k]
        bins = max(1, min(400, round(us/every)))

        def seen(chosen, weight):
            """The shares of a bin: from the samples of this program, and as much as `weight` samples from all others of its kind."""
            a, b = np.zeros((bins, 5, wide)), np.zeros((bins, rows, 4))
            own = chosen(pc) & (pc['what'] >= 0)
            np.add.at(a, (np.minimum((pc['part'][own]*bins).astype(int), bins-1), pc['risc'][own], pc['what'][own]), 1)
            mine = chosen(pages)
            for j, one in enumerate(buffers):
                those = mine & (pages['buffer'] == one['buffer'])
                at, inside, unit = np.minimum((pages['part'][those]*bins).astype(int), bins-1), pages['inside'][those], max(1, one['puts'] or one['block'])
                for c, value in enumerate((np.ones(len(at)), np.minimum(inside/one['room'], 1), inside < 1, inside > one['room']-unit)):
                    np.add.at(b, (at, j, c), value)
            if weight:
                a *= weight/np.maximum(a.sum(2, keepdims=True), weight)
                b *= weight/np.maximum(b[..., :1], weight)
            return a, b
        if (k, bins) not in folded:
            folded[k, bins] = seen(lambda x: x['kind'] == k, 6)
        a, b = (x+y for x, y in zip(seen(lambda x: (x['place'] == i) & (x['kind'] == k), 0), folded[k, bins]))
        one, own = np.zeros((bins, max(1, len(shape.rings)), 2)), shape.ring['place'] == i
        np.add.at(one, (np.minimum((shape.ring['part'][own]*bins).astype(int), bins-1), shape.ring['ring'][own]), np.stack([np.ones(own.sum()), shape.ring['inside'][own]], 1))
        rings.append(np.where(one[..., 0] > 0, np.rint(100*one[..., 1]/np.maximum(one[..., 0], 1)), 255).astype(np.uint8))
        cores.append(np.rint(100*a/np.maximum(a.sum(2, keepdims=True), 1e-9)).astype(np.uint8))
        fill.append(np.where(b[..., :1] > 0, np.rint(100*b[..., 1:]/np.maximum(b[..., :1], 1e-9)), 255).astype(np.uint8))
        said, line = label(name)
        listed.append(dict(no=i+1, name=short_name(kind.kernels) or said, line=line, at=round(float(shape.start[i]), 2), us=round(float(us), 2), bins=bins, first=first, cores='+'.join(dict.fromkeys(x for x in kind.kernels if x)),
                           buffers=[dict(id=x['buffer'], name=x['name'], stages=round(x['room']/max(1, x['puts'] or x['block']), 1)) for x in buffers]))
        first += bins
    at = {p['no']-1: n for n, p in enumerate(listed)}
    top, seen_ = [], set()
    for k in some:
        if k.name not in seen_:
            seen_.add(k.name)
            side, why = k.verdict()
            n = next((i for i, name in enumerate(shape.names) if name == k.name and i in at), None)
            if n is not None:
                top.append(dict(us=round(k.us, 1), n=k.programs, name=short_name(k.kernels), cores=k.cores, side=side, why=why, line=label(k.name)[1], first=at[n]))

    def packed(x):
        return base64.b64encode(zlib.compress(np.concatenate(x).tobytes(), 9)).decode()
    card = shape.cards[0]
    zoom = shlex.join(['bin/rapidtt', 'python', '-m', 'tools.measure.flowpage', str(card.path.parents[2]), '--shape', shape.shape, '--flow', card.path.stem.split('-')[1], '--card', str(card.card), '--program'])
    data = dict(zoom=zoom, all=round(shape.all, 1), order=ORDER, kinds=[*KINDS.values()], hand=HAND, rows=rows, programs=listed, kindsOf=top[:40], cores=packed(cores), fill=packed(fill), ring=packed(rings),
                rings=[f'{r["size"] >> 10} KB × {r["cores"]} コア' for r in shape.rings])
    title = f'{shape.name}：{shape.shape}（人 x 行）、1ステップ {shape.all/1e3:.2f} ms'
    text = (Path(__file__).parent/'flow.html').read_text()
    Path(path).write_text(text.replace('__TITLE__', title).replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')))


def main():
    from . import zoom
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('jobs', nargs='+', type=Path, help='what tools.measure has left, build/measure/<name>')
    p.add_argument('--out', type=Path, help='where the tables and pages go (default: into the folder of the job)')
    p.add_argument('--least', type=int, default=20, help='steps that a shape needs to be shown (default 20)')
    zoom.arguments(p)
    a = p.parse_args()
    if a.program is not None:
        if len(a.jobs) != 1:
            p.error('use --before for the other job')
        return zoom.show(a.jobs[0], a)
    for job in a.jobs:
        out = a.out or job
        out.mkdir(parents=True, exist_ok=True)
        found = defaultdict(list)
        for path in sorted(job.glob('tttools/r*/flow-*-c*.npz')):
            found[path.name.split('-c')[0]].append(path)
        text = []
        for paths in found.values():
            cards = sorted((Card(path) for path in paths), key=lambda c: c.card)
            shapes = Counter(s for c in cards for s, (_, steps) in c.shapes().items() for _ in steps)
            for s in cards:
                here = s.f['what'] < 5
                text.append(f'{s.name}、カード {s.card}：{s.info["seconds"]:.1f} 秒、{s.mhz:.0f} MHz。動いているコアの標本のうち、プログラムの時刻と合った {100*np.mean(s.row[here & s.f["runs"]] >= 0):.1f} %')
            for shape, n in shapes.most_common():
                if n/len(cards) < a.least or any(shape not in c.shapes() for c in cards):
                    continue
                for those in alike(cards, shape):
                    title = cards[0].name+(f'、カード {", ".join(str(c.card) for c in those)}' if len(those) < len(cards) else '')
                    one = Shape(title, those, shape)
                    some, name = kinds(one), slug(f'{cards[0].name} {shape} {"-".join(str(c.card) for c in those) if len(those) < len(cards) else ""}')
                    text.append(tables(one, some))
                    buffers_csv(out/f'flow-{name}-buffers.csv', one, some)
                    line_csv(out/f'flow-{name}-line.csv', one)
                    html(out/f'flow-{name}.html', one, some)
                    print(out/f'flow-{name}.html', flush=True)
        (out/'flow.md').write_text('\n\n'.join(text)+'\n')
        print(out/'flow.md')


if __name__ == '__main__':
    main()
