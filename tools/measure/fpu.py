"""How well the FPU is fed in the steps of a model, why not better, and which card the others wait for: from what flow.py has kept of a run. Without cards:

    bin/rapidtt python -m tools.measure.fpu build/measure/<name>
    bin/rapidtt python -m tools.measure.fpu build/measure/<name> --before build/measure/<the one before>

For each kind of step: its speed, the longest way through the cards, and the programs that take the most time. This is printed, and goes to fpu.md in the folder
of the (first) job.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np

from .flowpage import ORDER, Card, Shape, alike, half, kinds, label, short_name
from .table import table

# The programs that wait for another card. In rapidtt/nn all cards run them together, and they end when the last card has come. V4.1 has programs that do nothing
# but wait, and others that send: the lines of the source tell which ones belong together.
TOGETHER = re.compile(r'nn_sum_|nn_wire|nn_patch_wire|all_gather')
WAITS = re.compile(r'(direct_wait|recv_async|direct_wait\+direct_send)  |\?  received')
SENDS = re.compile(r'\S*(direct_send|send_async)|expert_reply_wire  |\?  sent')
SAME = {'direct.wait(g,*back)': 'direct.send(c,*sends)'}
SHORT = 8.                          # us of a program: in less than this too few samples come for its cores one by one


# ---- the way through the cards ---------------------------------------------------------------------------------------------------------------
class Way:
    """The longest way through the steps of a shape: from the end of a step back to its beginning, and where a program has waited for another card, on from that
    card. What is on this way makes the step longer. What another card does meanwhile does not.

    us: {name of a program: us of a step on the way}, on: {card: us}, waits: {card: us of a step that it waits for others}, all: us of these steps."""
    def __init__(self, cards, shape):
        self.cards, found = cards, [c.shapes()[shape] for c in cards]
        self.first, self.count = [dict(steps) for _, steps in found], [len(numbers) for numbers, _ in found]
        self.kernels = {}
        together = []
        for card, (numbers, _) in zip(cards, found):
            files = [[Path(k).stem for k in card.info['kernels'].get(str(n), [])] for n in numbers]
            together.append([bool(TOGETHER.search(card.names.get(n, '')+' '.join(f))) for n, f in zip(numbers, files)])
            for n, f in zip(numbers, files):
                self.kernels.setdefault(card.names.get(n), f)
        self.steps = sorted(k for k in set.intersection(*map(set, self.first)) if all(k+1 in f for f in self.first))
        self.us, self.on, self.waits, self.all = Counter(), Counter(), Counter(), 0.
        if self.steps and together[0].count(True) and all(t == together[0] for t in together):
            self._together(np.flatnonzero(together[0]))
        elif self.steps:
            self._apart()

    def _together(self, places):
        """rapidtt/nn: all cards run the same programs, and those at `places` end at the same time on all cards. So the one that came last needed the least time for
        it, and no clocks of different cards are compared: they run up to 50 us ahead and behind from one step to the next."""
        at = np.array([[f[k] for k in self.steps] for f in self.first])[:, :, None]+np.arange(self.count[0])
        begin, end = (np.stack([c.rows[a, i]/c.mhz for c, a in zip(self.cards, at)]) for i in (1, 2))      # [cards, steps, programs]
        names = [self.cards[0].names.get(int(n) & 0xffff, '?') for n in self.cards[0].rows[at[0, 0], 0]]
        following = np.stack([c.rows[np.array([f[k+1] for k in self.steps]), 1]/c.mhz for c, f in zip(self.cards, self.first)])
        took, steps, last = end-begin, np.arange(len(self.steps)), len(names)
        for a, b in zip([-1, *places], [*places, last]):
            if a >= 0:                                      # what the exchange itself took is with the card that came last to it
                least, card = took[:, :, a].min(0), took[:, :, a].argmin(0)
                self.us[names[a]] += least.mean()
                for i, c in enumerate(self.cards):
                    self.on[c.card] += (least*(card == i)).mean()
                    self.waits[c.card] += (took[i, :, a]-least).mean()
            # Then on to the next one, on the card that comes last to it. Behind the last one: on the card that ends last.
            since = end[:, :, a] if a >= 0 else begin[:, :, 0]
            card = took[:, :, b].argmin(0) if b < last else (end[:, :, -1]-since).argmax(0)
            own = took[card, steps, a+1:b]
            for p in range(a+1, b):
                self.us[names[p]] += own[:, p-a-1].mean()
            whole = ((begin[:, :, b] if b < last else end[:, :, -1])-since)[card, steps]
            self.us['（プログラムの間のすきま）'] += (whole-own.sum(1)).mean()
            for i, c in enumerate(self.cards):
                self.on[c.card] += (whole*(card == i)).mean()
        self.us['（ホスト、ステップの間）'] = float((following-end[:, :, -1]).min(0).mean())
        self.all = float((following-begin[:, :, 0]).mean())

    def _apart(self):
        """V4.1: every card has its own programs, and some of them wait for what another card sends. The lines of the source tell what belongs together."""
        self.names = [[card.names.get(int(n) & 0xffff, '?') for n in card.rows[:, 0]] for card in self.cards]
        zero = self.cards[0].info['both'][0][0]
        self.begin, self.end = [], []
        for card in self.cards:                             # us by the clock of its host
            (n0, c0), (n1, c1) = card.info['both']
            took = c1-c0 & 0xffffffff
            took += round((card.info['seconds']*1e6*card.mhz-took)/(1 << 32))*(1 << 32)
            for some, i in (self.begin, 1), (self.end, 2):
                some.append((n0-zero+(card.rows[:, i]-card.rows[0, 1]-half(c0-card.rows[0, 1]))*((n1-n0)/took))/1e3)
        lines = [([], []) for _ in self.cards]              # of each card: {line: its programs that wait, that send}
        for i, names in enumerate(self.names):
            waits, sends = defaultdict(list), defaultdict(list)
            for q, name in enumerate(names):
                if WAITS.match(name):
                    waits[self._line(name)].append(q)
                elif SENDS.match(name):
                    sends[name.rpartition('  ')[2].strip()].append(q)
            lines[i] = waits, sends
        self._one_clock(lines)
        some = defaultdict(list)
        for i, (_, sends) in enumerate(lines):
            for line, qs in sends.items():
                some[line] += [(self.begin[i][q], i, q) for q in qs]
        self.sends = {line: (np.array([x[0] for x in sorted(those)]), [x[1:] for x in sorted(those)]) for line, those in some.items()}
        for i, card in enumerate(self.cards):
            first = np.array([self.first[i][k] for k in self.steps])
            at = first[:, None]+np.array([p for p in range(self.count[i]) if WAITS.match(self.names[i][first[0]+p])], int)
            self.waits[card.card] = float((self.end[i][at]-self.begin[i][at]).sum(1).mean())
        some = self.steps[::max(1, len(self.steps)//200)]
        self.all = float(np.mean([self._walk(k) for k in some]))
        for c in self.us, self.on:
            for key in c:
                c[key] /= len(some)

    def _line(self, name):
        text = name.rpartition('  ')[2].strip()
        return SAME.get(text, text)

    def _one_clock(self, lines, window=1e4):
        """Takes away how much the clock of each card is ahead of that of the first one. A program that has waited ends 0 to 3 us behind the one that sent, and there
        are some of them both ways in every window (us). They say it to the microsecond, though the clocks change by up to 50 us from one step to the next."""
        def pairs(i, j):
            """[(1 or -1, when programs of one of the two cards have waited, when those of the other had sent)], for every line."""
            some = []
            for a, b, sign in (i, j, 1), (j, i, -1):
                for line, qs in lines[a][0].items():
                    if line in lines[b][1]:
                        begin, end = self.begin[a][qs], self.end[a][qs]
                        some.append((sign, end[end-begin > 4], self.end[b][lines[b][1][line]]))
            return some

        def ahead_of(some, t, until, near, wide):
            """How much the second card is ahead of the first one between t and until: `near`, to within `wide`. None if too few have waited."""
            found = [np.zeros(0)]
            for sign, waited, sent in some:
                late = near if sign < 0 else 0
                for x in waited[slice(*np.searchsorted(waited, [t+late, until+late]))]:
                    found.append(sign*(sent[slice(*np.searchsorted(sent, [x+sign*near-wide, x+sign*near+wide]))]-x))
            found = np.concatenate(found)
            n, edges = np.histogram(found, bins=np.arange(near-wide, near+wide+2, 2))
            n = np.convolve(n, [1, 1, 1], 'same')
            peaks = edges[:-1][n >= .8*n.max()]+1           # if the steps repeat themselves too well there is more than one
            return float(np.median(found[abs(found-peaks[abs(peaks-near).argmin()]) < 4])) if n.max() >= 5 else None
        ahead, open_ = {0: np.zeros_like}, [0]
        while open_:
            i = open_.pop(0)
            for j in set(range(len(self.cards)))-{*ahead}:
                some, t0, t1 = pairs(i, j), max(self.begin[i][0], self.begin[j][0]), min(self.end[i][-1], self.end[j][-1])
                near, at, found = ahead_of(some, t0, t0+50*window, 0., 3e3), [], []
                for t in np.arange(t0, t1, window) if near is not None else ():
                    if (x := ahead_of(some, t, t+window, near, 150)) is not None:
                        near = x
                        at.append(t+window/2)
                        found.append(x)
                if at:
                    ahead[j] = lambda t, at=at, found=found, of_i=ahead[i]: np.interp(t, at, found)+of_i(t)
                    open_.append(j)
        for j, f in ahead.items():
            late = f(self.begin[j])
            self.begin[j], self.end[j] = self.begin[j]-late, self.end[j]-late

    def _from(self, i, q, t):
        """Program q of card i has ended at t. If it has waited for another card: (that card, its last program that counts, when it was over, what the time since then is)."""
        name, begun = self.names[i][q], self.begin[i][q]
        if not WAITS.match(name) or t-begun < 2.5 or (line := self._line(name)) not in self.sends:
            return None
        at, some = self.sends[line]
        near = slice(max(0, int(np.searchsorted(at, t))-6), int(np.searchsorted(at, t))+6)
        near = [(since, j, p, abs(self.end[j][p]-t)) for since, (j, p) in zip(at[near], some[near]) if j != i]
        if sent := [x for x in near if x[0]-3 < t < x[0]+400 and x[3] < 150]:
            since, j, p, _ = min(sent, key=lambda x: x[3])
            return (j, p-1, since, '（送り始めてから、届くまで）') if since > begun else None
        for since, j, p, _ in near:                         # the program before the send has written it, piece by piece
            now = int(np.searchsorted(self.begin[j], t, 'right'))-1
            if 0 < since-t < 150 and not (WAITS.match(self.names[j][now]) and self.end[j][now] > t-1):
                return j, now, t, name
        return None

    def _walk(self, k):
        cards = range(len(self.cards))
        begin = min(self.begin[i][self.first[i][k]] for i in cards)
        last = [self.first[i][k]+self.count[i]-1 for i in cards]
        i = max(cards, key=lambda i: self.end[i][last[i]])
        q, t = last[i], self.end[i][last[i]]
        following = min(self.begin[j][self.first[j][k+1]] for j in cards)
        self.us['（ホスト、ステップの間）'] += max(0., following-t)
        for _ in range(20000):
            if t <= begin or q < 0:
                break
            j, p, since, what = self._from(i, q, t) or (i, q-1, max(min(t, self.begin[i][q]), begin), self.names[i][q])
            self.us[what] += t-since
            self.on[self.cards[j].card] += t-since
            i, q, t = j, p, since
            if q >= 0 and self.end[i][q] < t:
                self.us['（プログラムの間のすきま）'] += t-max(self.end[i][q], begin)
                t = max(self.end[i][q], begin)
        return following-begin

    def text(self, most=10):
        rows = [[f'{us/1e3:.2f}', f'{100*us/self.all:.0f}', title(name, self.kernels.get(name))] for name, us in self.us.most_common(most) if us > .005*self.all]
        cards = [[c.card, f'{self.on[c.card]/1e3:.2f}', f'{self.waits[c.card]/1e3:.2f}'] for c in self.cards]
        each = Counter()
        for name, us in self.us.items():
            each[re.sub(r', .*', '', title(name, self.kernels.get(name)).split('`')[1])] += us
        return '\n\n'.join([
            f'**道すじ**（1ステップの終わりから始めへ、待ちは相手のカードへたどったもの。ここにあるものだけが、ステップを長くする）：{self.all/1e3:.2f} ms',
            table(['カード', '道すじの上 ms', 'ほかのカードを待つ ms'], cards), table(['ms', '%', '道すじの上のプログラム'], rows, left=(2,)),
            'カーネルごとに足すと：'+'、'.join(f'{name} {us/1e3:.2f}（{100*us/self.all:.0f} %）' for name, us in each.most_common() if us > .01*self.all)+'。'])


# ---- the programs ----------------------------------------------------------------------------------------------------------------------------
def title(name, kernels=None):
    """The kernels of a program, and the line that sent it."""
    head, line = label(name)
    head = short_name(kernels) if kernels and head in ('generic_op', '?') else head
    head = head if len(head) < 45 else head[:42].rpartition('+')[0]+'+…'
    if found := re.match(r'((?:[a-z]+ )?[\w.]+:\d+(?: > [\w.]+:\d+)*) ?(.*)', line):
        line = found[1] if ' > ' in found[1] else f'{found[1]} {found[2][:36]}'
    return f'`{head}` {line}'.strip()


def groups(cards, shape):
    """The cards in groups that run the same programs, and take as long for them."""
    out = []
    for those in alike(cards, shape):
        own = []
        for card in those:
            numbers, steps = card.shapes()[shape]
            at = np.array([a for _, a in steps], int)[:, None]+np.arange(len(numbers))
            us, by = ((card.rows[at, 2]-card.rows[at, 1])/card.mhz).mean(0), Counter()
            for n, x in zip(numbers, us):
                if not TOGETHER.search(card.names.get(n, '')+' '.join(card.info['kernels'].get(str(n), []))):
                    by[card.names.get(n)] += x
            for some, mean in own:
                if sum(abs(by[n]-mean[n]) for n in {*by, *mean}) < .06*us.sum():
                    some.append(card)
                    break
            else:
                own.append(([card], by))
        out += [some for some, _ in own]
    return out


class Fed:
    """How the longest programs of a Shape feed the FPU: rows, one for each program, of the cores that compute the most there."""
    def __init__(self, shape, most=8):
        self.shape, some = shape, kinds(shape, .003)
        self.rows = [self._row([k for k in some if k.name == name]) for name in list(dict.fromkeys(k.name for k in some))[:most]]

    def _row(self, some):
        computes = [k for k in some if k.kernels[3] and k.seen[3].sum() and k.samples > 200]
        k = max(computes, key=lambda k: k.math*k.cores*k.until+1e-6*k.until, default=max(some, key=lambda k: k.until))
        us = k.us/k.programs
        out = dict(kind=k, name=k.name, title=title(k.name, k.kernels), n=k.programs, ms=k.us/1e3, us=us, fpu=None, works=k.until, cores=k.cores)
        if not computes or WAITS.match(k.name) or TOGETHER.search(k.name+' '.join(k.kernels)):
            return out
        bits, core = k.bit('math'), k.state['core'][k.state['word'] == 0]
        cores, count = np.unique(core, return_counts=True)
        each = [bits[core == c].mean() for c in cores[count >= 60]]
        mine = [np.concatenate(x) for (kind, _), x in self.shape.until.items() if kind == k.number]
        empty = [float(np.mean(~k.bit(key)[~bits])) if (~bits).any() else 0. for key in 'ab']
        waits = {what: sorted(((b['waits'][what, r][0], b, b['waits'][what, r][1]) for b in k.buffers if (what, r) in b['waits']), key=lambda x: -x[0]) for what, r in (('data', 2), ('room', 4))}
        out.update(fpu=float(k.math), spread=(min(each), max(each)) if len(each) > len(cores)/2 else None, empty=empty, unpacks=float(k.bit('unpacking').mean()) if k.bit('unpacking').size else 0., waits=waits,
                   data=k.share[2, ORDER.index('data')], room=k.share[4, ORDER.index('room')], middle=float(np.mean([np.max(x)-np.median(x) for x in mine])) if mine else 0.)
        return out

    def gain(self, r):
        """ms that the step has less at most if the FPU of all cores had work all the time."""
        return r['ms']*(1-r['fpu']*(r['works'] if r['us'] >= SHORT else 1)) if r['fpu'] is not None else None

    def text(self):
        rows = []
        for r in self.rows:
            k, line = r['kind'], [r['title'], f'{r["ms"]:.2f}（{r["n"]}×{r["us"]:.1f} µs）']
            if r['fpu'] is None:
                line += ['', '', '', '', '']
            else:
                first = [f'{b["name"] or "CB"}（{b["buffer"]}）{100*s:.0f} %' for s, b, _ in r['waits']['data'][:2] if s > .03]
                source = re.sub(r'.* > ', '', r['waits']['data'][0][2].partition('  `')[0]) if first else ''
                line += [f'{100*r["fpu"]:.0f}'+(f'（{100*r["spread"][0]:.0f}〜{100*r["spread"][1]:.0f}）' if r['spread'] else ''), '／'.join(f'{100*x:.0f}' for x in r['empty']), f'{100*r["unpacks"]:.0f}',
                         f'{100*r["data"]:.0f}'+(f'：{"、".join(first)}、{source}' if first else ''), f'{100*r["room"]:.0f}'+(f'：{r["waits"]["room"][0][1]["name"]}' if r['waits']['room'] and r['room'] > .03 else '')]
            movers = ' ／ '.join(k.most(i, 2) or '—' for i in (0, 1))
            line += [movers, '短くて測れない' if r['us'] < SHORT else f'平均 {100*r["works"]:.0f} %'+(f'、真ん中は最後より {r["middle"]*r["us"]:.0f} µs 早い' if r['us'] >= 30 and r.get('middle', 0)*r['us'] >= 2 else ''),
                     f'{self.gain(r):.2f}' if r['fpu'] is not None and r['us'] >= SHORT else '']
            rows.append(line)
        return table(['プログラム', '1ステップの ms', 'FPU に命令 %（コアの最小〜最大）', 'ないとき SrcA／SrcB 空 %', 'unpacker 動作 %', 'TRISC0 が CB の空で待つ %（CB、行）', '出力待ち %', 'BRISC ／ NCRISC がしていること', 'コアが働く時間',
                      'FPU が埋まれば縮む ms（上限）'], rows, left=(0, 2, 5, 6, 7, 8))


def speed(shape, us):
    people, rows = map(int, shape.split(' x '))
    return f'{people*1e6/us:,.0f} トークン/秒' if rows == 1 else f'{people*rows*1e6/us:,.0f} 行/秒（{people}人 × {rows}行）'


def flows(job, least):
    """[(name, shape, the cards)] of the steps in a run."""
    found = defaultdict(list)
    for path in sorted(job.glob('tttools/r*/flow-*-c*.npz')):
        found[path.name.split('-c')[0]].append(path)
    out = []
    for paths in found.values():
        cards = sorted((Card(path) for path in paths), key=lambda c: c.card)
        count = Counter({s: min(len(c.shapes()[s][1]) if s in c.shapes() else 0 for c in cards) for c in cards for s in c.shapes()})
        out += [(cards[0].name, s, cards) for s, n in count.most_common() if n >= least]
    return out


def look(name, shape, cards, most, everyone=False):
    """[(text about the cards, Shape, Fed)] for the cards that the step has to wait for, and the Way (None on one card)."""
    way, some = Way(cards, shape) if len(cards) > 1 else None, groups(cards, shape)
    if way and not everyone:
        on = [sum(way.on[c.card] for c in those) for those in some]
        some = [those for those, us in zip(some, on) if us >= .2*sum(on)] or some
    out = []
    for those in some:
        one = Shape(name, those, shape)
        out.append((f'カード {"・".join(str(c.card) for c in those)}', one, Fed(one, most)))
    return out, way


def same(row):
    """What a program is called before and after a change: without the numbers of the lines."""
    return re.sub(r':\d+', '', row['title'])


def difference(before, after):
    """The programs of two Feds side by side, the largest difference first."""
    both = [defaultdict(lambda: [0., None]), defaultdict(lambda: [0., None])]
    for some, fed in zip(both, (before, after)):
        for r in fed.rows:
            entry = some[same(r)]
            entry[0], entry[1] = entry[0]+r['ms'], entry[1] or r
    rows = []
    for key in {**both[0], **both[1]}:
        (a, x), (b, y) = (some[key] if key in some else (0., None) for some in both)

        def two(value):
            return ' → '.join('' if r is None or r['fpu'] is None else f'{100*value(r):.0f}' for r in (x, y))
        rows.append((b-a, [key, f'{a:.2f} → {b:.2f}', f'{b-a:+.2f}', two(lambda r: r['fpu']), two(lambda r: r['data']), two(lambda r: r['room']), two(lambda r: r['works'])]))
    return table(['プログラム', 'ms', '差', 'FPU に命令 %', 'CB の空で待つ %', '出力待ち %', 'コアが働く %'], [r for _, r in sorted(rows, key=lambda x: -abs(x[0]))], left=(0,))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('job', type=Path, help='what tools.measure has left, build/measure/<name>')
    p.add_argument('--before', type=Path, help='that of a run of the same test before a change')
    p.add_argument('--shape', help="only the steps of this shape, such as '8 x 1': people x rows")
    p.add_argument('--programs', type=int, default=8, help='so many of the longest ones (default 8)')
    p.add_argument('--every', action='store_true', help='also the cards that nobody waits for')
    p.add_argument('--least', type=int, default=20, help='steps that a shape needs to be shown (default 20)')
    p.add_argument('--out', type=Path, help='the file for the text (default: fpu.md in the folder of the job)')
    a = p.parse_args()
    text, old = [], {}
    for name, shape, cards in flows(a.before, a.least) if a.before else []:
        if a.shape in (None, shape):
            old[name, shape] = look(name, shape, cards, 40, a.every)[0]

    def say(x):
        text.append(x)
        print(x+'\n', flush=True)
    for name, shape, cards in flows(a.job, a.least):
        if a.shape not in (None, shape):
            continue
        some, way = look(name, shape, cards, 40 if a.before else a.programs, a.every)
        whole = max(one.all for _, one, _ in some)
        say(f'### {name}、{len(cards)}枚：{shape}（人 x 行）')
        was = old.get((name, shape))
        say(f'**速さ：{speed(shape, whole)}**（1ステップ {whole/1e3:.2f} ms、{min(min(one.steps) for _, one, _ in some):,} ステップ以上）'
            + (f'。前は {speed(shape, max(one.all for _, one, _ in was))}（{max(one.all for _, one, _ in was)/1e3:.2f} ms）' if was else ''))
        if way:
            say(way.text())
        for i, (which, one, fed) in enumerate(some):
            fed.rows, rows = fed.rows[:a.programs], fed.rows
            say(f'{which}（標本 {len(one.pc["risc"]):,}）：\n\n{fed.text()}')
            fed.rows = rows
            if was and i < len(was):
                say(f'前（{was[i][0]}）との差：\n\n{difference(was[i][2], fed)}')
    (a.out or a.job/'fpu.md').write_text('\n\n'.join(text)+'\n')
    print(a.out or a.job/'fpu.md')


if __name__ == '__main__':
    main()
