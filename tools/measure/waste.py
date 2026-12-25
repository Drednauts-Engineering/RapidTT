"""What is left to do: where the steps of a model take clearly longer than they have to, and what its team says of each such place.

A place is a kind of program, all gaps between the programs, or the time in which the cards wait for the host. It is left if it takes more than RATIO times
what it has to, and the step would lose WORTH of its time without the rest. What a kind of program has to take is its floor (floors.py), if all cards
shared its work evenly. So one that every card runs in full is left, and one for which the other cards wait.

What the team says is in docs/optimization/steps/<model>.md, in any table with the columns 所, 段 and 状態:

    | 所 | 段 | 状態 | 手と理由 |
    | `nn_experts` | 4枚 生成 | 作っている | …                          a program by its name, and by a piece of its line if there are several: `nn_dense` `mix.step`
    | ホスト | | 済み 12/23 21:30 | …                                      or すきま. An empty 段 stands for all, else each of its words has to fit
    | `nn_route` | 2枚 読み込み | やめた | 小さい試験で 52.1 → 52.0 us     with a number that was measured

済み needs the time from which on the trees have it, and やめた a reason: what is done or given up in another way counts as if nobody had said a thing. All
other words mean that somebody is at it. The heading or the bold line above a table can say 生成 or 読み込み, and on how many cards, for all its rows.
A column 下限 ms can give the floor of a program that no tool can measure, those of DeepSeek V4.1. A column 根拠 says how anybody knows the cause: 測った and with
what, 計算, or 仮説. Without it the page says that there is none.
"""
from collections import defaultdict
from datetime import datetime
from difflib import SequenceMatcher
import re
from typing import NamedTuple

from . import floors
from .table import chunk, table

RATIO, WORTH = 1.3, .01
LEAST = dict(program=floors.LAUNCH/floors.CLOCK, gap=.1, host=2.5)          # us of what does nothing: a program, the gap behind it, and the start of a step
GENERATE, READ = '生成', '読み込み'
PLACES = {0: '始め', 16384: '1.6万の後', 131072: '13万の後'}                # tokens of the text before a chunk
GAPS, HOST = 'すきま', 'ホスト'
BETWEEN = re.compile('sum|gather|reduce|broadcast|send|recv|wire')          # cards. More of them do not make these shorter
UNITS = 'FPU', 'SFPU'
NONE, STILL, WHY = '**手つかず**', '**済みの後も残っている**', '**やめた理由に、測った数字がない**'
SOON, NOW, AGAIN, UNKNOWN, ENOUGH = 'まだ（計画あり）', '作っている', '済み。測り直しを待つ', '下限がない', 'やめた'
ORDER = NONE, STILL, WHY, SOON, NOW, AGAIN, UNKNOWN, ENOUGH
GROUNDS, GROUNDLESS = '測った|計算|仮説', '**根拠なし**'


class Stage(NamedTuple):
    """Steps of one kind. The page shows those of one `what` side by side, by their order."""
    what: str
    order: tuple
    label: str


def stage(name):
    """The Stage of a step, or None: a step that somebody has only measured to compare it with others."""
    if 'alone' in name:
        return None
    if c := chunk(name):
        return Stage(READ, (c.place, c.rows), f'{PLACES.get(c.place) or f"{c.before:,}の後"}、{c.rows:,}行')
    if found := re.search(r'drafts for (\d+)', name):
        return Stage(GENERATE, (1000, int(found[1])), f'下書き、{found[1]}人分')
    for people, rows in (r'(\d+) x (\d+) rows?', None), (r'(\d+) sequences with (\d+) rows', None), (r'(\d+) sequences|next token of (\d+) texts', 1), (r'(\d+) rows?', 0):
        if found := re.search(people, name):
            a, b = (int(x) if x else 0 for x in (*found.groups(), None)[:2])
            a, b = (a, b) if rows is None else (a or b, 1) if rows else (1, a)
            return Stage(GENERATE, (a, b), f'{a}人×{b}行')
    return None


def stages(records, whole=False):
    """{(cards, on, what): {label: record}}: with the set `standard` if it was measured on these cards, and of the real texts the one that takes the longest.
    whole: also those of which only the time of all is known."""
    sets = defaultdict(lambda: defaultdict(list))
    for r in records:
        if (s := stage(r['name'])) and (whole or r['kinds']):
            sets[r['cards'], r['on'], s.what][r['name'].split(', ')[0]].append((s, r))
    out = {}
    for key, some in sorted(sets.items()):
        found = {}
        # A step stands for its stage as it was measured last. More words in its name mean that it is a special one of its kind.
        those = sorted(some.get('standard') or max(some.values(), key=len), key=lambda x: len(x[1]['name']))
        those = sorted(those, key=lambda x: x[1]['date'], reverse=True) if key[-1] == GENERATE else sorted(those, key=lambda x: slowest(x[1]))
        for s, r in sorted(those, key=lambda x: x[0].order):
            found.setdefault(s.label, r)
        out[key] = found
    return out


def latest(records):
    """Of a chunk with one text only the newest record. The names of the others can have more words: somebody has measured it again, but not all of its programs."""
    out = {}
    for r in sorted(records, key=lambda r: r['date']):
        out[r['on'], r['name'].split(', ')[0], chunk(r['name']) or r['name']] = r
    return list(out.values())


def equal(a, b):
    """Whether two names stand for the same step, on other cards: some engines read a few rows more in a chunk on more of them."""
    c, d = chunk(a), chunk(b)
    return a == b or bool(c and d) and a.split(', a chunk')[0] == b.split(', a chunk')[0] and (c.place, c.text) == (d.place, d.text) and abs(c.rows-d.rows) < .1*c.rows


def slowest(r):
    """The key for chunks: first those of real texts."""
    text = chunk(r['name']).text
    return 1 if not text else 2 if text == 'words' else 0, -r['us']


def same(kinds, others):
    """{(name, line): the kind among `others` that is the same}: the one with this name and line, or else, for a line that somebody has edited since, the
    one with this name and number whose line is the most like it."""
    out = {(k[0], k[1]): k for k in others}
    new, gone = ([k for k in some if (k[0], k[1]) not in {(o[0], o[1]) for o in all_}] for some, all_ in ((kinds, others), (others, kinds)))
    alike = sorted(((SequenceMatcher(None, a[1], b[1]).ratio(), i, j) for i, a in enumerate(new) for j, b in enumerate(gone) if (a[0], a[2]) == (b[0], b[2])), reverse=True)
    used = [set(), set()]
    for ratio, i, j in alike:
        if ratio > .6 and i not in used[0] and j not in used[1]:
            used[0].add(i), used[1].add(j)
            out[new[i][0], new[i][1]] = gone[j]
    return out


class Place(NamedTuple):
    many: int                       # programs
    now: float                      # us of a step
    least: float                    # us that it has to take, or None
    why: str

    def left(self, step):
        if self.least is None:
            return self.now >= WORTH*step
        return self.now > RATIO*self.least and self.now-self.least >= WORTH*step

    def gain(self):
        return self.now-(self.least or 0)


def places(r, fewer=()):
    """{(name, line): Place} of a step. fewer: the records of the same step on fewer cards."""
    out, kinds = {}, r['kinds']
    fewer = [(o, same(kinds, o['kinds'])) for o in sorted(fewer, key=lambda o: o['cards'])]
    for name, line, n, us, _, floor, by, uneven in kinds:
        why, least = [], floor
        if floor is not None and by != 'PCIe':                              # the RAM of a host gives its cards no more together than one of them
            least = floor*(1-uneven/us if us else 1)
        if uneven >= WORTH*r['us']:
            why.append(f'ほかのカードが {ms(uneven)} 待つ')
        few = next(((o, there[name, line]) for o, there in fewer if (name, line) in there), None)
        if few and not BETWEEN.search(name):
            o, (*_, there, _, least_there, by_there, uneven_there) = few
            part = o['cards']/r['cards']
            if us-there*part >= WORTH*r['us'] and us > 1.1*there*part:
                why.append(f'{o["on"]}で {ms(there)}：割れていない')
            if least_there is not None:
                share = part*least_there*(1-uneven_there/there if there else 1)
                # On two hosts nobody counts the clocks of the FPU: it is known from fewer cards.
                if by_there in UNITS and by not in UNITS and share > (least or 0) or least is None:
                    least, by = share, by_there
                elif by_there not in UNITS or by in UNITS:
                    least = min(least, share)
        if least is not None:
            by, least = max(((dict(PCIe='RAM', link='リンク').get(by, by), least), ('起動', LEAST['program']*n)), key=lambda x: x[1])
            why.insert(0, f'{by}の {us/least:.1f}倍')
        if r['on'].endswith('枚') and not name.startswith('nn_'):            # the kernels of rapidtt/nn. DeepSeek V4.1 has other names, and other cards: 1x2
            why.append('標準の演算')
        out[name, line] = Place(n, us, least, '、'.join(why))
    behind = sorted(((gap, name) for name, _, _, _, gap, *_ in kinds), reverse=True)[:2]
    n = sum(k[2] for k in kinds)
    out[GAPS, ''] = Place(n, sum(k[4] for k in kinds), LEAST['gap']*n, '多いのは '+'、'.join(f'`{name}` の後 {ms(gap)}' for gap, name in behind))
    out[HOST, ''] = Place(1, r['host'], LEAST['host'], 'ほかのカードを待つ分も' if chunk(r['name']) else '最後のプログラムから、次のステップまで')
    return out


# ---- what the team says --------------------------------------------------------------------------------------------------------------
class Plan:
    """The rows of the tables in a plan that say something of a place."""
    def __init__(self, text):
        self.rows, head, over = [], None, []                # (what the line above the table says of the steps, {column: cell})
        for line in text.splitlines():
            cells = [c.strip() for c in re.split(r'(?<!\\)\|', line.strip())[1:-1]] if line.lstrip().startswith('|') else None
            if line.startswith(('#', '**')):
                over = [found for words in (f'{GENERATE}|{READ}', r'\d枚|\dx\d') if (found := re.findall(words, line))]
            if cells is None or head is None:
                head = cells
            elif {'所', '状態'} <= set(head) and set(''.join(cells)) - set('-: '):
                self.rows.append((over, dict(zip(head, cells))))

    def row(self, name, line, label):
        """What it says of a place in a step, or None. label: of the step, with all words that 段 can have."""
        for over, row in self.rows:
            words = re.findall('`([^`]+)`', row['所'])
            here = words[0] == name and all(w.rstrip('.') in line for w in words[1:]) if words else name in row['所'] and not line
            if here and all(w in label for w in re.split('[ 、,]+', row.get('段', '')) if w) and all(any(w in label for w in some) for some in over):
                return row
        return None

    def state(self, name, line, label, measured):
        """measured: when the tree of the job was made, in ns."""
        row = self.row(name, line, label)
        return self.judge(row, measured) if row else NONE

    def least(self, name, line, label):
        """us that somebody has computed, for a program whose floor no tool can measure."""
        found = re.search(r'[\d.]+', (self.row(name, line, label) or {}).get('下限 ms', ''))
        return 1e3*float(found[0]) if found else None

    @staticmethod
    def reason(row):
        """Why something was given up: what is behind the word, or in the last column."""
        return row['状態'].partition('やめた')[2].lstrip('：:。、 ') or [*row.values()][-1]

    @staticmethod
    def judge(row, measured):
        state, rest = row['状態'], ' '.join(v for k, v in row.items() if k not in ('所', '段'))
        if 'やめた' in state:
            return ENOUGH if re.search(r'\d', rest) else WHY
        if '済み' in state:
            found = re.search(r'(\d+)/(\d+) (\d+):(\d+)', state)
            year = datetime.fromtimestamp(measured/1e9).year
            return AGAIN if found and datetime(year, *map(int, found.groups())).timestamp()*1e9 > measured else STILL
        return NOW if '作っている' in state else SOON


# ---- tables --------------------------------------------------------------------------------------------------------------------------
def ms(us):
    return '' if us is None else f'{us/1e3:.2f}'


def percent(part):
    return f'{100*part:.0f} %' if part >= .095 else f'{100*part:.1f} %'


def cell(p, step, left):
    """What a place takes in a step, and if it is left what it has to take, and how much of the step that would save."""
    if not p:
        return ''
    return f'{ms(p.now)} → {ms(p.least)}（{percent(p.gain()/step)}）' if left and p.least is not None else ms(p.now)


class Left:
    """The places that are left in the steps of one `what` on so many cards."""
    def __init__(self, on, what, steps, records, plan):
        """steps: {label: record}. records: all of the model."""
        self.on, self.what, self.steps, rows = on, what, steps, defaultdict(dict)
        self.last = next((some for (_, *key), some in stages(latest([r for r in records if r['on'] == on]), whole=True).items() if key == [on, what]), {})
        self.whole = {label: r['us']+self.behind(label) for label, r in steps.items()}                  # us that the shares are of
        self.all = {label: places(r, [o for o in records if equal(o['name'], r['name']) and o['cards'] < r['cards']]) for label, r in steps.items()}
        for label, some in self.all.items():
            for key, p in some.items():
                if p.least is None and (least := plan.least(*key, f'{on} {what} {label}')):
                    some[key] = p._replace(least=least, why='、'.join(filter(None, (f'計算した下限の {p.now/least:.1f}倍', p.why))))
        for label, r in steps.items():
            for key, p in self.all[label].items():
                if p.left(self.whole[label]):
                    rows[key][label] = p
        self.rows = []                      # (state, share of the step, key, {label: Place}, the steps that have this state if not all, what the team says, how it knows)
        for key, some in rows.items():
            states = {label: plan.state(*key, f'{on} {what} {label}', int(re.match(r'\d*', steps[label]['job'])[0] or 0)) for label in some}
            states = {label: UNKNOWN if s == NONE and some[label].least is None else s for label, s in states.items()}
            worst = min(states.values(), key=ORDER.index)
            only = [label for label, s in states.items() if s == worst]
            row = plan.row(*key, f'{on} {what} {only[0]}') or {}
            said = row.get('状態', '') if worst in (SOON, NOW) else plan.reason(row) if worst == ENOUGH else ''
            ground = row.get('根拠', '')
            ground = ground if re.search(GROUNDS, ground) else GROUNDLESS if worst in (SOON, NOW) else ''
            sure = [label for label in only if some[label].least is not None] or only
            self.rows.append((worst, max(some[label].gain()/self.whole[label] for label in sure), key, some, only if len(set(states.values())) > 1 else [], said, ground))
        self.rows.sort(key=lambda r: (r[0] == ENOUGH, -r[1]))          # of a program without a floor all of its time may be too much

    def behind(self, label):
        """us of the step that confirms the drafts for so many people: what drafts alone take is only a part of a step."""
        (first, people), orders = stage(self.steps[label]['name']).order, {stage(r['name']).order: r['us'] for r in self.steps.values()}
        return orders[max(k for k in orders if k[0] == people)] if self.what == GENERATE and first == 1000 and any(k[0] == people for k in orders) else 0

    def missing(self):
        """What nobody has measured yet, although the stage is over only when it is."""
        orders = [stage(r['name']).order for r in self.steps.values()]
        if self.what == READ:
            wanted = {name: any(before == at for before, _ in orders) for at, name in PLACES.items()}
        else:
            wanted = {'1人×1行': (1, 1) in orders, '何人か': any(1 < people < 1000 for people, _ in orders), '下書きの行数': any(people == 1 < rows for people, rows in orders)}
        return [name for name, there in wanted.items() if not there]+['下限（`--passes time,lines`）']*any(p.least is None for some in self.all.values() for p in some.values())

    def open(self):
        return [r for r in self.rows if r[0] != ENOUGH]

    def then(self, label):
        """us of the step when nothing is left, but for what is given up. None if there is a floor that nobody knows."""
        some = [r[3][label] for r in self.open() if label in r[3]]
        return None if any(p.least is None for p in some) else self.steps[label]['us']-sum(p.now-RATIO*p.least for p in some)

    def table(self):
        """All programs that take WORTH of a step, those that are left first. The columns add up to the step."""
        steps, body, shown = self.steps, [], set()
        fine = {key: {label: x[key] for label, x in self.all.items() if key in x} for key in dict.fromkeys(k for x in self.all.values() for k in x)}
        rows = self.rows+sorted((('○', max(p.now/steps[label]['us'] for label, p in some.items()), key, {}, [], '', '') for key, some in fine.items()
                                 if key not in {r[2] for r in self.rows} and any(p.now >= WORTH*self.whole[label] for label, p in some.items())), key=lambda r: -r[1])
        for state, _, (name, line), some, only, said, ground in rows:
            shown.add((name, line))
            there = fine[name, line]
            worst = max((some or there).items(), key=lambda x: (x[1].gain() if some else x[1].now)/self.whole[x[0]])[1]
            body.append([f'`{name}`' if line else name, f'`{line[:60]}`' if line else '', worst.many, (f'{state}：{said}' if state == ENOUGH else said or state)+(f'（{"、".join(only)}）' if only else ''), ground,
                         *(cell(there.get(label), self.whole[label], label in some) for label in steps), worst.why])
        rest = [[p for key, p in x.items() if key not in shown] for x in self.all.values()]
        small = [sum(p.gain() for p in x.values() if p.least is not None and p.now > RATIO*p.least and not p.left(us))/us for x, us in zip(self.all.values(), self.whole.values())]
        body += [['ほか', '', max(sum(p.many for p in x) for x in rest), '', '', *(ms(sum(p.now for p in x)) for x in rest), ''],
                 ['聞いているときとの差と、説明できない分', '', '', '', '', *(ms(r['us']-sum(p.now for p in x.values())) for x, r in zip(self.all.values(), steps.values())), ''],
                 ['**1ステップ**', '', '', '', '', *(f'**{ms(r["us"])} → {ms(self.then(label)) or "?"}**' for label, r in steps.items()),
                  f'小さいものも、合わせると {percent(max(small))} 縮みうる'*(max(small) >= WORTH)]]
        return table(['所', '行', '個', '状態', '根拠', *steps, 'なぜ'], body, left=[i for i in range(len(steps)+6) if i != 2])

    def paste(self):
        """The rows that nobody has said a thing of, for the plan. Those without a floor need a measurement first."""
        return [f'| `{name}`{f" `{line[:40]}`" if line else ""} | {self.on} {self.what} | まだ | 仮説 | |' if line else f'| {name} | {self.on} {self.what} | まだ | 仮説 | |'
                for state, _, (name, line), *_ in self.rows if state == NONE]


class Whole(NamedTuple):
    """A stage of which nobody has written down the programs: only the time of all is known."""
    on: str
    what: str
    steps: dict                     # {label: record}


def whole(records):
    """[Whole] of a model: the stages that left() does not have."""
    known = stages(records)
    return [Whole(*key[1:], steps) for key, steps in stages(records, whole=True).items() if key not in known]


def left(records, text):
    """[Left] of a model. records: with the floors that are known. text: its plan."""
    plan = Plan(text or '')
    return [Left(on, what, steps, records, plan) for (_, on, what), steps in stages(records).items()]


def summary(models, goals, most=5):
    """models: {model: [Left or Whole]}. One line for each stage: how far it is from its floor, what would shorten it the most, and what the team has given up
    and why."""
    def first(rows, steps):
        out = []
        for state, share, (name, line), some, only, said, ground in rows[:most]:
            ratio = max((p.now/p.least for label, p in some.items() if line and p.least is not None and label in (only or some)), default=None)
            text = f'{f"`{name}`" if line else name} {percent(share)}（{"、".join(filter(None, (ratio and f"{ratio:.1f}倍", said or state.strip("*"), ground.partition("：")[0].strip("*"))))}）'
            out.append(f'**{text}**' if state in (NONE, STILL, WHY) or ground == GROUNDLESS else text)
        return '、'.join(out)+f'、ほか {len(rows)-most}'*(len(rows) > most)
    body = []
    for model, some in models.items():
        wanted = [(on, what) for what, kind in ((GENERATE, 'steps'), (READ, 'chunks')) for on in goals.get(model, {}).get(kind, ())]
        there = {(x.on, x.what): x for x in some}
        for on, what in dict.fromkeys([*sorted([*there, *wanted], key=lambda k: (k[1] == READ, k[0]))]):
            if not (x := there.get((on, what))):
                body.append([model, what, on, '', '', '', '**測っていない**', '', '', ''])
                continue
            # One stands for all: a person with a row, or the largest chunk far enough in a text.
            label = max((l for l in x.steps if what == READ), key=lambda l: (stage(x.steps[l]['name']).order[0] == 16384, stage(x.steps[l]['name']).order[1]), default=next(iter(x.steps)))
            r, floor = x.steps[label], max(x.steps[label]['floors'].values(), default=None)
            last, about = r if isinstance(x, Whole) else x.last.get(label, r), [f'{c.rows:,}行'] if (c := chunk(r['name'])) else []
            if last['date'] > r['date'] and last['name'].split(', ')[0] == r['name'].split(', ')[0]:
                about.append(f'内訳は {ms(r["us"])} の版')
            else:
                last = r
            now = [model, what, on, f'**{ms(last["us"])}**'+f'（{"、".join(about)}）'*bool(about), f'{last["us"]/floor:.2f}' if floor else '']
            if isinstance(x, Whole):
                body.append([*now, '?', '**内訳の記録がない**', '', '', ''])
                continue
            rows, missing = x.open(), x.missing()
            known, new = [y for y in rows if y[0] != UNKNOWN], [y for y in rows if y[0] in (NONE, STILL, WHY)]
            body.append([*now, ms(x.then(label)) or '?',
                         f'**{len(known)}**'+f'（手つかず {len(new)}）'*bool(new)+f'、下限なし {len(rows)-len(known)}'*(len(rows) > len(known)) if rows or missing else '**終わり**',
                         first(rows, x.steps), '、'.join(f'`{name}`：{said[:60]}' if line else f'{name}：{said[:60]}' for state, _, (name, line), _, _, said, _ in x.rows if state == ENOUGH),
                         '、'.join(missing)])
    return table(['モデル', '段', '枚数', 'いま ms', '下限の何倍', '終わったとき ms', '残り', f'縮む見込みの大きい{most}つ（多くて1ステップの何 %、その下限の何倍、状態）', 'やめた（理由）', '足りない測定'],
                 body, left=(0, 1, 2, 6, 7, 8, 9))
