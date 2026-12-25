"""One page about all models: how long a step takes on one, two and four cards, what the GDDR and the RAM of the host allow at best, where the rest of
the time goes, and what to shorten next.

    bin/rapidtt python -m tools.measure.overview <model> build/measure/<name> ...    # keeps what these runs have measured, and makes the page again
    python3 -B -m tools.measure.overview                                       # only the page

The page is docs/optimization/steps.md. What it is made of is beside it in steps/<model>.json: a line for each step and number of cards, always what was
measured last. steps/<model>.md is written by hand: what the team does next, and how much it expects of that. A record can get a "note" by hand, if one
must not read its numbers as they are. It goes with the next measurement. steps/goals.json says how fast the models shall be: steps a second of one
person, and tokens a second of a long text, at first and in the end.
"""
import base64
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np

from . import floors, look, report, waste
from .table import chunk, table
from .waste import BETWEEN, ms

HOME = Path(__file__).resolve().parents[2]/'docs/optimization'
MODELS = {p.stem for p in (HOME.parents[1]/'config/models').glob('*.json')}
WORDS = 'でたらめな単語'
WHAT = dict(PCIe='RAM')             # it is the RAM of the host that decides, not the slot
EXPERT = 3*(1440*1792+1024)         # bytes of an expert of V4.1 in the RAM of the host
TEXTS = dict(english='英語', japanese='日本語', code='コード', tools='道具の記録')              # the real ones of tests/texts.py


# ---- what is kept of a step ------------------------------------------------------------------------------------------------------------
def short(name):
    """A program of several kernels by what they belong to: nn_delta_compute+nn_delta_state+nn_route_root is nn_delta+nn_route."""
    return '+'.join(dict.fromkeys('_'.join(w.split('_')[:2]) for w in name.split('+'))) if '+' in name else name


def source(line):
    """The text of a line of Python without its number, which moves."""
    return line.split('  ', 1)[-1]


def record(kinds, **more):
    """kinds: {(name, line): [how many, us of a step, their gaps, their floors or None, {what decides about the floor: us}, us that they would take less if
    all cards did the same]}."""
    return dict(more, kinds=[[*key, n, *(None if x is None else round(x, 2) for x in rest), max(by, key=by.get, default=''), round(uneven, 2)]
                             for key, (n, *rest, by, uneven) in kinds.items()])


def of_step(found):
    """found: report.Found, what tools/measure knows of a step. The slowest card decides how long a program takes. The others wait for it in the next one
    that goes over the links, and there the last one to come waits for nobody: that program takes as long as on the quickest card."""
    t, kinds, total = found.timed, defaultdict(lambda: [0, 0., 0., 0. if found.looked else None, defaultdict(float), 0.]), defaultdict(float)
    for i, p in enumerate(t['programs']):
        k = kinds[short(p['name']), source(p['line'])]
        k[0] += 1
        if BETWEEN.search(p['name']):
            k[1] += min(p['time'])
        else:
            k[1], k[5] = k[1]+max(p['time']), k[5]+max(p['time'])-np.mean(p['time'])
        if i < len(t['programs'])-1:
            k[2] += np.mean(p['gap'])
        if found.looked:
            # The step waits for the card that has the most to do. Any program takes 0.7 us to be launched: that is no floor of what it does.
            cards = range(len(found.looked['moved'][0]['cards']))
            least = max((look.least(t, found.counted, found.looked['moved'], i, c) for c in cards), key=lambda f: max(f.values()))
            us, what = max(((us, what) for what, us in least.items() if what != 'launch'), default=(0., ''))
            k[3], k[4][what] = k[3]+us, k[4][what]+us
            for what in 'GDDR', 'PCIe', *(('FPU', 'SFPU') if found.counted else ()):
                total[WHAT.get(what, what)] += least.get(what, 0.)
    return record(kinds, name=re.sub(r'\b\d+ cards?,? ?', '', t['name']), on=f'{t["cards"]}枚', cards=t['cards'], us=t['wall'], host=float(np.mean(t['programs'][-1]['gap'])),
                  mhz=round(min(t['alone'])), card=round(max(w or 0 for w in t.get('card') or [0])), floors={k: round(us, 2) for k, us in total.items() if us or k not in ('FPU', 'SFPU')},
                  **(dict(even=True) if t.get('ports') and all(t['ports']) else {}))


def of_v41(t):
    """t: what tests/v41_measure.py has written down of a step of DeepSeek V4.1, whose cards run different programs: here the one that works longest,
    not counting the programs that wait for what another card sends."""
    if t['shape'] is None:                                  # a chunk of a long text
        card, far = max(t['cards'], key=lambda c: sum(us for name, _, _, us, _ in c['kinds'] if 'recv' not in name)), max(c.get('cold', 0) for c in t['cards'])
        return record({(short(name), source(line)): [n, us, gap, None, {}, 0.] for name, line, n, us, gap in card['kinds']},
                      name=f'{t["precision"]}, {t["name"]}', on=t['layout'], cards=int(np.prod([int(n) for n in t['layout'].split('x')])),
                      us=1e3*min(t['wall'], t['heard']),                        # in a server the first one, without a listener, can have waited for others
                      host=card['waits'], floors=dict(RAM=far*EXPERT/floors.RAM) if far*EXPERT/floors.RAM > 50*t['wall'] else {})
    card = max(t['cards'], key=lambda c: sum(us for (name, *_), us in zip(c['programs'], c['time_mean']) if 'recv' not in name))
    kinds, host = defaultdict(lambda: [0, 0., 0., None, defaultdict(float), 0.]), 0.
    # us to read one of the three matrices of all experts that a layer has chosen: those that live on the card, and those from the RAM of the host
    matrix = {what: np.mean(card[where], 0)*EXPERT/3/rate for what, where, rate in (('GDDR', 'near', floors.GDDR), ('PCIe', 'far', floors.RAM))}
    for (name, _, place, *_, layer, _, line, _, _), us, gap in zip(card['programs'], card['time_mean'], card['gap_mean']):
        k = kinds[short(name), source(line)]
        k[0], k[1] = k[0]+1, k[1]+us
        if name.startswith('expert_products') and (many := {'Gate and Up': 2, 'Down': 1}.get(name.split(', ')[-1])):
            least, what = max((many*x[layer], what) for what, x in matrix.items())
            k[3], k[4][what] = (k[3] or 0.)+least, k[4][what]+least
        if place:
            k[2] += gap
        else:                                               # it begins a list, which the host has to send
            host += gap
    for who, (us, gap, before) in card['others'].items():
        kinds[who, ''], host = [1, us, gap, None, {}, 0.], host+before
    rows, across = t['shape'][0], [int(n) for n in t['layout'].split('x')]
    ram = max(np.sum(c['far'], 1).mean() for c in t['cards'])*EXPERT/floors.RAM             # us for the experts that the busier card gets from there
    return record(kinds, name=f'{t["precision"]}, {t["name"]}, {rows} row{"s"*(rows > 1)}', on=t['layout'], cards=int(np.prod(across)), us=1e3*t['wall'], host=host,
                  floors=dict(RAM=ram) if ram > 50*t['wall'] else {})         # 5 % of the step: next to nothing is no floor of it


def told(job):
    """{host: [what tests/v41_measure.py has written down of its cards]}. A test has a log for every host, and a server one for both."""
    found = defaultdict(list)
    for log in (*sorted(job.glob('unit*.log')), *job.glob('serve.trace')):
        for line in log.read_text(errors='replace').splitlines():
            line = re.match(r'(\[rank\d\] )?MEASURED (\S+)$', line)
            if line and 'layout' in (t := json.loads(zlib.decompress(base64.b85decode(line[2])))):
                found[line[1] or log.name].append(t)
    return found


def steps(job):
    """All that a job has measured, as records. Of a chunk that was heard several times the quickest one: between its layers nobody else had steps."""
    state = json.loads((job/'state.json').read_text()) if (job/'state.json').exists() else {}
    at = max(state.get('timestamps', {}).values(), default=job.stat().st_mtime*1e9)
    about = dict(date=f'{datetime.fromtimestamp(at/1e9):%Y-%m-%d %H:%M}', job=job.name, commit=(state.get('tree') or {}).get('commit', ''))
    found = defaultdict(dict)
    for host in told(job).values():
        times = Counter()
        for t in host:
            key = t['name'], *(t['shape'] or ())
            whole = found[key].setdefault(times[key], dict(t, cards=[], ports=[]))
            whole['cards'] += t['cards']
            whole['ports'] += t.get('ports', [False])
            times[key] += 1
    quickest = [min(same.values(), key=lambda t: t['heard']) for same in found.values()]
    return ([dict(of_v41(t), **(dict(even=True) if all(t['ports']) else {}), **about) for t in quickest]
            or [dict(of_step(found), **about) for found in report.load(job).values()])


def keep(model, jobs, home=HOME):
    path = home/f'steps/{model}.json'
    kept = {(r['name'], r['on']): r for r in read(path)}
    for new in sorted((r for job in jobs for r in steps(Path(job))), key=lambda r: r['date']):
        new['name'] = new['name'].removeprefix(f'{model}, ')
        of, _, name = new['name'].partition(': ')
        if of in MODELS:                                    # a job with the steps of several models
            if of != model:
                continue
            new['name'] = name
        old = kept.get((new['name'], new['on']))
        if old and old['date'] > new['date']:
            continue
        if old and (less := old['floors'].keys()-new['floors'].keys()):         # what the programs move and compute is as before, if nobody has looked now
            before = waste.same(new['kinds'], old['kinds'])
            for k in new['kinds']:
                *_, us, by, _ = before.get((k[0], k[1]), (None, '', 0))
                if us is not None and (not new['floors'] or by in less and (k[5] or 0) < us < k[3]):
                    k[5:7] = us, by
            new['floors'] |= {what: old['floors'][what] for what in less}
        kept[new['name'], new['on']] = new
        print(f'{model}: {new["name"]}, {new["on"]}: {new["us"]/1e3:.2f} ms'+(f', it was {old["us"]/1e3:.2f}' if old else ''))
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = home/f'steps/{model}.md'
    if todo := [line for x in waste.left(list(borrowed(kept).values()), plan.read_text() if plan.exists() else '') for line in x.paste()]:
        print(f'Nobody says in {plan} what becomes of these (docs/measure.md):', *todo, sep='\n')
    path.write_text('[\n'+',\n'.join(json.dumps(r, ensure_ascii=False) for r in kept.values())+'\n]\n')


def read(path):
    return json.loads(path.read_text()) if path.exists() else []


# ---- the page ----------------------------------------------------------------------------------------------------------------------------
def floor(r):
    """us that a step takes at least: a card reads its GDDR and the RAM of the host at the same time."""
    return max(r['floors'].values(), default=None)


def mark(r):
    """What the page puts behind a time that must not be read as it is."""
    return '※'*('note' in r)+'†'*(not r.get('even'))


def borrowed(some):
    """some: {(name, on): record}. For those without floors the ones of the same step on another number of cards: the cards share what is to be read,
    but for programs that take as long on more of them. The same for the clocks of the FPU and the SFPU, which nobody counts on two hosts. lent: which floors
    these are. Before that the ones of another step on the same cards, see elsewhere()."""
    some = elsewhere(some)

    def nearest(key, r, what=''):
        return min((o for (name, _), o in some.items() if waste.equal(name, key[0]) and o['cards'] != r['cards'] and (what in o['floors'] if what else o['floors'])),
                   key=lambda o: abs(np.log(o['cards']/r['cards'])), default=None)
    out = dict(some)
    for key, r in some.items():
        if r['floors']:
            lent = {what: o['floors'][what]*o['cards']/r['cards'] for what in ('FPU', 'SFPU') if what not in r['floors'] and (o := nearest(key, r, what))}
            out[key] = dict(r, floors={**r['floors'], **lent}, lent=[*r['lent'], *lent])
        elif other := nearest(key, r):
            part, there = other['cards']/r['cards'], waste.same(r['kinds'], other['kinds'])

            def share(k):
                *_, us, _, least, by, _ = there.get((k[0], k[1]), (0, 0, None, '', 0))
                return least and least*(part if abs(np.log(k[3]/us)) > abs(np.log(part))/2 else 1), by
            out[key] = dict(r, floors={k: part*v for k, v in other['floors'].items()}, lent=list(other['floors']),
                            kinds=[k if k[5] is not None else [*k[:5], *share(k), k[7]] for k in r['kinds']])
    return out


def elsewhere(some):
    """A program whose floor nobody has measured gets that of the same one in another step on these cards, if it takes as long there: a matrix is read as a
    whole for one row and for eight, and a chunk multiplies its rows by it wherever it is in the text. Chunks also have at least as much to compute as the
    ones that are further ahead."""
    out = {}
    for key, r in some.items():
        those = [o for (_, on), o in some.items() if on == key[1] and o is not r and o['floors']]
        there, new = [waste.same(r['kinds'], o['kinds']) for o in those], [what for what in waste.UNITS if what not in r['floors']]

        def known(k):
            """The largest floor of those that do the same, and what decides about it: nobody has counted all of the work of each. If the one of this program is
            known, but not what it computes: only what computes, and only if that takes more."""
            same = [o for kinds in there if (o := kinds.get((k[0], k[1]))) and o[2] == k[2] and abs(o[3]-k[3]) < .2*k[3] and o[5] is not None
                    and (k[5] is None or new and o[6] in waste.UNITS and o[5] > k[5])]
            return max(same, key=lambda o: o[5])[5:7] if same else k[5:7]
        floors_, c = dict(r['floors']), chunk(r['name'])
        for what in new if c and floors_ else ():
            ahead = [o['floors'][what] for o in those if what in o['floors'] and (d := chunk(o['name'])) and d.rows == c.rows and d.before < c.before]
            floors_ |= {what: max(ahead)} if ahead else {}
        out[key] = dict(r, kinds=[[*k[:5], *known(k), k[7]] for k in r['kinds']], floors=floors_, lent=[what for what in floors_ if what not in r['floors']])
    return out


def lent(r, what=None):
    """A star for the floor of a step, or for this one of them, if it is from another number of cards."""
    return '*'*((what or max(r['floors'], key=r['floors'].get, default='')) in r.get('lent', ()))


def summary(some, names, ons):
    rows = []
    for name in names:
        row, first = [name], next(some[name, on] for on in ons if (name, on) in some)
        for on in ons:
            r = some.get((name, on))
            text = f'**{ms(r["us"])}**{mark(r)}' if r else ''
            if r and floor(r):
                text += f'（下限 {ms(floor(r))}{lent(r)}、{r["us"]/floor(r):.2f}倍）'
            if r and r['cards'] > first['cards']:
                text += f' {first["us"]/r["us"]:.2f}倍速'
            row.append(text)
        rows.append(row)
    return '\n\n'.join([table(['ms', *ons], rows, left=range(len(ons)+1)), *notes(some.values())])


def notes(some):
    same = defaultdict(list)
    for r in some:
        if 'note' in r:
            same[r['on'], r['note']].append(r['name'])
    return [f'※ {"、".join(names)}、{on}：{note}' for (on, note), names in same.items()]


def first(records, goals):
    """The page begins with what counts: a step of one person, of several and of one with drafts, and a chunk of a long text."""
    steps_, chunks = [], []
    for model, some in records.items():
        goal, some = goals.get(model, {}), list(borrowed({(r['name'], r['on']): r for r in some}).values())
        for (_, on, what), found in waste.stages(some, whole=True).items():
            if what == waste.GENERATE:
                line = 1e6/goal['steps'][on] if on in goal.get('steps', {}) else None
                for label, r in found.items():
                    steps_.append([model, r['name'].split(', ')[0], on, label, f'**{ms(r["us"])}**'+mark(r), ms(floor(r))+lent(r),
                                   *([ms(line)+'○'*bool(r['us'] <= line)] if line and label == '1人×1行' else [''])])
        groups, most = readings(some), defaultdict(int)
        for _, on, _, _, rows in groups:
            most[on] = max(most[on], rows)
        for (_, on, precision, before, rows), group in groups.items():
            (r, *others), of = [r for r in group if chunk(r['name']).text != 'words'] or group, {chunk(r['name']).text: 1e6*rows/r['us'] for r in group}
            text, speed, least = chunk(r['name']).text, 1e6*rows/r['us'], floor(r)
            place = chunk(r['name']).place
            near = {chunk(s['name']).text: 1e6*rows/s['us'] for (*key, at, n), those in groups.items() for s in those
                    if key == [r['cards'], on, precision] and n == rows and chunk(s['name']).place == 16384}
            near = near.get(text) or min((v for t, v in near.items() if t != 'words'), default=0)
            chunks.append([model, precision, on, f'{before:,}', f'{rows:,}', TEXTS.get(text, WORDS if text else ''), f'{r["us"]/1e3:.1f}'+mark(r), f'**{speed:,.0f}**',
                           '、'.join(f'{TEXTS[t]} {of[t]:,.0f}' for t in (chunk(o['name']).text for o in others)), f'{of["words"]:,.0f}' if 'words' in of else '',
                           *(f'{r["floors"][k]/1e3:.1f}{lent(r, k)}' if r['floors'].get(k) else '' for k in ('GDDR', 'FPU', 'SFPU', 'RAM')),
                           f'{r["us"]/least:.2f}' if least else '', f'{r["mhz"]:,}' if 'mhz' in r else '', r.get('card') or '',
                           *([f'{g:,}'+'○'*(speed >= g) for g in goal.get('chunks', {}).get(on, ())[:2] if rows > .9*most[on]] or ['', '']),
                           f'{100*speed/near:.0f} %' if near and place > 16384 else ''])
    out = ['## まとめ：生成（1ステップ）',
           table(['モデル', '精度', '枚数', 'ステップ', 'いま ms', '下限 ms', '線 ms'], steps_, left=(0, 1, 2, 3))]
    head = ['モデル', '精度', '枚数', '位置', '行', '文章', '1チャンク ms', 'トークン/秒', 'ほかの文章では', f'{WORDS}では', '下限：GDDR ms', 'FPU ms', 'SFPU ms', 'RAM ms', '下限の何倍', 'MHz', 'W',
            '線', '目標', '1.6万の位置との比']
    full = [i for i in range(len(head)) if any(row[i] for row in chunks)]
    out += ['## まとめ：長い入力の読み込み（1チャンク）',
            table([head[i] for i in full], [[row[i] for i in full] for row in chunks], left=[k for k, i in enumerate(full) if i in (0, 1, 2, 5, 8)]) if chunks else 'まだない。',
            '位置は、そのチャンクの前にあるトークンの数。線と目標は、1.6万トークンの文章を1人で読むときのトークン/秒。13万の位置では、1.6万の位置の70 %以上が線。'
            f'Expertのあるモデルは、文章によって速さが違う（Expertが偏って選ばれるほど遅い）。本物の文章4種（{"、".join(TEXTS.values())}。tests/texts.py）のうち、'
            f'いちばん遅いものを線と比べる。{WORDS}は、偏りの最悪の例。'
            'FPUとSFPUの下限は、測ったときの周波数で、全コアが休まず動いたときの時間。1台のカードで `--passes time,counters,lines` を流すと出る。'
            'MHzは、いちばん遅いカードの、聞いていないときの周波数。Wは、いちばん多いカードの、カード全体の電力（12/24の1時より前の記録にはない）。']
    return out


def readings(records):
    """{(cards, on, precision, before, rows): the records of this chunk, the slowest first}: the newest one for each text, and those that do not say which text
    it was only if there is no other."""
    out = defaultdict(list)
    for r in sorted((r for r in waste.latest(records) if chunk(r['name'])), key=lambda r: -r['us']):
        rows, before, _ = chunk(r['name'])
        out[r['cards'], r['on'], r['name'].split(', a chunk')[0], before, rows].append(r)
    return {k: [r for r in v if chunk(r['name']).text] or v[:1] for k, v in sorted(out.items())}


def page(records, plans, goals={}):
    lent_ = {model: list(borrowed({(r['name'], r['on']): r for r in some}).values()) for model, some in records.items()}
    left, whole = {m: waste.left(some, plans.get(m)) for m, some in lent_.items()}, {m: waste.whole(some) for m, some in lent_.items()}
    parts = []
    for model, some in records.items():
        some = borrowed({(r['name'], r['on']): r for r in some})
        names = list(dict.fromkeys(name for name, _ in some))
        ons = [on for _, on in sorted({(r['cards'], r['on']) for r in some.values()})]
        parts += [f'## {model}', summary(some, names, ons), *(x for l in left[model] for x in (f'### {l.on}、{l.what}', l.table())),
                  '### 計画', plans.get(model) or f'まだない（`steps/{model}.md` に書く）。',
                  '記録：'+'、'.join(dict.fromkeys(f'{r["on"]} {r["date"]} `{r["job"].split("-", 1)[-1]}`' for r in some.values()))]
    return '\n\n'.join([
        '# 1ステップの時間：モデルと枚数ごと',
        '[tools/measure/overview.py](../../tools/measure/overview.py) が、各チームのジョブの記録から作る。手で直さない。'
        '新しい記録を足す：`bin/rapidtt python -m tools.measure.overview <モデル> build/measure/<名前>`。'
        '「計画」の欄だけは、`steps/<モデル>.md` に手で書く。合格の線は `steps/goals.json` にある。測り方は [measure.md](../measure.md)。',
        '## まとめ：残っている無駄',
        f'**どの行も「終わり」になるまでやる。** 数えるのは、理想の時間の{waste.RATIO}倍を超えていて、縮めば1ステップ（1チャンク）が{100*waste.WORTH:.0f} %以上短くなりうる所：'
        'プログラムの種類、プログラムの間のすきま、カードがホストを待つ時間。理想の時間は、下限（下の「読み方」）を、全カードで均等に分けたもの。'
        'だから、どのカードも同じ計算をしているプログラムも、遅いカードをほかのカードが待つプログラムも、ここに出る。'
        '「終わったとき」は、残りを全部、理想の1.3倍まで縮めたときの時間。%は、1ステップの中の割合（下書きのプログラムは、下書きと、それを確かめるステップを合わせた中の割合）。'
        '**手つかず**は、`steps/<モデル>.md` の計画に書いていないもの（書き方は [measure.md](../measure.md) の「残っている無駄」）。'
        '下限がない所は、無駄かどうか分からない：先に下限を測る。',
        waste.summary({m: left[m]+whole[m] for m in left}, goals), *first(records, goals),
        '## 読み方',
        '- **線**は、いまの合格の線（1人のとき。生成は投機なし）。○ は届いたもの。線は通過点で、終わりは、上の表の残りがなくなったとき。\n'
        '- **下限**：プログラムが実際に動かしたバイト数を、カードの全力（GDDR '
        f'{floors.GDDR/1e3:.0f}、ホストRAM {floors.RAM/1e3:.1f} GB/s）で割った時間。1ステップでは、GDDRとRAMの長いほう（同時に読める）。'
        'プログラムごとの下限には、カードの間のリンクと、1台で測ったときはFPU・SFPUも入る。* は、ほかの枚数での値を枚数で割ったものか、同じ枚数の、文章の前のほうのチャンクでの値。'
        'プログラムの下限がなければ、ほかの段で同じだけ時間のかかる（差が2割以内の）同じプログラムのものを使う。'
        'それもない所は、まだ測っていない（`bin/rapidtt python -m tools.measure --passes time,lines` で取れる。FPUの分は、1台で `counters` も）。'
        'V4.1は、ホストRAMの分と、Expertのプログラムが読む行列の分（選ばれたExpertの数からの計算）だけ。\n'
        '- **時間**は、いちばん遅いカードのもの。カードの間の演算は、いちばん短いカードのもの（長いカードは、ほかを待っている）。\n'
        '- **†**：GDDRの口（1つのバンクに3つ）が同じ順番で使われていたことを、確かめていない記録。前にカードを使った人の先読みの設定が残っていると、GDDRを読むプログラムが約10 %遅くなる'
        '。いまの道具は、測るときに確かめる。', *parts])+'\n'


def main(model=None, *jobs, home=HOME):
    if model:
        keep(model, jobs, home)
    records = {p.stem: read(p) for p in sorted((home/'steps').glob('*.json'))}
    goals = records.pop('goals', {})
    plans = {p.stem: p.read_text().strip() for p in (home/'steps').glob('*.md')}
    (home/'steps.md').write_text(page(records, plans, goals))


if __name__ == '__main__':
    main(*sys.argv[1:])
