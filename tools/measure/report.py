"""What all passes have found about a step or a program, on one page. runs.py calls it behind the passes. With two runs, one before a change and one
after it, it shows what has become of every step that both have measured:

    bin/rapidtt python -m tools.measure.report build/measure/<name> [build/measure/<the one after the change>]

A run that has only taken the times will do, too. On two hosts each has written down its own cards, in tttools/r0 and r1. Here they come together.
"""
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import zlib

import numpy as np

from . import look, profile
from .floors import CLOCK, floor
from .table import alike, books, gaps, hosts, order, table, title, us

WAITS = dict(nothing='no instruction is there', no_data='... it waits for SrcA or SrcB', no_work='... the queue is empty', stuck='one is there and cannot start',
             scoreboard='... for a result that is still in work', d2s='... for DST or a source register', dest_port='... for the port of DST',
             idle='it starts, and is no work for the FPU', fpu='the FPU works')
BESIDE = dict(sfpu='the SFPU works', unpacker_a='the unpacker works on SrcA', unpacker_b='the unpacker works on SrcB', packer='the packer works',
              unpack_stalled='the unpack thread is stalled', math_waits_for_pack='the math thread waits for a semaphore',
              pack_waits_for_math='the pack thread waits for math')
DISTURBED = 1.2                     # times as long with the counters: an operation between cards, which wait for each other, took 2.1 times as long
AROUND = 243                        # clocks from the dispatcher to the first core and from the last one to it: a program that waits takes it 14,391, and the cores 14,148


class Found:
    """timed: a Step (__init__.py) as the pass `time` has written it. counted, looked: what the others have found, or None."""
    def __init__(self, timed, counted=None, looked=None):
        self.timed, self.counted, self.looked = timed, counted, looked

    def time(self, i):
        return np.mean(self.timed['programs'][i]['time'])

    def moved(self, i):
        """The traffic of program i on the first card of this host. An operation of TT-NN can send several programs at once: then that of all of them
        for the first, and None for the others."""
        return next((m['cards'][0] for m in self.looked['moved'] if m['first'] == i), None) if self.looked else None

    def together(self, i):
        """The programs of the operation that has sent program i."""
        return next((range(m['first'], m['first']+m['programs']) for m in self.looked['moved'] if m['first'] <= i < m['first']+m['programs']), range(i, i+1))

    def math(self, i):
        return self.counted['programs'][i][0].get('math') if self.counted else None

    def floors(self, i):
        """us of each thing that program i did, at the full speed of a card."""
        return look.least(self.timed, self.counted, self.looked and self.looked['moved'], i)

    def columns(self, same):
        """For the table of the programs. same: the numbers of those of a line."""
        out = {}
        time = np.mean([self.time(i) for i in same])
        if self.counted or self.looked:
            least = [self.floors(i) for i in same]
            whole = np.mean([max(f.values()) for f in least])
            out.update({'floor': us(whole), 'by': max(least[0], key=least[0].get), 'x floor': f'{time/whole:.2f}'})
        if self.looked:
            moved = [m for m in map(self.moved, same) if m]
            whole = sum(self.time(k) for i in same for k in self.together(i))
            for head, rate, each in (('MB', 'GB/s', lambda m: m['read']+m['wrote']), ('link kB', 'GB/s of it', lambda m: sum(m['links'])))[:1+(self.timed['edges'] > 0)]:
                byte, small = sum(map(each, moved)), 1e3 if head == 'link kB' else 1e6
                out.update({head: f'{byte/len(same)/small:.2f}', rate: f'{byte/whole/1e3:.0f}'} if moved else {head: '', rate: ''})
        if self.counted:
            out['cores'] = self.counted['programs'][same[0]][0]['cores']
            math = [m['split'] for m in map(self.math, same) if m]
            for head, key in ('FPU', 'fpu'), ('stuck', 'stuck'), ('no data', 'no_data'), ('no work', 'no_work'), ('SFPU', 'sfpu'):
                out[head] = f'{100*np.mean([m[key] for m in math]):.0f}' if math else ''
        return out


def ledger(found):
    """Where the time of a step goes, the largest loss first. A program loses what it takes longer than its floor."""
    t = found.timed
    programs, wall, rows, floors = t['programs'], t['heard'], [], 0.
    for first, length, times in alike(programs):
        for i in range(first, first+length):
            same = range(i, i+length*times, length)
            time, least = np.mean([found.time(k) for k in same]), [found.floors(k) for k in same]
            whole = np.mean([max(f.values()) for f in least])
            floors += times*whole
            rows.append((times*(time-whole), i+1, times, us(time), us(whole), max(least[0], key=least[0].get), programs[i]['name'], programs[i]['line']))
    gaps = [np.mean(p['gap']) for p in programs]
    rows += [(sum(gaps[:-1]), *['']*5, 'gaps between the programs', ''), (gaps[-1], *['']*5, 'from the last one to the next step', '')]
    rows.sort(key=lambda r: -r[0])
    lost = sum(r[0] for r in rows)
    small = [r for r in rows if r[0] < .002*wall]
    if len(small) > 1:
        rows = [r for r in rows if r[0] >= .002*wall]+[(sum(r[0] for r in small), *['']*5, f'{len(small)} others', '')]
    rows += [(wall-lost-floors, *['']*5, 'not explained', ''), (floors, *['']*5, 'the floors of all programs', ''), (wall, *['']*5, 'a step', ''),
             (t['wall'], *['']*5, 'a step while nobody listens', '')]
    text = table(['lost, us a step', '%', '#', 'x', 'us', 'floor', 'by', 'program', 'line'],
                 [[us(r[0]), f'{100*r[0]/wall:.1f}', *r[1:]] for r in rows], left=(6, 7, 8))
    return text if found.counted else text+'\n\nNobody has counted what the FPU and the SFPU did. The floors are those of the traffic.'


def program(found, i):
    """All about program i of a step."""
    p, counted = found.timed['programs'][i], found.counted['programs'][i][0] if found.counted else None
    moved, looked = found.moved(i), next((x for x in found.looked['looked'] if x['program'] == i), None) if found.looked else None
    time, floors = found.time(i), found.floors(i)
    needs, rate = found.timed.get('needs') or {}, found.counted['mhz'][0] if found.counted else CLOCK
    out = [f'#### {i+1}. {p["name"]}   {p["line"]}']
    text = f'{us(time)} us, {p["clocks"][0]:,.0f} clocks, {time/max(floors.values()):.2f} times the floor ({each(floors)} us).'
    if needs and len(found.timed['programs']) == 1:
        text += f' What the caller says that it needs: {each(floor(**needs, slot=found.timed["slots"][0], clock=found.timed["mhz"][0]))} us.'
    if counted:
        clocks = counted['clocks']+AROUND
        # What computes takes as many clocks with any clock, and what waits for the GDDR as many us.
        times = clocks/rate/time if max(floors, key=floors.get) in ('GDDR', 'link', 'PCIe') else clocks/p['clocks'][0]
        if time > 5 or times > DISTURBED:                   # AROUND is too rough for shorter ones
            text += f' With the counters it takes {us(clocks/rate)} us, {clocks:,.0f} clocks ({100*(times-1):+.1f} %).'
        if times > DISTURBED:
            text += ' That is another program: trust neither the times of its processors nor the shares of the math thread.'
    out.append(text)
    out.append(processors(counted and counted['riscs'], looked and looked['lines'], rate))
    if counted:
        out.append(f'{counted["cores"]} of 110 cores have kernels, on average for {100*counted["busy"]:.0f} % of the program. The slowest is {tuple(counted["slow"])}, '
                   f'the middle one {tuple(counted["middle"])} (places on the chip).')
        if m := counted.get('math'):
            rows = [[text, f'{100*m["split"][k]:.1f}', f'{100*m["slow"][k]:.1f}'] for k, text in (*WAITS.items(), *BESIDE.items())]
            rows.append(['requests to L1 that had to wait, of the worst port', f'{100*m["split"]["l1_refused"]:.1f}', f'{100*m["slow"]["l1_refused"]:.1f}'])
            out.append(table([f'the math thread, % of its {us(m["clocks"]/rate)} us', f'{m["cores"]} cores', 'slowest'], rows, left=(0,)))
            out.append(f'FPU: {m["fpu"]:,.0f} clocks on all cores, {m["most"]:,.0f} on the busiest one. SFPU: {m["sfpu"]:,.0f}.')
    if found.looked:
        mates = found.together(i)
        if len(mates) > 1:
            out.append(f'One operation sends the programs {mates[0]+1} to {mates[-1]+1}. '+('Together:' if moved else f'What they move is with number {mates[0]+1}.'))
        if moved:
            out.append(traffic(moved, sum(map(found.time, mates))))
    if looked and looked['state'] and any(seen['kernel'] for seen in looked['lines'].get('trisc1', {}).values()):
        out.append(states(looked['state']))
    return '\n\n'.join(filter(None, out))


def each(floors):
    return ', '.join(f'{k} {us(v)}' for k, v in sorted(floors.items(), key=lambda x: -x[1]) if v >= .005)


def processors(times, lines, rate=CLOCK):
    """How long the processors of the cores run, and below each of them the lines of its kernel where it is meanwhile. Either can be missing. rate: clocks
    in a us while the times were taken."""
    head = ['', *(['cores', 'us, middle', 'us, slowest'] if times else []), *(['%, middle', '%, slowest', 'line of the kernel', 'in'] if lines else [])]
    rows = []
    for risc in profile.RISCS:
        own = [risc] if not times else [risc, times[risc]['cores'], us(times[risc]['middle']/rate), us(times[risc]['slow']/rate)] if risc in times else None
        seen = {who: s for who, s in (lines or {}).get(risc.lower().replace('_', ''), {}).items() if s['kernel']}
        share, functions = defaultdict(Counter), defaultdict(Counter)
        for who, s in seen.items():
            for function, at, n in s['lines']:
                share[at][who] += 100*n/s['kernel']
                functions[at][function.split('<')[0]] += n
        there = [at for at in sorted(share, key=lambda at: -max(share[at].values())) if max(share[at].values()) >= 5][:5]
        if not own or not times and not there:
            continue
        for at in there or ['']:
            shares = [f'{share[at][who]:.0f}' if at and who in seen else '' for who in ('middle', 'slow')]
            rows.append(own+[*shares, at, ', '.join(f for f, _ in functions[at].most_common(3))] if lines else own)
            own = ['']*len(own)
    return table(head, rows, left=(0, len(head)-2, len(head)-1) if lines else (0,)) if rows else ''


def traffic(moved, time):
    """moved: of look.traffic()."""
    banks, nocs, read = np.array(moved['banks'])/1e6, np.array(moved['nocs'])/1e6, np.array(moved['cores_read'])/1e3
    links, byte = np.array(moved['links']), moved['read']+moved['wrote']
    text = [f'GDDR: read {moved["read"]/1e6:.2f} MB, written {moved["wrote"]/1e6:.2f} MB, {byte/time/1e3:.0f} GB/s over the whole program. '
            f'A bank read {banks.min():.2f} to {banks.max():.2f} MB, NoC 0 and 1 {nocs[0]:.2f} and {nocs[1]:.2f} MB, '
            f'a request {moved["read"]/max(1, moved["requests"]):.0f} bytes. '
            f'A core read {np.median(read):.1f} kB, at most {read.max():.1f}. Of all that {moved["l1"]/1e6:.2f} MB were in the L1 of other cores. '
            f'{moved["silent"]} cores did nothing on the NoC, {moved["only_read"]} only read.']
    if links.sum() > 1e3:
        text.append(f'Links: {links.sum()/1e3:,.1f} kB to other cards, {links.sum()/time/1e3:.1f} GB/s over the whole program, by {(links > 1e3).sum()} Ethernet cores.')
    if moved['host']:
        text.append(f'RAM of the host: read {moved["host"]/1e6:.2f} MB, {moved["host"]/time/1e3:.1f} GB/s over the whole program.')
    return '\n\n'.join(text)


def states(seen):
    """What the debug bus of the middle core showed while no math instruction was there."""
    names = 'math', 'a', 'b', 'a_room', 'b_room', 'unpack_empty', 'unpacking'
    bits, n = np.array([s for s, _ in seen]), np.array([n for _, n in seen])
    at = {k: bits[:, i] for i, k in enumerate(names)}
    without = at['math'] == 0
    share = lambda x: 100*n[without & (x > 0)].sum()/max(1, n[without].sum())
    phases = sorted({int(p) for p in bits[at['math'] == 1, -1]})
    return (f'The debug bus of the middle core, {n.sum()} looks: no math instruction in {100*n[without].sum()/n.sum():.0f} %. '
            f'Then SrcA is empty in {share(1-at["a"]):.0f} %, SrcB in {share(1-at["b"]):.0f} %; the unpack thread has nothing to do in '
            f'{share(at["unpack_empty"]):.0f} %, the unpacker works in {share(at["unpacking"]):.0f} %, and SrcA and SrcB have room in '
            f'{share(at["a_room"]):.0f} and {share(at["b_room"]):.0f} %. Phases of the fidelity while there is one: {phases}.')


def page(found):
    t = found.timed
    parts = [title(t), *filter(None, (books(t), gaps(t), hosts(t)))]
    if found.counted or found.looked:
        parts.append(ledger(found))
    chosen = [x['program'] for x in found.looked['looked']] if found.looked else range(len(t['programs'])) if found.counted and len(t['programs']) <= 8 else []
    return '\n\n'.join([*parts, order(t, found.columns), *(program(found, i) for i in chosen)])


def kinds(found):
    """Of every kind of program {(name, line of Python): [how many, us a step, their gaps, floors, MB of the GDDR, share of the FPU]}."""
    out = defaultdict(lambda: np.zeros(6))
    for i, p in enumerate(found.timed['programs']):
        moved, math = found.moved(i), found.math(i)
        text = p['line'].split('  ', 1)[-1]                 # the numbers of the lines move with the source
        out[p['name'], text] += (1, found.time(i), np.mean(p['gap']), max(found.floors(i).values()), (moved['read']+moved['wrote'])/1e6 if moved else 0,
                                 math['split']['fpu'] if math else 0)
    return out


def compare(before, after):
    """The same step before a change and after it."""
    a, b, walls = kinds(before), kinds(after), [before.timed['heard'], after.timed['heard']]
    alone, mhz = ([x.timed[k] for x in (before, after)] for k in ('wall', 'mhz'))
    none = np.zeros(6)

    def both(x, y, form=us):
        return form(x) if form(x) == form(y) else f'{form(x)} -> {form(y)}'
    rows = []
    for key in sorted({*a, *b}, key=lambda k: -abs(b.get(k, none)[1]-a.get(k, none)[1])):
        x, y = a.get(key, none), b.get(key, none)
        rows.append([us(y[1]-x[1]), both(x[1], y[1]), both(x[0], y[0], lambda n: f'{n:.0f}'), both(x[3], y[3]), both(x[4], y[4], lambda n: f'{n:.2f}'),
                     both(100*x[5]/max(1, x[0]), 100*y[5]/max(1, y[0]), lambda n: f'{n:.0f}'), *key])
    gaps = [sum(v[2] for v in k.values()) for k in (a, b)]
    rest = [w-g-sum(v[1] for v in k.values()) for w, g, k in zip(walls, gaps, (a, b))]
    for what, (x, y) in ('gaps, and from the last one to the next step', gaps), ('not explained', rest), ('a step', walls):
        rows.append([us(y-x), both(x, y), *['']*4, what, ''])
    return '\n\n'.join([f'### {after.timed["name"]}: {us(alone[0])} -> {us(alone[1])} us a step ({100*(alone[1]/alone[0]-1):+.1f} %)',
                        f'While somebody listens, as below: {us(walls[0])} -> {us(walls[1])} us. The clock: {both(*map(np.mean, mhz), lambda f: f"{f:,.0f}")} MHz.',
                        table(['us a step', 'all', 'x', 'floors', 'MB', 'FPU, %', 'program', 'line'], rows, left=(6, 7))])


def part(where):
    """{name: Found} of one host."""
    if where.is_file():
        steps = [json.loads(zlib.decompress(base64.b85decode(line.split()[1]))) for line in where.read_text(errors='replace').splitlines()
                 if line.startswith('MEASURED ')]
        return {t['name']: Found(t) for t in steps}
    look.OUT = where
    steps = [json.loads(p.read_text()) for p in sorted(where.glob('time-*.json'), key=lambda p: int(p.stem.split('-')[1]))]
    return {t['name']: Found(t, look.read('counters', t['name']), look.read('lines', t['name'])) for t in steps}


def together(steps):
    """The same Step from each host as one with all cards."""
    whole = dict(steps[0], programs=[dict(p) for p in steps[0]['programs']])
    for step in steps[1:] if len(whole['mhz']) < whole['cards'] else ():
        if [p['name'] for p in step['programs']] != [p['name'] for p in whole['programs']]:
            raise RuntimeError(f'{whole["name"]}: the hosts ran different programs')
        for k in 'mhz', 'alone', 'watt', 'ampere', 'celsius', 'card', 'held', 'slots', 'hosts', 'ports':
            whole[k] = whole.get(k, [])+step.get(k, [])
        for p, q in zip(whole['programs'], step['programs']):
            p.update({k: p[k]+q[k] for k in ('clocks', 'time', 'gap')})
    whole.update({k: float(np.mean([s[k] for s in steps])) for k in ('wall', 'heard')}, walls=[min(s['walls'][0] for s in steps), max(s['walls'][1] for s in steps)])
    return whole


def load(where):
    """{name: Found}: what a run has left. where: its directory, or what one of its hosts has left, tttools/r0 or unit.log."""
    where = Path(where)
    parts = [[where/'tttools/r0', where/'tttools/r1'], [where/'unit.log', where/'unit1.log'], [where]]
    hosts = next(([found for found in map(part, those) if found] for those in parts if any(p.is_file() or any(p.glob('time-*.json')) for p in those)), [])
    names = list(dict.fromkeys(name for host in hosts for name in host))
    return {name: Found(together([h[name].timed for h in own]), own[0][name].counted, own[0][name].looked) for name in names
            for own in [[h for h in hosts if name in h]]}


def main(where, after=None):
    found = load(where)
    if after:
        now = load(after)
        return print('\n\n\n'.join(compare(found[n], now[n]) for n in now if n in found) or 'The two have no step of the same name.')
    text = '\n\n\n'.join(map(page, found.values()))
    if Path(where).is_dir():
        (Path(where)/'report.md').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main(*sys.argv[1:])
