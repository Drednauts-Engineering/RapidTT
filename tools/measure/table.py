"""Tables of what was measured, as Markdown that can also be read in a terminal."""
from collections import defaultdict
import re
from typing import NamedTuple
import unicodedata

import numpy as np

from .floors import CLOCK
from .programs import fold


HEAT = 2                            # s under load until a card has found its clock (docs/measure.md)


def table(head, rows, left=()):
    """left: the columns of text. The others are numbers."""
    def wide(s):
        return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
    rows = [[str(c).replace('|', '\\|') for c in row] for row in rows]
    size = [max(3, *(wide(r[i]) for r in (head, *rows))) for i in range(len(head))]

    def line(row):
        pad = [' '*(n-wide(c)) for c, n in zip(row, size)]
        return '| '+' | '.join(c+p if i in left else p+c for i, (c, p) in enumerate(zip(row, pad)))+' |'
    rule = '|'+'|'.join('-'*(n+2) if i in left else '-'*(n+1)+':' for i, n in enumerate(size))+'|'
    return '\n'.join([line(head), rule, *map(line, rows)])


def us(x):
    return f'{x:,.0f}' if abs(x) >= 1000 else f'{x:.1f}' if abs(x) >= 100 else f'{x:.2f}'


class Chunk(NamedTuple):
    """A chunk of a long text. In the name of a step: 'standard, a chunk of 1,024 rows of code behind 16,384'."""
    rows: int
    before: int                     # tokens of the text that come before them
    text: str = ''                  # which one of tests/texts.py, if it is known

    @property
    def place(self):
        """before, or the one of 0, 16,384 and 131,072 that it stands for: some engines keep the KV in pieces to which these do not fit."""
        return next((p for p in (0, 16384, 131072) if abs(self.before-p) <= .03*p), self.before)

    def __str__(self):
        return f'a chunk of {self.rows:,} rows{" of "+self.text if self.text else ""} behind {self.before:,}'


def chunk(name):
    """The Chunk that the name of a step tells of, or None."""
    found = re.search(r'a chunk of ([\d,]+) rows(?: of (\w+))?(?: (?:behind|at) ([\d,]+))?', name)
    rows, text, before = found.groups() if found else (None, None, None)
    return found and Chunk(int(rows.replace(',', '')), int((before or '0').replace(',', '')), text or '')


def books(step):
    """Where the time of a step is, by the clock of each card, and what the clock of the host says of the same steps. step: a Step as a dict."""
    cards, programs, whole = range(len(step['mhz'])), step['programs'], step['heard']
    parts = [(f'programs ({len(programs)})', [sum(p['time'][c] for p in programs) for c in cards]),
             ('gaps between them', [sum(p['gap'][c] for p in programs[:-1]) for c in cards]),
             ('from the last one to the next step', [programs[-1]['gap'][c] for c in cards])]
    total = [sum(values[c] for _, values in parts) for c in cards]
    rows = [[what, *map(us, values), f'{100*np.mean(values)/whole:.1f}'] for what, values in parts]
    rows += [['sum', *map(us, total), f'{100*np.mean(total)/whole:.1f}'],
             ['a step by the clock of the host', *[us(whole)]*len(cards), '100.0'],
             ['not explained', *(us(whole-t) for t in total), f'{100*(1-np.mean(total)/whole):.1f}'],
             ['1,000 clocks of a step', *(us(t*f/1e3) for t, f in zip(total, step['mhz'])), ''],
             ['MHz, the mean', *(f'{f:,.0f}' for f in step['mhz']), ''],
             ['W of the whole card at the end', *('' if w is None else f'{w:.0f}' for w in step.get('card') or [None]*len(step['watt'])), ''],
             ['W and A of its cores, and °C', *(f'{w:.0f}, {a:.0f}, {t:.0f}' for w, a, t in zip(step['watt'], step['ampere'], step['celsius'])), '']]
    return table(['us', *(f'card {step["first"]+c}' for c in cards), '%'], rows, left=(0,))


def uneven(step):
    """A sentence if the memory of a card did not serve its ports in equal turns."""
    others = [step['first']+i for i, even in enumerate(step.get('ports', ())) if not even]
    return others and (f'**The memory of card {", ".join(map(str, others))} did not serve its ports in equal turns: what reads the GDDR took about 10 % longer. Somebody has '
                       'started a prefetcher of TT-NN without the weights of nn/ahead.py.**')


def slowed(step):
    """A sentence if the cards had less than their full clock."""
    low, alone = min(step['mhz']), min(step['alone'])
    if chunk(step['name']) and step.get('warm', HEAT) < HEAT:
        return (f'**It had run for only {step["warm"]:.1f} s before this. A card that computes a lot lowers its clock for {HEAT} s (docs/measure.md): measure again '
                'with a larger `warm`.**')
    if min(low, alone) > .98*CLOCK:
        return ''
    held = ', '.join(sorted({who for who in step.get('held') or () if who}))
    return (f'The clock was {low:,.0f} MHz, and {alone:,.0f} while nobody listened, not {CLOCK:,.0f}: a card lowers it while the whole board takes more than 300 W (docs/measure.md). '
            +f'At the end the firmware said that this held it down: {held}. '*bool(held)+
            'What computes takes longer then, with the same clocks. What waits for the GDDR does not.')


def gaps(step, least=.5):
    """The arguments and the kernels of a program come while the one before it runs. So a gap is only seen behind a short program: the others last 0.1 us."""
    each = [np.mean(p['gap']) for p in step['programs'][:-1]]
    seen = [g for g in each if g > least]
    return f'Of the {len(each)} gaps {len(seen)} are longer than {least} us, {us(sum(seen))} us together.' if each else ''


def host(rows):
    """rows: of host.Watch."""
    return table(['cores', 'GB/s from the RAM', 'on the host meanwhile'],
                 [['' if cores is None else f'{cores:.2f}', '' if rate is None else f'{rate:.2f}', who] for cores, rate, who in rows], left=(2,))


def hosts(step):
    """Who worked on each host."""
    return '\n\n'.join(map(host, step.get('hosts', ())))


def alike(programs):
    """[(first, length, times)], see fold()."""
    return fold([(p['name'], p['line']) for p in programs])


def order(step, more=lambda same: {}):
    """The programs one behind the other. Parts that repeat, such as layers, are there once, with means. more(numbers of the same program): further columns."""
    programs, many = step['programs'], len(step['mhz']) > 1
    rows, heads = [], list(more([0]))
    text = len(heads)+(len(step['mhz']) if many else 0)+7

    def note(words):
        rows.append([*['']*text, words, ''])
    for first, length, times in alike(programs):
        if times > 1:
            note(f'{times} times {length} programs:')
        for i in range(first, first+length):
            same = range(i, i+length*times, length)
            clocks, time, gap = (np.array([programs[k][what] for k in same]) for what in ('clocks', 'time', 'gap'))        # [times, cards]
            whole = (time+gap).mean(1).sum()
            rows.append([i+1, times, f'{clocks.mean():,.0f}', us(time.mean()), *(us(t) for t in time.mean(0) if many), us(gap.mean()), us(whole),
                         f'{100*whole/step["heard"]:.1f}',
                         *more(same).values(), programs[i]['name'], programs[i]['line']])
        if times > 1 and first+length*times < len(programs):
            note('and then:')
    head = ['#', 'x', 'clocks', 'us', *(f'card {step["first"]+c}' for c in range(len(step['mhz'])) if many), 'gap', 'all', '%', *heads, 'program', 'line']
    return table(head, rows, left=(text, text+1))


def kinds(step):
    """All programs of a name together, the longest first."""
    found = defaultdict(list)
    for p in step['programs']:
        found[p['name']].append((np.mean(p['time']), np.mean(p['gap'])))
    rows = sorted(((name, np.array(x)) for name, x in found.items()), key=lambda r: -r[1].sum())
    return table(['program', 'x', 'us', 'gap', 'all', '%'],
                 [[name, len(x), us(x[:, 0].mean()), us(x[:, 1].mean()), us(x.sum()), f'{100*x.sum()/step["heard"]:.1f}'] for name, x in rows], left=(0,))


def title(step):
    low, high = step['walls']
    part = chunk(step['name'])
    return '\n\n'.join(filter(None, [
        f'### {step["name"]}: {us(step["wall"])} us a step, {step["cards"]} card{"s"*(step["cards"] > 1)}, {step["times"]} steps'
        +(f', {1e6*part.rows/step["wall"]:,.0f} tokens a second' if part else ''),
        f'From {us(low)} to {us(high)} us. While somebody listens, as below: {us(step["heard"])} us ({100*(step["heard"]/step["wall"]-1):+.2f} %).',
        slowed(step), uneven(step)]))


def page(step):
    return '\n\n'.join(filter(None, (title(step), books(step), gaps(step), hosts(step), kinds(step), order(step))))
