"""What the cards ran, and when.

The dispatcher of a card reads the card's clock when it has sent a program to the cores, and again when the last of them is done. It always
does that, for the real-time profiler of TT-Metal: to listen changes nothing on the cards. So the time of a program is from its start to its
end, with about 1 us in which the cores start and stop, and the gap after it lasts until the next one has been sent.

The clock of a card is no constant: under load it goes down from 1350 MHz (docs/measure.md). So a program has clocks, and they become us with the
mean of the clock while it was measured: see mean_clock().
"""
from dataclasses import dataclass, field
import os.path
import time

import numpy as np

from . import calls

FULL, LONG = 1336, 2e5              # MHz, and us


def mean_clock(shown, clocks, us):
    """MHz of a card. shown: what the driver has shown now and then. clocks, us: a time by the clock of the card and by that of the host, which can be a
    few ms late. A card that has not lowered its clock has 1350 MHz sharp. Else the two clocks tell it better than the driver, whose numbers are some
    ms old, but for a short time in which the host was late."""
    told = clocks/us
    return told if shown < FULL and (us > LONG or abs(told/shown-1) < .03) else shown


class Listener:
    """with Listener(cards) as heard: the programs that the cards of this host run meanwhile. wait(): until the cards have done all that was sent. Whoever
    sends to every card for itself has to wait in that way, too: the queue of the mesh that they are in knows nothing of it, and never answers."""
    def __init__(self, cards, wait=None):
        tt, mesh = cards.tt, cards.mesh
        self.cards, self.batches, self.wait = cards, [], wait or (lambda: tt.synchronize_device(mesh))
        self.of_chip = {mesh.get_device_id(tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1]))): i for i in range(cards.per_host)}

    def __enter__(self):
        self.wait()                                         # with this a card sends the reports that it still has: they are of earlier programs
        time.sleep(.05)
        self.handle = self.cards.tt.device.RegisterProgramRealtimeProfilerCallback(self._take)
        return self

    def _take(self, batch):
        """In a thread of TT-Metal. It sleeps without Python's lock, so that the reports come in few batches and rarely stop the thread that sends
        the steps. TT-Metal keeps 131,072 of a card meanwhile."""
        self.batches.append(batch)
        time.sleep(.01)

    def __exit__(self, *_):
        """What is still on its way is there as soon as nothing new comes. On a busy host that takes more than 50 ms."""
        self.wait()
        have = -1
        while have != len(self.batches):
            have = len(self.batches)
            time.sleep(.25)
        self.cards.tt.device.UnregisterProgramRealtimeProfilerCallback(self.handle)

    def rows(self):
        """Of every card [programs, 3]: number, start, end, in clocks. And the kernels of the numbers."""
        rows, kernels = [[] for _ in self.of_chip], {}
        for batch in self.batches:
            if batch.dropped:
                raise RuntimeError(f'{batch.dropped} programs were not reported. Measure fewer steps')
            for r in batch.records:
                number = r.runtime_id
                if number not in kernels:
                    kernels[number] = tuple(r.kernel_sources)
                rows[self.of_chip[r.chip_id]].append((number, r.start_timestamp, r.end_timestamp))
        return [np.array(r, np.int64).reshape(-1, 3) for r in rows], kernels


def split(rows, kernels, times):
    """[programs, 3] of a card as [steps, programs of a step, 3]. What was recorded has the same numbers in every step, other operations have
    new ones, but the same kernels."""
    again = np.flatnonzero(rows[1:, 0] == rows[0, 0]) if len(rows) else []
    n = int(again[0])+1 if len(again) else max(1, len(rows)//times)
    steps = rows[:len(rows)//n*n].reshape(-1, n, 3)
    if len(rows) != n*times or any(kernels[a] != kernels[b] for step in steps for a, b in zip(step[:, 0], steps[0, :, 0]) if a != b):
        raise RuntimeError(f'{len(rows)} programs in {times} steps, {n} in the first: every step has to run the same ones')
    return steps


def matched(sent, reported, ahead=200, sure=3):
    """For each number that a card has reported its place among the numbers that were sent to it, or None: that was somebody else. Both are in the order of
    time. A card never reports the program with the number 0. If others are missing, too, it goes on where so many in a row are the same."""
    places, k, out = [i for i, n in enumerate(sent) if n], 0, []
    there = [sent[i] for i in places]
    for i, n in enumerate(reported):
        at = k if there[k:k+1] == [n] else next((j for j in range(k, min(k+ahead, len(there))) if there[j:j+sure] == reported[i:i+sure]), None)
        out.append(None if at is None else places[at])
        k = k if at is None else at+1
    return out


def fold(keys):
    """[(first, length, times)]: what repeats in a list, one part behind the other. Layers that are alike send the same programs."""
    if len(keys) < 2:
        return [(0, len(keys), 1)] if keys else []
    seen = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    a, best = np.array([seen[k] for k in keys]), (0, 0, 0, 1)
    for length in range(1, len(a)//2+1):
        edges = np.flatnonzero(np.diff(np.r_[0, a[length:] == a[:-length], 0]))
        for first, stop in edges.reshape(-1, 2):
            times = int(stop-first)//length+1
            best = max(best, ((times-1)*length, -int(first), length, times))        # as many as possible need no line of their own
    saved, first, length, times = best[0], -best[1], best[2], best[3]
    if saved < 3:
        return [(0, len(keys), 1)]
    stop = first+length*times
    return [*fold(keys[:first]), (first, length, times), *((stop+a, b, c) for a, b, c in fold(keys[stop:]))]


def name(kernels, operation=''):
    """What the names of our own kernels have in common, or the operation of TT-NN and the folder there from which its kernels are."""
    own = [os.path.basename(k).removesuffix('.cpp') for k in kernels if not k.startswith(('ttnn/', 'tt_metal/'))]
    if own:
        common = os.path.commonprefix(own).strip('_')
        return common if len(common) > 3 else '+'.join(sorted(set(own)))
    folders = [parts[parts.index('device')-1] for parts in (k.split('/') for k in kernels) if 'device' in parts]
    if not operation:
        return folders[0] if folders else os.path.basename(kernels[0]).removesuffix('.cpp') if kernels else '?'
    return f'{operation} ({folders[0]})' if folders and folders[0] != operation else operation


@dataclass
class Program:
    name: str
    line: str                       # of Python, that sent it: calls.shown()
    kernels: tuple
    clocks: list = field(default_factory=list)          # of every card, the mean over the steps
    time: list = field(default_factory=list)            # us
    gap: list = field(default_factory=list)             # us until the next one. After the last one: until the next step, the median, for there the
                                                        # host is late now and then


def of_step(listener, runs, at, shown, heard=None):
    """The programs of a step on the cards of this host, and the clock of each card meanwhile, in MHz. runs: how many steps have been sent without
    waiting for their end, again and again. at: us by the clock of the host, before the first of them and at the end of each. shown: the MHz that the driver
    showed of each card at these times, the mean. The first step of each does not count: two hosts never start at the same moment, and then one waits
    for the other. heard: Calls.of."""
    rows, kernels = listener.rows()
    heard, found, rates, ends = heard or {}, None, [], np.cumsum(runs)-1
    for card, rate in zip(rows, shown):
        s = split(card, kernels, sum(runs))
        numbers = [int(n) for n in s[0, :, 0]]
        if found is None:
            of = [heard.get(n) or ('', []) for n in numbers]
            found = [Program(name(kernels[n], operation), calls.shown(calls.path(lines)), kernels[n]) for n, (operation, lines) in zip(numbers, of)]
        elif len(numbers) != len(found) or any(kernels[n] != p.kernels for n, p in zip(numbers, found)):
            raise RuntimeError('the cards of this host ran different programs')
        start, end = s[..., 1], s[..., 2]
        rate = mean_clock(rate, end[ends[-1], -1]-end[ends[0], -1], at[-1]-at[1])
        gaps = np.zeros(start.shape)
        gaps[:, :-1] = start[:, 1:]-end[:, :-1]
        gaps[:-1, -1] = start[1:, 0]-end[:-1, -1]
        steady, follows = np.ones((2, len(s)), bool)        # and the next step has been sent at once
        steady[ends+1-runs] = follows[ends] = False
        follows = follows & steady if (follows & steady).any() else follows
        gap = np.r_[gaps[steady, :-1].mean(0), np.median(gaps[follows, -1])]
        for p, c, g in zip(found, (end-start)[steady].mean(0), gap):
            p.clocks.append(float(c))
            p.time.append(float(c/rate))
            p.gap.append(float(g/rate))
        rates.append(float(rate))
    return found, rates
