"""The passes that look into the programs of a step, behind the one that only takes the time (passes/env.sh starts each of them in a process of its
own). They run the same test, and so see the same programs in the same order. What one has found is in a file for the next ones."""
import json
import math
import os
from pathlib import Path
import threading

import numpy as np

from . import floors, profile
from .probe import Client, chips
from .sensors import Sensors
from .table import alike

OUT = Path(os.environ.get('RAPIDTT_TTTOOLS_OUT', '.'))
ROUNDS = 3                          # how often a step runs for the counters. They are exact, the times of a core differ a little
LARGE = 100                         # programs of a step that runs once: it has layers that are alike, and the notes of 10 programs take a second
MOST = 8                            # programs of a step whose lines are looked at: those that lose the most time


def write(kind, data):
    n = len(list(OUT.glob(f'{kind}-*.json')))
    (OUT/f'{kind}-{n}.json').write_text(json.dumps(data))
    return data


def read(kind, name):
    """What another pass has found about the step or program of this name, or None."""
    return next((d for d in (json.loads(p.read_text()) for p in sorted(OUT.glob(f'{kind}-*.json'))) if d['name'] == name), None)


class Order:
    """The pieces of a step as they are replayed: with Order(pieces, act), act(i, piece) behind every one. i: the number of its first program in the step.
    act(i, None) before the first piece of a trace."""
    def __init__(self, pieces, act):
        self.pieces, self.act, self.i = pieces, act, 0

    def __enter__(self):
        self.pieces.look = self._look
        return self

    def __exit__(self, *_):
        self.pieces.look = None

    def _look(self, piece):
        self.act(self.i, piece)
        self.i += len(piece.numbers) if piece else 0


# ---- pass `counters` ---------------------------------------------------------------------------------------------------------------
def counters(cards, pieces, name, run):
    """The times of the processors of all cores, and the counters of the hardware."""
    profiler, turns, rounds = profile.Profiler(cards), [], ROUNDS if len(read('time', name)['programs']) < LARGE else 1
    sensors, mhz = Sensors([address for _, address in chips(cards)]), []
    run()
    cards.tt.synchronize_device(cards.mesh)
    profiler.drain(keep=False)

    for _ in range(rounds):
        turns.append([])

        def ran(i, piece, numbers=turns[-1]):
            numbers.extend(piece.numbers if piece else ())
            profiler.ran(piece)
        with Order(pieces, ran):
            run()
        mhz.append([card['mhz'] for card in sensors.read()])
    profiler.drain()
    tt = cards.tt
    numbers_of = [cards.mesh.get_device_id(tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1]))) for i in range(cards.per_host)]
    # What was recorded has the same number every time, any other operation a new one.
    found = [[summary([r for n in dict.fromkeys(numbers) for r in profiler.runs[chip, n]], f'{name}, program {i+1}', rounds) for chip in numbers_of]
             for i, numbers in enumerate(zip(*turns, strict=True))]
    return write('counters', dict(name=name, first=cards.first, mhz=np.mean(mhz, 0).tolist(), programs=found))


def summary(runs, name, rounds=ROUNDS):
    """Of one program on one card. All times are clocks: the card can have another clock than in the other passes."""
    if len(runs) != rounds:
        raise RuntimeError(f'{name}: the profiler has {len(runs)} of {rounds} runs')
    each = [profile.cores(r) for r in runs]
    where = sorted(each[0].at)
    if any(sorted(e.at) != where for e in each) or any(len(c) != len(profile.COUNTERS) for r in runs for c in r.counts.values()):
        raise RuntimeError(f'{name}: notes of the profiler are missing')
    busy = np.median([[e.at[c] for c in where] for e in each], 0)                           # [cores, processors]
    span = np.median([[e.span[c] for c in where] for e in each], 0)                         # [cores, (start, end)]
    whole = float(np.median([e.whole for e in each]))
    slow = int(span[:, 1].argmax())
    middle = int(np.argsort(span[:, 1]-span[:, 0])[len(where)//2])
    out = dict(clocks=whole, cores=len(where), slow=where[slow], middle=where[middle], busy=float((span[:, 1]-span[:, 0]).mean()/whole) if whole else 0,
               riscs={r: dict(cores=int((busy[:, i] > 0).sum()), middle=float(np.median(busy[busy[:, i] > 0, i])), slow=float(busy[:, i].max()))
                      for i, r in enumerate(profile.RISCS) if busy[:, i].any()})
    math_cores = sorted(runs[0].counts)
    if math_cores:
        a = np.median([[r.counts[c] for c in math_cores] for r in runs], 0)                 # [cores, counters, (count, clocks)]
        out.update(math=dict(cores=len(math_cores), clocks=float(np.median(a[:, 0, 1])), fpu=float(a[:, profile.AT['FPU'], 0].sum()),
                             sfpu=float(a[:, profile.AT['SFPU'], 0].sum()), most=float(a[:, profile.AT['FPU'], 0].max()),
                             split=profile.split(a[:, :, 0].sum(0), a[:, 0, 1].sum()),
                             slow=profile.split(*(lambda c: (c[:, 0], c[0, 1]))(a[int(a[:, 0, 1].argmax())]))))
    return out


# ---- pass `lines` ------------------------------------------------------------------------------------------------------------------
def lines(cards, pieces, name, run, seconds=.5):
    """The bytes that each program moves, and for the worst ones where the processors spend their time. On two hosts only the bytes: how often a program
    runs again for the lines depends on its time, and the hosts would have to agree on that."""
    timed, counted, probe = read('time', name), read('counters', name), Client(cards)
    tt, mesh, moved = cards.tt, cards.mesh, []
    try:
        run()
        tt.synchronize_device(mesh)
        # Nothing runs now, so these differences are what a census itself reads.
        own = [[apart(a, b) for a, b in zip(c, c[1:])] for c in ([probe.ask('census', uid=u) for _ in range(3)] for u in probe.uids)]
        own = [{k: np.minimum(a[k], b[k]) for k in a} for a, b in own]
        before = [probe.ask('census', uid=u) for u in probe.uids]                           # a step can begin with a program that nobody has recorded

        def count(i, piece):
            nonlocal before
            tt.synchronize_device(mesh)
            now = [probe.ask('census', uid=u) for u in probe.uids]
            if piece:
                moved.append(dict(first=i, programs=len(piece.numbers), cards=[traffic(a, b, o) for a, b, o in zip(before, now, own)]))
            before = now
        with Order(pieces, count):
            run()
        # These take weights out of the ring of nn/ahead.py, or tell the memory of the room there: each only once in a step.
        once = {'nn_dense', 'nn_experts', 'nn_ahead'} if cards.ahead else set()
        chosen, found = worst(timed, counted, moved, once) if cards.hosts == 1 else (), []

        def look(i, piece):
            for k in range(i, i+len(piece.numbers)) if piece and piece.trace else ():
                if k in chosen:
                    found.append(dict(program=k, **sample(cards, pieces, probe, piece, timed, counted, k, seconds)))
                    return
        if chosen:
            with Order(pieces, look):
                run()
            tt.synchronize_device(mesh)
    finally:
        probe.close()
    return write('lines', dict(name=name, first=cards.first, moved=moved, looked=found))


def apart(before, now):
    """{kind of tile: [tiles, NoC, counters]} between two censuses of a card. The counters have 32 bits and go round."""
    return {k: (np.array(now[k], np.int64)-np.array(before[k], np.int64)) % 2**32 for k in ('cores', 'dram', 'eth')}


def traffic(before, now, own):
    """The bytes between two censuses of a card. own: what a census itself reads, as from apart()."""
    a = {k: v-own[k] for k, v in apart(before, now).items()}
    cores, dram, banks = a['cores'], a['dram'], np.zeros((8, 2))                                                           # [bank, (read, written)]
    for bank, door in zip(now['banks'], dram):
        banks[bank] += 64*door[:, 0].sum(), 64*(door[:, 2]+door[:, 3]).sum()
    read, asked, wrote, others = 64*cores[..., 0], cores[..., 1], 64*(cores[..., 2]+cores[..., 3]), int(64*cores[..., 4].sum())       # [cores, NoC]
    # What a core writes into the memory of an Ethernet core goes to another card. What cores read, and neither the GDDR nor other cores have sent, is
    # from the RAM of the host. The dispatcher reads the GDDR, too: a few kB of commands.
    host = int(read.sum()-banks[:, 0].sum())-others
    return dict(read=banks[:, 0].sum(), wrote=banks[:, 1].sum(), banks=banks[:, 0].tolist(), nocs=(64*dram[..., 0]).sum(0).tolist(),
                requests=int(dram[..., 1].sum()), cores_read=read.sum(1).tolist(), silent=int(((asked.sum(1) == 0) & (wrote.sum(1) == 0)).sum()),
                only_read=int(((asked.sum(1) > 0) & (wrote.sum(1) == 0)).sum()),
                links=(64*(a['eth'][..., 2]+a['eth'][..., 3])).sum(1).tolist(), l1=others, host=host if host > 1e4 else 0)


def worst(timed, counted, moved, once=frozenset()):
    """The programs that lose the most time against their floors, one of those that repeat. once: the kernels of programs that cannot run again."""
    lost = []
    for first, length, times in alike(timed['programs']):
        for i in range(first, first+length):
            if once & {*timed['programs'][i]['name'].split('+')}:
                continue
            us = np.mean([np.mean(timed['programs'][k]['time']) for k in range(i, i+length*times, length)])
            lost.append((times*(us-max(least(timed, counted, moved, i).values())), i))
    return {i for _, i in sorted(lost, reverse=True)[:MOST]}


def least(timed, counted, moved, i, card=0):
    """The floor of program i of a step from what it did move and compute on a card of this host: us of each thing, and what the FPU and the SFPU did
    with the clock that the card had. What an operation of several
    programs moves is theirs together: each gets a part of it like its part of the time."""
    m = next((m for m in moved or [] if m['first'] <= i < m['first']+m['programs']), None)
    t, part = dict(read=0, wrote=0, links=[], host=0), 0
    if m:
        us = [np.mean(p['time']) for p in timed['programs'][m['first']:][:m['programs']]]
        t, part = m['cards'][card], us[i-m['first']]/sum(us)
    c, clock = (counted['programs'][i][card].get('math') or {}) if counted else {}, timed['mhz'][card]
    us = floors.floor(reads=part*t['read'], writes=part*t['wrote'], sfpu=c.get('sfpu', 0), links=part*sum(t['links'])/max(1, timed['edges']),
                      host=part*t['host'], slot=timed['slots'][card], clock=clock)
    if c.get('fpu'):
        us['FPU'] = c['fpu']/(floors.CORES*clock)
    return us


def sample(cards, pieces, probe, piece, timed, counted, k, seconds):
    """Runs a program again and again, and asks two of its cores where they are: the one in the middle and the slowest one."""
    tt, mesh, uid = cards.tt, cards.mesh, probe.uids[0]
    p = timed['programs'][k]
    # A round of 10 ms, and then the cards wait for the host. Every rank runs as many, whatever its probe does.
    each = max(1, math.ceil(10e3/(sum(p['time'])/len(p['time'])+3)))
    rounds = math.ceil((1.6*seconds+.3)/10e-3)

    def replay():
        for _ in range(rounds):
            for _ in range(each):
                pieces.execute(mesh, piece.trace, cq_id=0, blocking=False)
            tt.synchronize_device(mesh)
    places = [tuple(at) for at in probe.places[uid]]
    if counted:
        found = counted['programs'][k][0]
        cores = list(dict.fromkeys(places.index(tuple(found[c])) for c in ('middle', 'slow')))
    else:
        cores = [len(places)//2]
    thread = threading.Thread(target=replay)
    thread.start()
    try:
        pcs = probe.ask('pcs', uid=uid, cores=cores, seconds=seconds)
        state = probe.ask('state', uid=uid, core=cores[0], seconds=seconds/2)
    finally:
        thread.join()
    kernels = [os.path.basename(s).removesuffix('.cpp') for s in p['kernels']]
    lines = {}
    for who, at in pcs.items():
        core, risc = who.split()
        lines.setdefault(risc, {})[('middle', 'slow')[cores.index(int(core))]] = probe.ask('lines', uid=uid, core=int(core), risc=risc, pcs=at, kernels=kernels)
    return dict(lines=lines, state=state, cores=[places[c] for c in cores])

