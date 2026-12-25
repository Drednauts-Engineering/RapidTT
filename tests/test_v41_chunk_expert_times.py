"""Where the time of the experts of a chunk goes on one card: the programs of chunk_expert_products.py for the experts of a shard and 4,096 rows of a text, in two passes as on the
only card of a host. The routes are real ones, the weights are random. Most experts have the packets of host RAM (chunk_expert_fetch.py), the others those of the
card. The bands of cores share the experts (v41_chunk_expert_lists.cpp, v41_chunk_expert_products_io.cpp), and a program takes as long as the band with the most to do.

    tools/sim 1 -m unittest tests.test_v41_chunk_expert_times                                                     # whether it runs, with a few experts
    bin/rapidtt python -m tools.measure --passes time,counters --name counters --test tests.test_v41_chunk_expert_times
    bin/rapidtt python -m tools.measure --passes time,lines --name lines --test tests.test_v41_chunk_expert_times
    bin/rapidtt python -m tests.test_v41_chunk_expert_times build/measure/counters build/measure/lines   # what each band did, of both runs together
"""
from collections import Counter
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.cards import Recording
from rapidtt.spec import CONFIG, HUB, MODEL
from rapidtt.v41 import chunk_expert_jobs, expert_packets, weight_stream, chunk_expert_products
from rapidtt.v41.chunk_views import Device, Scratch, View
from rapidtt.v41.graph import Graph, _backing
from tests.on_cards import cards
from tests.test_v41_expert_fetch import LUT, PAGE, WIRE
from tests.v41_expert_card import TOP_K, Card
from tools import measure
from tools.measure import look, profile
from tools.measure.probe import chips
from tools.measure.table import table
from tools.measure.telemetry import Telemetry

ROWS, HIDDEN, SIMULATED = 4096, MODEL.hidden, 'RAPIDTT_SIMULATED' in os.environ
TEXT = 4096, 22                 # of the calibration: the first row, and the layer. The half with the even IDs has as many experts and results as most
HERE = 14                       # so many of them live on the card, the most used ones
BUSY = 372                      # an expert that nearly all rows of a text can choose: so it was in a third of the passes over a Japanese one
PASS = 'dispatch', 'split', 'pack', 'Gate and Up', 'Down'
PROGRAMS = [*PASS, *(f'{what}, second pass' for what in PASS[1:])]


def text(busy):
    """The experts of the rows [row, 6]. busy: one of them is in 19 of 20 rows, in the place of another one of the same half."""
    first, layer = TEXT
    with np.load(CONFIG/'calibration_1214.npz') as file:
        ids = file['routes'][first:first+ROWS, layer].astype('I')
    if busy:
        for r in np.flatnonzero((np.arange(ROWS) % 20 > 0) & (ids != BUSY).all(1)):
            ids[r, np.flatnonzero(ids[r] % 2 == 0)[-1:]] = BUSY         # a row without any stays as it is
    return ids


# ---- what tools.measure does not tell: about all cores, and about one of each band
def every_core(runs, name, rounds=look.ROUNDS, plain=look.summary):
    """look.summary(), and of all cores: when their kernels begin and end, how long each processor has one, and the counters."""
    out, each = plain(runs, name, rounds), [profile.cores(r) for r in runs]
    where = sorted(each[0].at)
    counts = [np.median([r.counts[c] for r in runs], 0) if c in runs[0].counts else np.zeros((len(profile.COUNTERS), 2)) for c in where]
    return dict(out, every=dict(cores=where, busy=np.median([[e.at[c] for c in where] for e in each], 0).tolist(),
                                span=np.median([[e.span[c] for c in where] for e in each], 0).tolist(),
                                counts=[c[:, 0].tolist() for c in counts], window=[float(c[0, 1]) for c in counts]))


def every_band(cards, pieces, probe, piece, timed, counted, k, seconds, plain=look.sample):
    """look.sample(), and where the processors of one core of each band are while the program runs again and again."""
    out, program = plain(cards, pieces, probe, piece, timed, counted, k, seconds), timed['programs'][k]
    kernels = [os.path.basename(s).removesuffix('.cpp') for s in program['kernels']]
    if 'v41_chunk_expert_products_compute' not in kernels:
        return out
    gate, tt, uid = 'Gate' in PROGRAMS[k], cards.tt, probe.uids[0]
    cores = [11*2*band+4 for band in range(5)]+[11*4+9]*gate                                    # logical x 4 of the first row of a band; the sixth stands on end
    each = max(1, math.ceil(10e3/np.mean(program['time'])))

    def replay():
        for _ in range(math.ceil((3.2*seconds+.3)/10e-3)):
            for _ in range(each):
                pieces.execute(cards.mesh, piece.trace, cq_id=0, blocking=False)
            tt.synchronize_device(cards.mesh)
    thread = threading.Thread(target=replay)
    thread.start()
    try:
        pcs = probe.ask('pcs', uid=uid, cores=cores, seconds=2*seconds)
    finally:
        thread.join()
    bands = [{} for _ in cores]
    for who, at in pcs.items():
        core, risc = who.split()
        bands[cores.index(int(core))][risc] = probe.ask('lines', uid=uid, core=int(core), risc=risc, pcs=at, kernels=kernels)
    return dict(out, bands=bands)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a card')
class Bands(unittest.TestCase):
    def setUp(self):
        self.cards = c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)
        self.rng = np.random.default_rng(1224)
        self.card = card = Card(self, {0: {0: 'compact', 2: 'ram'}}, mesh=c.mesh)
        card.dev.fetch = NS()                                           # so the programs know that some experts are brought

    def home(self, eid, brought):
        """A home of its own with random weights: the packets of host RAM as v41_expert_fetch.cpp leaves them, or those of the card."""
        images = []
        for matrix in self.card.experts[0]:
            pages = np.zeros((expert_packets.PAGES+8, PAGE), 'u1')
            pages[:expert_packets.PAGES, :WIRE], pages[expert_packets.PAGES:, :LUT] = matrix.packets, matrix.table.view('u1')
            images.append(pages.view('<u4') if brought else matrix.image('compact'))
        return [weight_stream.place(self.cards.tt, self.cards.mesh, image) for image in images]

    def shard(self, ids):
        """Homes for the experts of a half that these rows use, and what the programs know of them. Returns {expert: addresses} of those that are brought."""
        dev, size, uses = self.card.dev, expert_packets.matrix_bytes(expert_packets.TI), Counter(ids[ids % 2 == 0].tolist())
        bank, (segment, base), self.homes, brought = dev.plan.bank, dev.ram[0, 2], {}, {}
        bank[0], here = 0, [eid for eid, _ in uses.most_common(2 if SIMULATED else HERE) if eid != BUSY]
        dev.ram.clear()
        for eid in uses:
            self.homes[eid] = tensors = self.home(eid, eid not in here)
            places = [t.buffer_address() for t in tensors]
            if eid in here:
                bank[0, eid] = HUB+1 | 0xf0, *places
            else:                                                       # nobody reads host RAM: all have the place of the same expert there
                dev.ram[0, eid], brought[eid] = (segment, base), places
                bank[0, eid] = HUB+1 | 0xf0 | segment+1 << 8, base, base+size, base+2*size
        return brought

    def programs(self, ids):
        """Those of both passes, as chunk_experts_few.Pass has them, and the graphs of the two."""
        card, tt = self.card, self.cards.tt
        card.dev.expert_set.bits = card.dev.expert_set.wire_bits = lambda layer, eid: 0xf0
        brought = self.shard(ids)
        route = np.zeros((ROWS, 32), 'I')
        route[:, :TOP_K], route[:, TOP_K:2*TOP_K] = ids, self.rng.uniform(.1, 1, ids.shape).astype('f').view('I')
        q = Graph(card.storage, HUB, ROWS, [])
        self.addCleanup(q.close)
        q.layer, q.chunk_paged, q.panel_views, q.panel_shared, q.experts_later, q.expert_stage, q.tt = 0, True, True, {}, False, None, Device(q.tt)
        q.weights = {k: v for k, v in q.weights.items() if k[0] != 'dispatch.bank'}             # another text has other experts
        room, terms = Scratch(q, passes=2), chunk_expert_products.caps(ROWS)[1]
        x = (self.rng.standard_normal((ROWS, HIDDEN), 'f').view('I') >> 16).astype('H').view('u1').reshape(-1, 8, 5, 2048).swapaxes(1, 2)
        tt.copy_host_to_device_tensor(weight_stream.host_u32(tt, np.ascontiguousarray(x).reshape(-1, 2048).view('<u4')), room.buffers[2])
        both = []
        for again in 0, 1:
            p = copy(q)
            p.ops, p.order = [], []
            p.locals = dict(q.locals, **{'scratch.y': View(q.locals['scratch.y'], terms, HIDDEN, q.tt.uint32, 4*HIDDEN, again*terms*4*HIDDEN)})
            both.append(p)
        first = chunk_expert_jobs.Expert(both[0], None, q.const(route))
        both[1].locals['scratch.index'] = first.index
        second = chunk_expert_jobs.Expert(both[1], None, None)
        first.assign(False, second, NS(homes=lambda *_: brought))
        for some in first, second:
            some.stream(rotate=False)
        self.places = first.index
        return both

    def results(self, both):
        """What the rows get from their experts, one after the other, whichever pass has computed it."""
        rows, y = self.places.cpu().to_numpy(), _backing(both[0].locals['scratch.y']).cpu().to_numpy()
        there, places = rows[:, :TOP_K] != 0xffffffff, rows[:, TOP_K:2*TOP_K]                 # where an expert has no result, the place is 0
        return y.reshape(-1, HIDDEN)[places[there]]

    def measure(self, name, ids):
        both = self.programs(ids)
        ops = [op for p in both for op in p.ops]

        def run():
            for fn, tensors, desc in ops:
                fn(tensors, desc)
        measure.program(self.cards, name, run, times=24, warm=150)
        if measure.PASS == 'time' and not SIMULATED:
            try:
                said = self.power(run)
            except Exception as exc:                                    # the next pass has to run all the same
                said = f'nobody knows the power: {exc!r}'
            print(f'{name}, again and again: {said}', file=sys.stderr, flush=True)
        found = []
        for p in both:
            work, jobs = (p.locals[key].cpu().to_numpy() for key in ('jobs.work', 'scratch.jobs'))
            self.assertEqual(work[0, 254:].tolist(), [0, 0x55344550])
            self.assertFalse(p.locals['jobs.fault'].cpu().to_numpy().any())
            found.append(dict(work=work[:, :247].tolist(), rows=jobs[:work[0, 251], 4].tolist(), brought=(jobs[:work[0, 251], 72] > 0).tolist()))
        results = self.results(both)
        self.assertEqual({sum(map(sum, (f['rows'] for f in found))), len(results)}, {(ids % 2 == 0).sum()})
        if measure.PASS != 'time':
            look.write('tables', dict(name=name, passes=found))
        sizes = [[n+31 >> 5 for n in f['rows']] for f in found]
        print(f'{name}: '+', then '.join(f'{len(some)} experts, {sum(some)} panels, the largest has {max(some, default=0)}' for some in sizes)+
              f'; the results {hashlib.sha256(results.tobytes()).hexdigest()[:16]}', file=sys.stderr, flush=True)
        return results

    def power(self, run, seconds=2.5):
        """What the firmware says of the whole card meanwhile, every 20 ms, but for the first second."""
        tt, mesh, recording, said, on = self.cards.tt, self.cards.mesh, Recording(self.cards, run), [], threading.Event()
        library = next(p/'build/lib/libtt-umd.so.0' for p in Path(tt.__file__).resolve().parents if (p/'build/lib/libtt-umd.so.0').exists())
        (_, address), = chips(self.cards)
        number, = (p.name.split('!')[-1] for p in Path('/sys/bus/pci/devices', address, 'tenstorrent').iterdir())

        def look_at():
            with Telemetry(library, number) as card:
                while not on.wait(.02):
                    said.append(card.read())
        thread = threading.Thread(target=look_at)
        try:
            thread.start()
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                for _ in range(8):
                    recording.run()
                tt.synchronize_device(mesh)
        finally:
            on.set()
            thread.join()
            recording.close()
        some = said[len(said)*2//5:]
        card, cores, ampere, mhz = (np.median([s[k] for s in some]) for k in ('card', 'cores', 'ampere', 'mhz'))
        held = ', '.join(sorted({s['held'] for s in some if s['held']})) or 'nothing'
        return (f'the card takes {card:.0f} W, at most {max(s["card"] for s in some)} of {some[0]["card_max"]}, its cores {cores:.0f} W, {ampere:.0f} A, '
                f'{mhz:.0f} MHz, held down by {held} ({len(some)} looks)')

    def test_times(self):
        self.enterContext(patch.object(look, 'summary', every_core))
        self.enterContext(patch.object(look, 'sample', every_band))
        for name, busy in ('a text', False), ('a text with a busy expert', True):
            ids = text(busy)
            if SIMULATED:
                ids = np.where((np.arange(ROWS) < 300)[:, None] & (ids % 64 == 0), ids, 1)
            self.measure(name, ids)
            for home in self.homes.values():
                for t in home:
                    self.cards.tt.deallocate(t)


# ---- the tables of the bands -------------------------------------------------------------------------------------------------------
def shared(work):
    """The jobs of each band [(expert, panels)...]: of Gate and Up as v41_chunk_expert_products_io.cpp divides them again, and of Down."""
    lists = [row[1:1+row[0]] for row in work]
    size = lambda code: 2 if code >> 16 & 1 else 1+(code >> 9 & 127)
    buckets, load, gate = {}, [0]*6, [[] for _ in range(6)]
    for code in (code for some in lists[:5] for code in some):
        cost = min(127, 2*size(code)+(code >> 27 & 1))
        buckets.setdefault(cost+128*(code >> 28 & 1), []).append(code)
    for bucket in sorted(buckets, reverse=True):
        for code in reversed(buckets[bucket]):
            band = min(range(6), key=load.__getitem__)
            gate[band].append(code)
            load[band] += 2*(bucket % 128+20*(bucket >= 128))+1
    return [[[(code >> 19 & 255, size(code)) for code in some] for some in half] for half in (gate, lists[5:])]


def main(*jobs):
    found = {kind: {} for kind in ('time', 'counters', 'lines', 'tables')}
    for file in (f for job in jobs for f in sorted(Path(job).glob('tttools/r0/*.json'))):
        data = json.loads(file.read_text())
        found[file.name.split('-')[0]][data['name']] = data
    for name, tables in found['tables'].items():
        for again, plan in enumerate(tables['passes']):
            for half, what in enumerate(PASS[3:]):
                k = PROGRAMS.index(what)+4*again
                bands, brought = shared(plan['work'])[half], plan['brought']
                print(f'\n### {name}, {PROGRAMS[k]}: {np.mean(found["time"][name]["programs"][k]["time"]):.0f} us\n')
                if name in found['counters']:
                    counted, mhz = found['counters'][name]['programs'][k][0], found['counters'][name]['mhz'][0]
                    every, rows = counted['every'], []
                    xs, ys = (sorted({c[i] for c in every['cores']}) for i in (0, 1))
                    of = [5 if xs.index(x) >= 9 and half == 0 else ys.index(y)//2 for x, y in every['cores']]
                    idle = {(x, y) for x in xs for y in ys}-{tuple(c) for c in every['cores']}
                    if idle != ({(x, ys[9]) for x in xs[9:]} if half == 0 else set()):
                        raise ValueError(f'the cores are not where the bands should be: {sorted(idle)} do nothing')
                    for band, jobs_ in enumerate(bands):
                        mine = np.flatnonzero(np.array(of) == band)
                        counts, window = np.array(every['counts'])[mine], np.array(every['window'])[mine]
                        share, us = profile.split(counts.sum(0), window.sum()), lambda clocks: f'{clocks/mhz:.0f}'
                        end, both = np.array(every['span'])[mine, 1], np.array(every['busy'])[mine]
                        rows.append([band, len(jobs_), sum(brought[e] for e, _ in jobs_), sum(n for _, n in jobs_), max((n for _, n in jobs_), default=0),
                                     us(end.max()), us(np.median(end)), us(counts[:, profile.AT['FPU']].mean()), us(counts[:, profile.AT['SFPU']].mean()),
                                     *(f'{100*share[s]:.0f}' for s in ('no_work', 'no_data', 'stuck', 'idle')), *(us(np.median(both[:, i])) for i in (0, 1))])
                    print(table(['band', 'experts', 'with packets of RAM', 'panels', 'of the largest', 'ends, us', 'its middle core', 'FPU, us',
                                 'SFPU, us', 'no work, %', 'no data, %', 'stuck, %', 'started, no FPU, %', 'NCRISC, us', 'BRISC, us'], rows))
                looked = next((p for p in found['lines'].get(name, {}).get('looked', ()) if p['program'] == k), {})
                for risc in 'brisc', 'ncrisc', 'trisc0', 'trisc1', 'trisc2':
                    seen, lines = [b.get(risc) for b in looked.get('bands', ())], Counter()
                    for s in seen:
                        for function, at, n in s['lines'] if s else ():
                            lines[at, function.split('<')[0]] += n/max(1, s['kernel'])
                    if lines:
                        def share(s, at, function):
                            return f'{100*sum(n for f, a, n in s["lines"] if (a, f.split("<")[0]) == (at, function))/max(1, s["kernel"]):.0f}'
                        print(f'\n{risc}:\n\n'+table(['line', 'in', *(f'band {b}, %' for b, _ in enumerate(seen))],
                                                   [[at, function, *(share(s, at, function) for s in seen)] for (at, function), _ in lines.most_common(9)],
                                                   left=(0, 1)))


if __name__ == '__main__':
    main(*sys.argv[1:])
