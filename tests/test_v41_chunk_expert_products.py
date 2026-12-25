"""The programs that compute the routed experts of a chunk (rapidtt/v41/chunk_expert_products.py), on one card: the schedule, the tiles of the rows, Gate and Up, Down. They do what the
experts of eight real layers do (fixtures/chunk_experts.json), with random weights and rows.

    tools/sim 0 -m unittest tests.test_v41_chunk_expert_products                           # do the programs compile, and fit into the L1?
    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_expert_products

Another version of the programs runs in the same run if tests/versions/NAME/ has its chunk_expert_products.py, and kernels/ with all of KERNELS and those of HEADERS that they
include. All words of the results have to be the same then, and the times stand side by side.

Costs says what v41_chunk_expert_lists.cpp has to know to give all bands the same work: how long a job takes, for each form of the weights and number of panels."""
import base64
from collections import defaultdict
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from rapidtt.nn.cards import Recording
from rapidtt.spec import HUB, MODEL
from rapidtt.v41 import bfp, graph, expert_packets, weight_stream, trits, expert_store, chunk_expert_products
from rapidtt.v41.chunk_expert_jobs import SLOTS
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.host_pages import WeightPages
from tests.on_cards import cards
from tests.v41_expert_card import Matrix, for_the_simulator
from tests.v41_expert_pages import bf16
from tests.v41_small import read, write
from tools import measure
from tools.measure.programs import Listener, split
from tools.measure.table import table

HERE, ROWS, PAGES = Path(__file__).parent, 4096, expert_packets.PAGES
KERNELS, HEADERS = ('v41_chunk_expert_lists.cpp', 'v41_chunk_expert_rows.cpp', 'v41_chunk_expert_products_io.cpp', 'v41_chunk_expert_products_compute.cpp'), ('hifi2.hpp', 'v41_chunk_expert_groups.hpp', 'v41_chunk_expert_unpack.hpp')  # they belong together: a mixture may stop the card
HIDDEN, INNER, TOP_K = MODEL.hidden, MODEL.moe.inner, MODEL.moe.top_k
LOADS = [NS(**load) for load in json.loads((HERE/'fixtures/chunk_experts.json').read_text())['loads']]
SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
MARK = 0x42524754               # of a job whose weights have come from host RAM before: aside::MARK (kernels/v41_expert_fetch.hpp)
SIGNATURE = 0x55344550
# The letters of a load: the form of Gate and Up, that of Down, and words 69 and 70 of a job (v41_chunk_expert_lists.cpp). d: the programs read it from host RAM themselves.
FORMS = dict(c=('compact', 'compact', 1, 1), r=('brought', 'brought', 1, 1), n=('bfp2', 'bfp4', 2, 4), w=('bfp4', 'bfp4', 4, 4),
             x=('bfp4', 'bfp2', 4, 2), h=('bfp2', 'bfp2', 2, 2), d=('packets', 'packets', 1, 1))
KINDS = 4                       # different matrices for each of Gate, Up and Down
EVERY = NS(name='all forms', forms='crnwxhd'*6, rows=[n for n in (1, 40, 90, 64, 200, 33) for _ in range(7)])       # one to seven panels


def corners():
    """Bands without a job, or with one or two. Experts of which each row of a band has a panel, behind each other. And all forms in a random order."""
    few = [NS(name=name, forms=forms, rows=rows) for name, forms, rows in (
        ('one row', 'c', [1]), ('one expert for all bands', 'w', [1500]), ('one of each kind', 'crnwxhd', [33, 1, 64, 40, 97, 64, 200]),
        ('two experts', 'nw', [64, 64]), ('eight experts', 'wxwxnhnh', [64, 64, 300, 10, 64, 64, 64, 300]), ('two panels', 'nwxh'*5, [64]*20))]
    rng = np.random.default_rng(12)
    return few+[NS(name=f'{n} experts in a random order', forms=''.join(rng.choice(list('crnwxhd'), n)), rows=np.minimum(1+rng.pareto(1, n)*30, 900).astype(int).tolist())
                for n in (11, 24, 45)]


class Weights:
    """Homes on the card for the experts of a load: all combinations of a few random matrices, each expert at addresses of its own."""
    def __init__(self, tt, device):
        self.tt, self.device, self.homes = tt, device, {}
        self.matrices = [[Matrix(np.random.default_rng((role, i)), blocks) for i in range(KINDS)] for role, blocks in enumerate(expert_packets.WIDTHS)]
        self.image, self.values = lru_cache(None)(self._image), lru_cache(None)(self._values)
        if 'TT_METAL_MOCK_CLUSTER_DESC_PATH' in os.environ:             # a card that computes nothing (tools/sim 0) fetches nothing from host RAM either
            self.pages, self.ram = NS(meta=weight_stream.place(tt, device, np.zeros((128, 16), 'I')), close=lambda: None), [(0, 0)]*KINDS
            return
        self.pages = WeightPages(tt, device)
        self.pages.reserve([3*expert_packets.matrix_bytes(expert_packets.TI)]*KINDS)
        self.ram = [self.pages.add(np.concatenate([self.matrices[role][i].wire() for role, i, _ in self.parts('d', n)]).view('<u4')) for n in range(KINDS)]
        self.pages.finish()

    def _image(self, role, i, form):
        matrix = self.matrices[role][i]
        if form != 'brought':
            return matrix.image(form)
        pages = np.zeros((PAGES+8, trits.PACKET), 'B')              # as v41_expert_fetch.cpp leaves it: the packets of host RAM in the pages of a compact home
        pages[:PAGES, :matrix.packets.shape[1]], pages[PAGES:, :expert_packets.LUT] = matrix.packets, matrix.table.view('B')
        return pages.view('<u4')

    def _values(self, role, i, form):
        """[outputs, inputs]"""
        k = self.matrices[role][i].blocks
        pages = self.matrices[role][i].image('bfp4' if form == 'bfp4' else 'bfp2')[expert_packets.swizzle(k)].reshape(PAGES//k, k, -1)
        return bfp.unpack(np.pad(pages, ((0, 0), (0, 1-k % 2), (0, 0))).reshape(-1, pages.shape[-1]), PAGES//k*32, 256*k)

    @staticmethod
    def parts(letter, n):
        """What is in the n-th home of a form: (role, matrix, form) of Gate, Up and Down. In host RAM there are few."""
        n %= KINDS if letter == 'd' else KINDS**3
        return [(role, n//KINDS**role % KINDS, FORMS[letter][role == 2]) for role in range(3)]

    def home(self, letter, n):
        """What a job says of it: the addresses of Gate, Up and Down, and 0. Or the places in a segment of host RAM, and its number, counted from 1."""
        if letter == 'd':
            segment, base = self.ram[n % KINDS]
            return *(base+role*expert_packets.matrix_bytes(expert_packets.TI) for role in range(3)), segment+1
        if (letter, n) not in self.homes:
            self.homes[letter, n] = [weight_stream.place(self.tt, self.device, self.image(*part)) for part in self.parts(letter, n)]
        return *(t.buffer_address() for t in self.homes[letter, n]), 0


class Work:
    """A load with rows for its experts, and the table of its jobs as a dispatch leaves it (v41_chunk_expert_jobs.cpp)."""
    def __init__(self, load, weights, seed=0):
        self.name, rng = load.name, np.random.default_rng(seed)
        self.words, count, order, used = np.zeros((SLOTS+(TOP_K*ROWS+46)//40, 80), 'I'), defaultdict(int), rng.permutation(ROWS), np.zeros(ROWS, 'I')
        self.coeff, self.experts, self.live = rng.uniform(.05, .9, sum(load.rows)).astype('f'), [], sum(load.rows)
        pairs, first = self.words[SLOTS:].reshape(-1, 2), 0
        for job, (letter, n) in zip(self.words, zip(load.forms, load.rows, strict=True)):
            rows = np.sort(order[(first+np.arange(n)) % ROWS])          # none twice for an expert, and none for more than six
            *job[:3], job[71] = weights.home(letter, count[letter])
            job[3:5], job[69:71], job[72] = (first, n), FORMS[letter][2:], MARK*(letter == 'r')
            pairs[first:first+n] = np.stack([self.coeff[first:first+n].view('I'), TOP_K*rows+used[rows]], 1)
            used[rows] += 1
            self.experts.append(NS(letter=letter, first=first, rows=rows, parts=weights.parts(letter, count[letter]), panels=-(-n//32)))
            count[letter] += 1
            first += n
        self.words[0, 77] = len(load.rows)
        self.panels = sum(e.panels for e in self.experts)


class Version:
    """chunk_expert_products.py and its kernels: those of this tree, or of a folder. change: {file: [(old, new)]}, another text for a kernel or a header. TT-Metal compiles a kernel for every
    place that it has: so the same text has the same one in all versions."""
    def __init__(self, places, folder=None, change=None):
        self.name, self.u4 = folder.name if folder else 'this tree', chunk_expert_products
        plain = {name: (graph.KERNELS/name).read_text() for name in KERNELS+HEADERS if (graph.KERNELS/name).exists()}
        files = plain
        if folder:
            spec = importlib.util.spec_from_file_location(f'rapidtt.u4_{folder.name}', folder/'chunk_expert_products.py')
            self.u4 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.u4)
            files = {file.name: file.read_text() for file in (folder/'kernels').iterdir()}
            if SIMULATED:                                               # for_the_simulator() has done this for the tree
                files['v41_chunk_expert_products_compute.cpp'] = files['v41_chunk_expert_products_compute.cpp'].replace('15u, unpack_dst_format[id],', '15u, 15u,')
        files = dict(files)
        for name, pairs in (change or {}).items():
            for old, new in pairs:
                if files[name].count(old) != 1:
                    raise ValueError(f'{name} has changed: {old}')
                files[name] = files[name].replace(old, new)
        self.places = {}
        for name in KERNELS:
            own = files[name]
            headers = {header: files[header] for header in HEADERS if f'"{header}"' in own}
            if own != plain[name] or any(text != plain.get(header) for header, text in headers.items()):
                revision = hashlib.sha256(''.join([own, *headers.values()]).encode()).hexdigest()[:8]
                place = places/revision
                place.mkdir(exist_ok=True)
                for file, text in ((name, own), *headers.items()):
                    (place/file).write_text(text)
                self.places[name] = str(place/name), '0x'+revision
        self.plain = graph._source

    def source(self, name):
        return self.places.get(name+'.cpp') or self.plain(name)

    def programs(self, batch, pages):
        """Into the graph of this batch."""
        with patch.object(graph, '_source', self.source), patch.object(self.u4, '_source', self.source), patch.object(self.u4, 'KERNELS', graph.KERNELS):
            self.u4.execute(batch, pages)


class Case(unittest.TestCase):
    cards, stopped = None, False

    @classmethod
    def setUpClass(cls):
        Case.cards or Case.open()

    @classmethod
    def open(cls):
        """One card for all tests of a module: they need the same weights."""
        unittest.addModuleCleanup(setattr, Case, 'cards', None)
        Case.cards = cards(trace_bytes=64 << 20)
        unittest.addModuleCleanup(cls.cards.close)
        cls.storage = Storage(NS(tt=cls.cards.tt, cards=[cls.cards.mesh], expert_set=NS(warm_packet=trits.PACKET), fetch=True), 0, 1)
        unittest.addModuleCleanup(cls.storage.close)
        cls.weights, (panels, terms) = Weights(cls.cards.tt, cls.cards.mesh), chunk_expert_products.caps(ROWS)
        unittest.addModuleCleanup(cls.weights.pages.close)
        cls.g = g = Graph(cls.storage, HUB, ROWS, [])
        with patch.object(chunk_expert_products, 'MAILBOX', 480):                          # behind the flags there is room for the notes of Costs
            chunk_expert_products.mailbox(g)
        cls.y, cls.mid, cls.rotated = g.empty(terms, HIDDEN), g.empty(panels*INNER//32, 512), g.bf16(ROWS, HIDDEN)
        cls.x = bf16(np.random.default_rng(4).standard_normal((ROWS, HIDDEN), 'f'))
        write(cls.rotated, (cls.x.view('I') >> 16).astype('H'))

    def setUp(self):
        if Case.stopped:
            self.skipTest('the card has stopped')
        if SIMULATED:
            for_the_simulator(self)
        self.places = Path(self.enterContext(tempfile.TemporaryDirectory()))

    @contextmanager
    def running(self):
        """Around what the card does: if it stands still, nothing else begins there."""
        try:
            yield
        except RuntimeError as exc:
            Case.stopped |= 'TIMEOUT' in str(exc)
            raise

    def versions(self):
        """The others by their names, and that of this tree."""
        folders = sorted((HERE/'versions').iterdir()) if (HERE/'versions').exists() else []
        return [*(Version(self.places, folder) for folder in folders), Version(self.places)]

    def graph(self, work, version):
        """A graph with the programs for this work."""
        q = Graph(self.storage, HUB, ROWS, [])
        self.addCleanup(q.close)
        version.programs(NS(q=q, y=self.y, mid=self.mid, rotated=self.rotated, jobs=q.const(work.words), twice=False, lots=None), self.weights.pages.meta)
        self.assertEqual([Path(desc.kernels[0].kernel_source).stem for _, _, desc in q.ops], ['v41_chunk_expert_lists', 'v41_chunk_expert_rows', 'v41_chunk_expert_products_io', 'v41_chunk_expert_products_io'])
        return q

    def run_once(self, q):
        split, pack, gate_up, down = q.ops              # each has a line of its own, by which the tables of tools/measure tell them apart
        split[0](*split[1:])
        pack[0](*pack[1:])
        gate_up[0](*gate_up[1:])
        down[0](*down[1:])

    def results(self, q, work):
        """[row of an expert, 5120] as words, and what the programs say of the work is right."""
        self.run_once(q)
        found = read(q.locals['jobs.work'])
        compact = sum(FORMS[e.letter][2] == 1 for e in work.experts)
        ram = sum(e.letter == 'd' for e in work.experts)
        self.assertEqual(found[0, 248:].tolist(), [work.panels, work.live, compact, len(work.experts), ram, 0, 0, SIGNATURE])
        self.assertFalse(read(q.locals['jobs.fault']).any())
        return read(self.y)[:work.live].copy()

    def plain(self, work, expert, some):
        """The answers of NumPy for some rows of an expert."""
        gate, up, down = (self.weights.values(*part) for part in expert.parts)
        x = self.x[expert.rows[some]]
        a, b = np.minimum(x @ gate.T, 10), np.clip(x @ up.T, -10, 10)
        h = a/(1+np.exp(-a))*b*work.coeff[expert.first:][some, None]
        if expert.parts[2][2] != 'bfp4':
            h = (h.reshape(len(h), -1, 32) @ expert_store.hadamard()).reshape(len(h), -1)
        return h @ down.T


@unittest.skipUnless(shutil.which('c++'), 'a C++ compiler')
class Schedule(unittest.TestCase):
    """What v41_chunk_expert_lists.cpp makes of the table of a dispatch, on the host."""
    BEFORE = '''
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
static char* l1;
static const uint64_t* tensors;
static uint32_t segments, core, cores;
struct Pages {
    uint64_t base; uint32_t bytes;
    uint64_t get_noc_addr(uint32_t page) const { return base+uint64_t(page)*bytes; }
};
inline Pages graph_mem(uint32_t i, uint32_t bytes) { return {tensors[i], bytes}; }
inline uint32_t graph_arg(uint32_t) { return segments; }
inline uint32_t graph_first() { return core; }
inline uint32_t graph_tasks() { return cores; }
inline uint32_t get_write_ptr(uint32_t) { return uintptr_t(l1); }
inline void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t n) { std::memcpy(reinterpret_cast<void*>(uintptr_t(to)), reinterpret_cast<void*>(from), n); }
inline void noc_async_write_one_packet(uint32_t from, uint64_t to, uint32_t n) { std::memcpy(reinterpret_cast<void*>(to), reinterpret_cast<void*>(uintptr_t(from)), n); }
inline void noc_async_read_barrier() {}
inline void noc_async_write_barrier() {}
inline void invalidate_l1_cache() {}
'''
    BEHIND = '''
extern "C" void run(const uint64_t* where, uint32_t most, uint32_t count) {
    if (!l1) l1 = static_cast<char*>(mmap(nullptr, 1<<20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    tensors = where; segments = most; cores = count;
    for (core = 0; core < cores; ++core) {
        std::memset(l1, 0xa5, 1<<20);
        kernel_main();
    }
}
'''

    @classmethod
    def setUpClass(cls):
        folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.panels, terms = chunk_expert_products.caps(ROWS)
        text = (graph.KERNELS/'v41_chunk_expert_lists.cpp').read_text().replace('#include "v41_graph.hpp"\n', '')
        (folder/'split.cpp').write_text(cls.BEFORE+text+cls.BEHIND)
        subprocess.run(['c++', '-std=c++20', '-O1', '-shared', '-fPIC', '-w', f'-DEXPERTS_PANELS={cls.panels}', f'-DEXPERTS_TERMS={terms}', f'-DCHUNK_ROWS={ROWS}',
                        str(folder/'split.cpp'), '-o', str(folder/'split.so')], check=True)
        cls.library = ctypes.CDLL(str(folder/'split.so'))
        cls.library.run.argtypes = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32

    def split(self, words, segments=4):
        """The four tables: addresses, slots, work, fault."""
        out = np.zeros((SLOTS, 16), 'I'), np.zeros((self.panels, 64), 'I'), np.zeros((11, 256), 'I'), np.zeros(16, 'I')
        self.library.run(np.array([a.ctypes.data for a in (words, *out)], 'Q').ctypes.data, segments, chunk_expert_products.SPLITTERS)
        return out

    def work(self, load, seed=0):
        return Work(load, NS(home=lambda letter, n: (*(64*(3*n+i+1) for i in range(3)), letter == 'd'), parts=lambda *_: None), seed)

    def jobs(self, work, tables):
        """{(gate, band): [(expert, first panel, panels, word)]}."""
        found = {}
        for page, words in enumerate(tables[2]):
            some = [(int(w) >> 19 & 255, int(w) & 511, 1+(int(w) >> 9 & 127), int(w)) for w in words[1:1+words[0]]]
            found[(True, page) if page < 6 else (False, page-6)] = some
        return found

    def check(self, load, seed=0):
        work = self.work(load, seed)
        address, slots, words, fault = tables = self.split(work.words)
        self.assertFalse(fault.any())
        compact = [FORMS[l][2] == 1 for l in load.forms]
        self.assertEqual(words[0, 248:].tolist(), [work.panels, work.live, sum(compact), len(load.rows), load.forms.count('d'), 0, 0, SIGNATURE])
        first = np.cumsum([0]+[e.panels for e in work.experts])
        for gate in True, False:
            seen = []
            for (g, _), jobs in self.jobs(work, tables).items():
                for expert, at, n, word in jobs if g == gate else ():
                    letter, begin = load.forms[expert], first[expert]
                    bits = FORMS[letter][2:]
                    self.assertTrue(begin <= at and at+n <= first[expert+1])
                    self.assertEqual((word >> 27 & 1, word >> 28 & 1, word >> 17 & 1, word >> 18 & 1, word >> 16 & 1),
                                     (compact[expert], letter == 'd', bits[not gate] != 4, bits[1] != 4, n == 2 and not compact[expert]))
                    self.assertTrue(letter != 'd' or n == work.experts[expert].panels, 'what comes from host RAM has one band')
                    seen += range(at, at+n)
            self.assertEqual(sorted(seen), list(range(work.panels)), 'every panel once')
        pairs, rows = work.words[SLOTS:].reshape(-1, 2), slots[:work.panels].reshape(-1, 2)
        want = np.full((32*work.panels, 2), (0, 0xffffffff), 'I')
        for e, begin in zip(work.experts, first):
            at, own = 32*begin, pairs[e.first:e.first+len(e.rows)]
            want[at:at+len(own)] = np.stack([own[:, 0], own[:, 1] | np.arange(e.first, e.first+len(own), dtype='I') << 16], 1)
        np.testing.assert_array_equal(rows, want)
        np.testing.assert_array_equal(address[:len(load.rows), :8], work.words[:len(load.rows), [0, 1, 2, 71, 72, 73, 79, 78]])
        return work, tables

    def test_every_panel_once(self):
        rng = np.random.default_rng(6)
        for load in LOADS:
            with self.subTest(load.name):
                self.check(load)
        for seed in range(60):
            n = int(rng.integers(1, SLOTS+1))
            rows = np.minimum(1+rng.pareto(rng.choice([.5, 1, 2]), n)*rng.choice([1, 10, 40]), ROWS).astype(int)
            while rows.sum() > 9216 or ((rows+31)//32).sum() > self.panels:
                rows = np.maximum(1, rows*3//4)
            with self.subTest(seed=seed, experts=n):
                self.check(NS(name='', rows=rows.tolist(), forms=''.join(rng.choice(list('crnwxhd'), n, p=[.4, .2, .1, .1, .05, .05, .1]))), seed)
        for rows in [1], [ROWS], [ROWS, ROWS, 1024], [32]*SLOTS, [33]*SLOTS, [1]*SLOTS, [48]*SLOTS, [300]*30:
            for letter in 'cwd':
                with self.subTest(rows=rows[:3], letter=letter):
                    self.check(NS(name='', rows=rows, forms=letter*len(rows)))

    def test_what_a_dispatch_never_writes(self):
        good = self.work(NS(name='', rows=[5, 70, 3], forms='cwd'))
        for job, word, value in (0, 4, 0), (0, 4, ROWS+1), (1, 3, 4), (1, 69, 3), (2, 71, 9), (0, 0, 0), (0, 1, 65), (0, 77, SLOTS+1), (0, 78, 64):
            words = good.words.copy()
            words[job, word] = value
            with self.subTest(job=job, word=word):
                self.assertEqual(self.split(words)[2][0, [248, 254, 255]].tolist(), [0, 1, SIGNATURE])
                self.assertFalse(self.split(words)[2][:, 0].any())
        for source in TOP_K*ROWS, 0xffffffff:
            for row in 0, 74, 77:
                words = good.words.copy()
                words[SLOTS:].reshape(-1, 2)[row, 1] = source
                self.assertEqual(self.split(words)[3].tolist(), [1]+[0]*15)


def digest(words):
    return hashlib.sha256(words).hexdigest()[:16]


class Answers(Case):
    def test_answers(self):
        """The same words as other versions have, and as the fixture says, which are those of all versions so far. A few rows are what NumPy says."""
        known, worst, first = json.loads((HERE/'fixtures/chunk_experts.json').read_text()).get('answers', {}), {}, {}
        for version in self.versions():
            for load in [*corners(), EVERY, *([] if SIMULATED else LOADS)]:
                if Case.stopped:
                    break
                with self.subTest(load.name, version=version.name), self.running():
                    work = Work(load, self.weights)
                    words = self.results(self.graph(work, version), work)
                    own = digest(words)
                    if load.name in first:
                        self.assertEqual(own, first[load.name], 'not the words of the first version')
                        continue
                    first[load.name] = own
                    print(f'{load.name}: {own}', flush=True)
                    for letter in dict.fromkeys(load.forms) if load not in LOADS or load is LOADS[0] else ():      # NumPy takes longer than the card
                        expert = max((e for e in work.experts if e.letter == letter), key=lambda e: e.panels)
                        some = np.unique(np.linspace(0, len(expert.rows)-1, 5).astype(int))
                        have, want = words[expert.first+some].view('f'), self.plain(work, expert, some)
                        error = float(np.sqrt(np.mean((have-want)**2)/np.mean(want**2)))
                        worst[letter] = max(worst.get(letter, 0), error)
                        self.assertLess(error, .005, f'{letter}: {expert.panels} panels')
                    if not SIMULATED:
                        self.assertEqual(own, known.get(load.name, own))
        print('the largest error of each form, against NumPy: '+', '.join(f'{k} {v:.5f}' for k, v in worst.items()), flush=True)


class Times(Case):
    def test_times(self):
        """Clocks of every program, for each version."""
        with self.running():
            versions, rows = self.versions(), []
            for load in [EVERY] if SIMULATED else LOADS:
                work, line = Work(load, self.weights), []
                for version in versions:
                    q = self.graph(work, version)
                    if SIMULATED:                                           # it knows no times
                        self.run_once(q)
                        continue
                    self.run_once(q)
                    recording = Recording(self.cards, lambda: self.run_once(q))
                    line.append(self.clocks(recording.run))
                    recording.close()
                if line:
                    us = np.array(line)/1350
                    rows += [[load.name if not i else '', version.name, *(f'{t:,.0f}' for t in (*some, some[2:].sum())), f'{100*(some[2:].sum()/us[0, 2:].sum()-1):+.1f}']
                             for i, (version, some) in enumerate(zip(versions, us))]
            if rows:
                print('us at 1,350 MHz. The last column: Gate and Up and Down together, against the first version, in %\n'+table(
                    ['load', 'version', 'v41_chunk_expert_lists', 'v41_chunk_expert_rows', 'Gate and Up', 'Down', 'both', '%'], rows, left=(0, 1)), flush=True)

    def clocks(self, run, times=40):
        """Of each program, the median."""
        for _ in range(4):
            run()
        with Listener(self.cards) as heard:
            for _ in range(times):
                run()
        (found,), kernels = heard.rows()
        steps = split(found, kernels, times)
        return np.median(steps[1:, :, 2]-steps[1:, :, 1], 0)


class Waits(Case):
    def test_waits(self):
        """Where the cores of each program are, for the two layers with the most to do on a card that reads host RAM and on another one (docs/measure.md)."""
        with self.running():
            for load in [EVERY] if SIMULATED else [max((x for x in LOADS if ('r' in x.forms) == ram), key=lambda x: sum(x.rows)) for ram in (True, False)]:
                q = self.graph(Work(load, self.weights), Version(self.places))
                self.run_once(q) if SIMULATED else measure.program(self.cards, load.name, lambda: self.run_once(q), times=120)


class Costs(Case):
    """How long each job takes in its band, from a copy of v41_chunk_expert_products_io.cpp in which every core notes when it has written the last tile of a job. The notes are behind the flags
    of the mailbox (chunk_expert_products.mailbox), which has more room here than in an engine."""
    AT, MOST = 960, 40                                                  # bytes from the beginning of the mailbox, and jobs of a band
    CLOCK = '*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)'
    NOTES = {'v41_chunk_expert_products_io.cpp': [
        ('    [[maybe_unused]] uint64_t bank_fence_addr[8];\n', f'''    [[maybe_unused]] uint64_t bank_fence_addr[8];
    uint16_t last_of[{MOST}];
    uint32_t known = 0u, over = 0u;
    auto* notes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + {AT}u);
    notes[0] = {CLOCK};
    auto note = [&]() {{
        while (over < known && last_of[over] <= q_head) notes[2u * ++over] = {CLOCK};
    }};
'''),
        ('        cb_pop_front(16, nt);\n    };\n', '        cb_pop_front(16, nt);\n        note();\n    };\n'),
        ('#if !GRAPH_SIDE\n        while (pending_cb23) {', '''#if GRAPH_SIDE
        notes[2u * t + 1u] = code;
        last_of[known++] = q_tail;
        note();
#endif
#if !GRAPH_SIDE
        while (pending_cb23) {''')]}

    def jobs(self, q, work, gate):
        """[(band, job, letter, panels, clocks, the end of the one before)] of a program that has run: the middle of the cores of the band."""
        notes, bands, out = read(self.storage.fixed[HUB]['jobs.cast'])[:, self.AT//4:], defaultdict(list), []
        for core in range(110):
            x, y = core % 11, core//11
            if x < (9 if gate else 10):
                bands[y//2].append(notes[core])
            elif gate and y < 9:
                bands[5].append(notes[core])
        for band, own in bands.items():
            own, at = np.array(own), 0.
            count = next((j for j in range(self.MOST) if not own[0, 2*j+2]), self.MOST)
            for j in range(count):
                self.assertEqual(len(set(own[:, 2*j+1])), 1, 'the cores of a band have the same jobs')
                code, end = int(own[0, 2*j+1]), float(np.median(own[:, 2*j+2]-own[:, 0]))
                panels = 2 if code >> 16 & 1 else 1+(code >> 9 & 127)
                out.append((band, code, work.experts[code >> 19 & 255].letter, panels, end-at, at))
                at = end
        return out

    def test_costs(self):
        with self.running():
            version, found, lines = Version(self.places, change=self.NOTES), [], []
            same = [NS(name=f'{n} x {p} panels, {letter}', forms=letter*n, rows=[32*p]*n) for letter in 'crnwd' for p in (1, 2, 4, 8, 16) for n in (30 if p < 16 else 15,)]
            for load in [EVERY] if SIMULATED else [*same, *LOADS]:
                work = Work(load, self.weights)
                q = self.graph(work, version)
                box = self.storage.fixed[HUB]['jobs.cast']
                for turn in range(1 if SIMULATED else 3):
                    for (fn, tensors, desc), gate in zip(q.ops, (None, None, True, False)):
                        if gate is not None:
                            words = read(box).copy()
                            words[:, self.AT//4:] = 0
                            write(box, words)
                        fn(tensors, desc)
                        self.cards.tt.synchronize_device(self.cards.mesh)
                        if gate is not None:
                            some = self.jobs(q, work, gate)
                            self.assertEqual(sum(p for _, _, _, p, *_ in some), work.panels)
                            found += [(load.name, turn, int(gate), *job) for job in some]
            if SIMULATED:
                return
            for gate in 1, 0:
                for letter in 'crnwd':
                    for real in False, True:
                        some = np.array([(p, t/1350) for name, _, g, _, _, l, p, t, _ in found if g == gate and l == letter and (' x ' in name) != real])
                        if len(some):
                            one, more = some[some[:, 0] == 1, 1], some[some[:, 0] > 1]
                            (each, fixed), *_ = np.linalg.lstsq(np.stack([more[:, 0], np.ones(len(more))], 1), more[:, 1], rcond=None)
                            lines.append(['Gate and Up' if gate else 'Down', letter, 'eight layers' if real else 'only such jobs', len(some), f'{np.mean(one):.1f}', f'{fixed:.1f}',
                                          f'{each:.1f}', f'{np.std(more[:, 1]-fixed-each*more[:, 0]):.1f}'])
            print('us of a job, the mean: with one panel, or else for the weights and for each panel\n'+table(
                ['', 'form', 'among', 'jobs', 'one panel', 'weights', 'a panel', 'off by'], lines, left=(0, 1, 2)), flush=True)
            lines = []
            for load in LOADS:
                for gate in 1, 0:
                    ends = defaultdict(list)
                    for name, turn, g, band, *_, t, at in found:
                        if name == load.name and g == gate:
                            ends[band, turn].append((at+t)/1350)
                    by = [np.median([max(v) for (b, _), v in ends.items() if b == band]) for band in sorted({b for b, _ in ends})]
                    lines.append([load.name, 'Gate and Up' if gate else 'Down', *(f'{t:,.0f}' for t in by), *['']*(6-len(by)), f'{max(by)/np.mean(by):.3f}'])
            print('us until each band is done\n'+table(['', '', *map(str, range(6)), 'longest / mean'], lines, left=(0, 1)), flush=True)
            print('JOBS '+base64.b85encode(zlib.compress(json.dumps([(n, t, g, b, c, l, p, round(d), round(a)) for n, t, g, b, c, l, p, d, a in found]).encode(), 9)).decode(), flush=True)


if __name__ == '__main__':
    unittest.main()
