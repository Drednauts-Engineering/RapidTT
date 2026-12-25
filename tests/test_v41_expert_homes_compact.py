"""Replaceable homes that hold compact experts (packets of TB1920, as the fixed compact homes do), although host RAM has them as T1792-I.

    tools/sim 1 -m unittest tests.test_v41_expert_homes_compact.Steps                  # the rest needs no card"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.spec import HUB, MODEL
from rapidtt.v41 import expert_jobs, expert_guess, chunk_expert_jobs, expert_packets, weight_stream, expert_loading, trits
from rapidtt.v41.expert_fetch import RECORDS
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests import test_v41_expert_replacement as panel, test_v41_expert_products as fast
from tests.v41_expert_card import NOBODY, TOP_K, Card, Hands

HERE, KERNELS = Path(__file__).resolve().parent, Path(weight_stream.KERNELS)
CXX = shutil.which('c++')


def packets(rng, n):
    """Pages as they come from host RAM: five weights in a byte, then the literal vector and the indices."""
    p = rng.integers(0, 256, (n, 1792), dtype='B')
    p[:, :1536] = rng.integers(0, 243, (n, 1536))
    return p


@unittest.skipUnless(sys.platform == 'linux' and CXX, 'a C++ compiler')
class Transcoder(unittest.TestCase):
    def test_the_program_of_the_sfpu(self):
        """On the model of its 32 lanes: a page gives the same mantissas as without a home to fill, and the packet that the store would
        make. 2,048 pages have every value of three weights in every place."""
        rng = np.random.default_rng(1920)
        p = np.concatenate([packets(rng, 2048), np.repeat(np.array([0, 121, 242], 'B')[:, None], 1792, 1)])
        page = rng.integers(0, 256, (len(p), 4096), dtype='B')              # of CB20: what is behind the packet does not matter
        page[:, :1792] = p
        text = (KERNELS/'v41_packet_sfpu.hpp').read_text()
        with tempfile.TemporaryDirectory() as folder:
            text = text[text.index('#ifdef TRISC_MATH\nnamespace trits {'):text.index('#include "v41_expert_short_pack.hpp"')]
            (Path(folder)/'trits_only.hpp').write_text(text)
            for arithmetic in 0, 1:
                exe = f'{folder}/sim{arithmetic}'
                subprocess.run([CXX, '-std=c++20', '-O2', '-DEP_FAST=262144', '-DEXPERT_FILL_TB=1', f'-DSHIFT_ARITHMETIC={arithmetic}',
                                '-I', str(KERNELS), '-I', folder, str(HERE/'tb_sfpu_sim.cpp'), '-o', exe], check=True)
                out = subprocess.run([exe], input=np.array([2, len(p)], '<u4').tobytes()+page.tobytes(),
                                     stdout=subprocess.PIPE, check=True).stdout
                got = np.frombuffer(out[:-8], 'B').reshape(len(p), -1)
                np.testing.assert_array_equal(got[:, :2048], trits.from_t1792(p)[0].view('B').reshape(len(p), -1))
                np.testing.assert_array_equal(got[:, 2048:], trits.transcode(p).view('B').reshape(len(p), -1)[:, :trits.INDEX])
                self.assertEqual(int.from_bytes(out[-8:], 'little'), 862+98)


@unittest.skipUnless(sys.platform == 'linux' and CXX, 'a C++ compiler')
class Movers(fast.HostModel):
    """The movers and the compute kernel of all workers on three threads (tests/tfmt_ep_host.cpp). The model compares every packet and
    dictionary that they leave in the homes, besides all weights that the products get."""
    warm, fills = 2, True

    def jobs(self, *kinds):
        """A job for each of these: a home that is 'native', 'wide' (BFP4) or 'compact', or an expert from host RAM, which fills a home
        ('fill') or none ('ram'), or whose packets are not all there ('lost'), or whom other cores bring to its home ('brought'), or do not
        ('refused')."""
        form = dict(native=(2, 2, 0), wide=(4, 4, 0), compact=(1, 1, 0), ram=(1, 1, 1), fill=(1, 1, 2), lost=(1, 1, 4), brought=(1, 1, 5),
                    refused=(1, 1, 6))
        return [(*form[kind], 1, [i % self.batch], [0x3f800000]) for i, kind in enumerate(kinds)]

    def test_fills(self):
        for self.batch in 6, 8, 1, 3:
            for seed, kinds in enumerate((
                    ['fill'], ['fill']*6, ['compact', 'fill', 'native', 'fill', 'compact', 'ram'], ['ram', 'compact'],
                    ['fill', 'wide', 'lost', 'fill', 'compact', 'compact', 'fill', 'ram', 'fill', 'native'])):
                with self.subTest(rows=self.batch, jobs=kinds):
                    self.run_model(self.batch, self.jobs(*kinds[:6*self.batch]), cold=True, seed=seed)


class MoversAside(Movers):
    """With cores that bring the experts beside the program (kernels/v41_expert_fetch.hpp). In the model a matrix comes to its home while this program asks for
    it, and nothing but noise is there before."""
    aside = NS(places=[(12, 4+k) for k in range(3)], arrivals=0x2000)

    def test_brought(self):
        for self.batch in 6, 8, 1, 3:
            for seed, kinds in enumerate((
                    ['brought'], ['brought']*8, ['compact', 'brought', 'native', 'brought', 'compact', 'ram'],
                    ['brought', 'wide', 'lost', 'brought', 'compact', 'compact', 'brought', 'ram', 'brought', 'native']+['brought']*12,
                    ['refused', 'native', 'refused', 'compact'])):
                with self.subTest(rows=self.batch, jobs=kinds):
                    self.run_model(self.batch, self.jobs(*kinds[:6*self.batch]), cold=True, seed=seed)


class Dispatchers:
    """A layer with a home for each of the experts 5 and 7. 9 and 11 are in host RAM only. All are compact there."""
    HIT, MISS, LATE = 5, 9, 11
    count = 2               # homes
    fills = True            # an expert that comes from host RAM gets the home of one that nobody asks for

    def setUp(self):
        size, formats = expert_packets.matrix_bytes(expert_packets.TI), expert_packets.CODE[expert_packets.TI]*0x50
        self.dev = dev = panel.device(self.count)
        dev.expert_set = panel.test_v41_expert_jobs.store(lambda eid: (1, 1), warm_packet=trits.PACKET,
                                                    parts=lambda layer, eid: (expert_packets.matrix_bytes(2),)*3)
        bank = dev.plan.bank[2]
        bank[[1, 3], 0] = 1 | formats, 2 | formats
        for i, eid in enumerate(range(5, MODEL.moe.experts, 2)):
            dev.ram[2, eid] = i // 64, i % 64*3*size
            bank[eid] = 1 | formats | i//64+1 << 8, *(i % 64*3*size+k*size for k in range(3))
        self.homes = [s[1:] for s in dev.panel_slots[2]]
        self.flag = self.build()

    def compile(self, name, defines):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/'api/dataflow').mkdir(parents=True)
        (folder/'api/dataflow/dataflow_api.h').touch()
        source = panel._KERNEL.replace('#include "v41_expert_jobs.cpp"', f'inline void invalidate_l1_cache() {{}}\n#include "{name}.cpp"')
        subprocess.run([CXX, '-std=c++20', '-O1', '-shared', '-fPIC', '-I', folder, '-I', KERNELS,
                        *(f'-D{k}={v}' for k, v in defines.items()), '-x', 'c++', '-', '-o', folder/'dispatch.so'],
                       input=source, text=True, check=True)
        self.library = panel.ct.CDLL(str(folder/'dispatch.so'))
        kernel = self.library.run
        kernel.argtypes = [panel.ct.c_void_p, panel.ct.c_void_p, panel.ct.c_uint32, panel.ct.c_uint32]
        return kernel

    def replay(self, *experts):
        """The jobs {expert: words} of a step in which every row uses these experts."""
        route = self.tensors[0]
        route[:, :6] = MODEL.moe.experts
        route[:, :len(experts)] = experts
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in self.tensors], np.uintp)
        args = np.asarray([*range(64, 64*len(self.tensors)+1, 64), *self.args], 'I')
        self.assertEqual(self.kernel(edges.ctypes.data, args.ctypes.data, len(args), self.scratch), 0)
        return self.jobs[:self.jobs[0, 77]].copy()

    def test_hits_and_misses(self):
        formats, segment, targets = [69, 70], 71, [72, 73, 79]
        parts = -(-self.rows//8) if self.rows <= 16 else 1          # jobs of an expert that all rows use
        jobs = self.replay(self.HIT, self.MISS)
        self.assertEqual(len(jobs), 2*parts)
        self.assertTrue((jobs[:, formats] == 1).all())              # wherever they come from
        here, there = jobs[jobs[:, segment] == 0], jobs[jobs[:, segment] != 0]
        self.assertEqual((len(here), len(there)), (parts, parts))
        np.testing.assert_array_equal(here[:, :3], [self.homes[0]]*parts)
        self.assertFalse(here[:, [*targets, 78]].any())
        filling = there[there[:, 78] != 0]
        self.assertEqual(filling[:, [*targets, 78]].tolist(), [[*self.homes[1], self.flag]] if self.fills else [])
        self.assertFalse(there[there[:, 78] == 0][:, targets].any())
        # hits, fills, bypasses, evictions
        self.assertEqual(self.state[:4].tolist(), [1, 1, 0, 1] if self.fills else [1, 0, 1, 0])
        self.assertEqual(self.state[16:24].reshape(2, 4)[:, 3].tolist(), [self.HIT, self.MISS if self.fills else 7])
        self.assertEqual(self.stats[:2].tolist(), [parts, parts])   # compact experts on the card are counted apart
        # The next one asks for both, and for one more. Nobody whom it uses leaves.
        jobs = self.replay(self.MISS, self.HIT, self.LATE)
        self.assertEqual((jobs[:, segment] != 0).sum(), parts*(1 if self.fills else 2))
        self.assertFalse(jobs[:, 78].any())
        for home in self.homes[:1+self.fills]:
            self.assertEqual((jobs[:, :3] == home).all(1).sum(), parts)


@unittest.skipUnless(CXX, 'a C++ compiler')
class StepDispatcher(Dispatchers, unittest.TestCase):
    rows = 6

    def build(self):
        self.tensors, op, self.jobs = panel.build(Storage(self.dev, 1, 16), batch=self.rows)
        self.defines = op['defines']
        self.kernel, self.args, self.scratch = self.compile('v41_expert_jobs', op['defines']), op['args'], op['scratch']
        self.stats, self.state, _ = [t[0] for t in self.tensors[-3:]]
        return 64*len(self.tensors)


class GuessWindow(unittest.TestCase):
    @unittest.skipUnless(expert_jobs.PRECISION.name == 'compact' and expert_jobs.LAYOUT.name == '1x2', 'two cards, compact')
    def test_two_cards_compact(self):
        for layer in range(MODEL.depth):
            for batch in (1, 6, 7, 8, 9):
                self.assertEqual(expert_guess.experts(NS(layer=layer, batch=batch)), 2 if batch in (7, 8) else 0)

    def test_budget(self):
        from rapidtt.spec.layout import Layout
        for ranks, cards, ordinary, search in ((1,1,3,3), (1,2,2,2), (2,1,0,2), (2,2,0,0)):
            layout = Layout(MODEL, ranks, cards)
            with patch.object(expert_guess, 'LAYOUT', layout), patch.object(expert_jobs, 'LAYOUT', layout), \
                    patch.object(expert_jobs, 'GUESSING', layout.shards <= 2):
                for batch in (1, 6, 7, 8, 9):
                    for layer in range(40):
                        expected = search if layer in (2,8,14,20,24,28,32,36) else ordinary
                        count = expert_guess.experts(NS(layer=layer, batch=batch))
                        self.assertEqual(count, expected if batch in (7, 8) else 0)


@unittest.skipUnless(CXX, 'a C++ compiler')
class SharedMisses(unittest.TestCase):
    """Run both hubs' lists of misses and their dispatch kernels. Chunks keep using only the home shard."""
    compile = Dispatchers.compile

    def launch(self, tensors, op):
        kernel = self.compile('v41_expert_jobs', op['defines'])
        if 'RAPIDTT_ASIDE' in op['defines']:
            box = np.zeros((4, RECORDS*4+32), 'I')
            self.library.lend.argtypes = [panel.ct.c_void_p, panel.ct.c_size_t]
            self.library.lend(box.ctypes.data, box[0].nbytes)
        else:
            box = None
        table = [*tensors, *op.get('also', ())]
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in table], np.uintp)
        args = np.asarray([*range(64, 64*len(tensors)+1, 64), *op.get('args', ())], 'I')
        def run():
            if box is not None:
                box.fill(0)   # all the preceding copies are over
            self.assertEqual(kernel(edges.ctypes.data, args.ctypes.data, len(args), op['scratch']), 0)
        return run

    @unittest.skipUnless(os.getenv('RAPIDTT_TTNN') and expert_jobs.LAYOUT.name == '2x1', 'one hub on each host')
    def test_move_an_odd_expert(self):
        from tests.v41_graph import execute
        card = Card(self, {0: dict.fromkeys([2,4,1,3,5], 'ram')})
        card.replaceable(0,[2,4])
        card.dev.helper, card.dev.offered, card.dev.fetch = 0, {(0,i) for i in (1,3,5)}, Hands(card)
        other = np.zeros((1,16),'I')
        other[0,0] = (1<<1) | (1<<3) | (1<<5)
        # Three odd misses and none even: compute expert 1 locally, along with the two hits.
        info = np.zeros((8,32),'I')
        info[:,:6] = [1,2,3,4,5,9]
        g = Graph(card.storage,HUB,8,[])
        self.addCleanup(g.close)
        g.layer = 0
        misses = g.empty(1,16), g.const(other)
        expert_jobs.gaps(g,misses[0])
        _, x, mid, y, index = panel.test_v41_expert_jobs.inputs(8, lambda shape: g.empty(*shape))
        expert_jobs.dispatch(g,g.const(info),x,mid,y,index,misses=misses)
        execute(g)
        self.assertEqual(misses[0].cpu().to_numpy()[0,0], other[0,0])
        self.assertEqual((index.cpu().to_numpy()[:,:6] < 48).tolist(), [[True,True,False,True,False,False]]*8)

    def test_each_id_has_one_card_only(self):
        from rapidtt.spec.layout import Layout
        self.enterContext(patch.object(expert_jobs, 'LAYOUT', Layout(MODEL, 2, 1)))
        self.enterContext(patch.object(expert_jobs, 'GUESSING', True))
        rng = np.random.default_rng(32)
        class Line(np.ndarray):
            def buffer_address(self): return 64*(11+self.side)
        for helper in (0, 1):
            shared = set(range(1-helper, 60, 2))
            lines = [np.zeros((1, 16), 'I').view(Line) for i in range(2)]
            lines[0].side, lines[1].side = 0, 1
            actions = []
            for rank in range(2):
                dev = panel.test_v41_expert_jobs.resident(panel_cache=True, helper=helper, offered={(2,e) for e in shared},
                       expert_set=panel.test_v41_expert_jobs.store(lambda e: (1,1), parts=lambda l,e: (expert_packets.matrix_bytes(2),)*3, warm_packet=trits.PACKET),
                       fetch=NS(queue=64, places=[(12, 4+k) for k in range(3)]))
                dev.panel_slots[2] = tuple((rank+2*i, *(0x10000000+(3*i+j)*0x800000 for j in range(3))) for i in range(24))
                for e in set(range(rank, 384, 2)) | shared:
                    n = expert_packets.matrix_bytes(1)
                    seg, off = e//64, (e%64)*3*n
                    dev.ram[2,e] = seg, off
                    dev.plan.bank[2,e] = (0xf1 | (seg+1)<<8, off, off+n, off+2*n)
                st = Storage(dev, rank, 16)
                tensors, op, _ = panel.build(st, misses=lines)
                normal = panel.build(st)[0][1].reshape(-1,4)
                self.assertFalse(normal[1-rank::2].any())
                g = NS(dev=dev, layer=2, card=0, rank=rank, weights=st.fixed[0], const=np.copy, op=Mock())
                expert_jobs.gaps(g, lines[rank])
                actions.append((self.launch(g.op.call_args.args[1], g.op.call_args.kwargs), self.launch(tensors, op), tensors))
            for step in range(150):
                route = np.stack([rng.choice(128, 6, replace=False) for _ in range(8)])
                if step == 0:
                    # The cold side has guessed its first shared expert. It must not move while the three records are still on their way.
                    rank = 1-helper
                    guessed = rank+48
                    route[:] = np.arange(guessed, guessed+12, 2)
                    state = actions[rank][2][8][0]
                    state[19], state[272+rank], state[272+guessed] = MODEL.moe.experts, 0, 1
                    state[expert_jobs._PANEL_WORDS:][:2] = guessed+1, 1
                ids = list(dict.fromkeys(route.ravel().tolist()))
                loads = [0,0]
                for rank, (gaps, _, t) in enumerate(actions):
                    if step == 5: t[9][0,0] = 1            # an unsuccessful earlier fill
                    t[0][:,:6] = route
                    gaps()
                cold = [np.unpackbits(x.view('B'), bitorder='little') for x in lines]
                if step == 0:
                    self.assertFalse(cold[1-helper][guessed])
                picked, rest = {}, []
                for e in ids:
                    side = e%2
                    if cold[side][e]:
                        if e in shared and not cold[helper][e]:
                            side = helper
                        else:
                            loads[side] += 1
                            if e in shared: rest.append(e)
                    picked[e] = side
                for e in rest[:max(0,(loads[1-helper]-loads[helper])//2)]: picked[e] = helper
                for rank, (_, dispatch, t) in enumerate(actions):
                    dispatch()
                    np.testing.assert_equal(t[5][:,:6] < 48, np.array([[picked[e] == rank for e in row] for row in route]))
                if step == 0:
                    self.assertEqual(state[8], 1)  # one right guess
                    self.assertEqual(picked[guessed], 1-helper)


class WideStepDispatcher(StepDispatcher):
    rows = 16


class WhoLeaves(StepDispatcher):
    """Whoever needs a home gets that of the expert whose uses count least, where a use counts .93 times as much with every step behind it."""
    count = 12
    test_hits_and_misses = None

    def test_who_leaves(self):
        rng, half = np.random.default_rng(93), 13/128                   # kernels/v41_expert_worth.hpp
        some = np.arange(5, 5+2*40, 2)
        for begin in 0, (1 << 25)//13-100:                              # and where the numbers go round
            self.setUp()
            self.state[4] = begin
            sums, left, least = np.zeros(MODEL.moe.experts), 0, 0
            for step in range(300):
                # Some experts are in demand for a while, and others come once.
                likely = 1/(1+(np.arange(40)+7*(step//60)) % 40)
                asked = rng.choice(some, rng.integers(1, 7), replace=False, p=likely/likely.sum())
                before = self.state[16:272].reshape(64, 4)[:self.count, 3].copy()
                self.replay(*asked)
                after = self.state[16:272].reshape(64, 4)[:self.count, 3]
                sums *= 2**-half
                gone, here = before[before != after], np.setdiff1d(after, asked)
                self.assertFalse(set(gone) & set(asked))
                self.assertLessEqual(set(asked), set(after))
                if len(gone) and len(here):
                    self.assertLessEqual(sums[gone].max(), 1.03*sums[here].min())
                    left += len(gone)
                    least += np.count_nonzero(sums[gone] < sums[here].min())
                sums[asked] += 1
            self.assertGreater(left, 200)
            self.assertGreater(least, .95*left)


class AsideDispatcher(Dispatchers, unittest.TestCase):
    """With cores that bring the experts beside the programs (kernels/v41_expert_fetch.hpp): the ones that get a home are told to them."""
    CORES, RING = 3, RECORDS
    rows = 6

    def build(self):
        self.dev.fetch = NS(queue=64, places=[(12, 4+k) for k in range(self.CORES)])
        flag = StepDispatcher.build(self)
        self.boxes = np.zeros((self.CORES+1, self.RING*4+32), 'I')      # the last one belongs to nobody
        lend = self.library.lend
        lend.argtypes = [panel.ct.c_void_p, panel.ct.c_size_t]
        lend(self.boxes.ctypes.data, self.boxes[0].nbytes)
        return flag

    def bring(self, first, jobs):
        """The records behind the first ones, for the jobs of a step that bring somebody."""
        n, (gate, down) = len(jobs), jobs[:, [28, 29]].T
        np.testing.assert_array_equal(gate, first+2*np.arange(n))
        np.testing.assert_array_equal(down, first+2*n+np.arange(n))
        np.testing.assert_array_equal(self.boxes[:self.CORES, self.RING*4], first+3*n)
        self.assertFalse(self.boxes[-1].any())
        rings = self.boxes[:self.CORES, :self.RING*4].reshape(self.CORES, -1, 4)
        return rings[:, np.arange(first, first+3*n) % self.RING]

    def test_hits_and_misses(self):
        """The rest is as without them."""
        self.assertEqual(self.defines['RAPIDTT_ASIDE'], '3')
        super().test_hits_and_misses()

    def test_who_comes(self):
        size = expert_packets.matrix_bytes(expert_packets.TI)
        for first in 0, 3, self.RING-2, 2**32-self.RING-2:
            with self.subTest(first=first):
                self.setUp()
                self.boxes[:self.CORES, self.RING*4] = first
                self.boxes[0, self.RING*4+16:][:self.CORES] = [first, first-1 & 2**32-1, first-3 & 2**32-1]     # how far each of them is
                jobs = self.replay(self.HIT, self.MISS)
                parts = -(-self.rows//8)
                here, coming = jobs[jobs[:, 71] == 0], jobs[jobs[:, 71] == 256]
                self.assertEqual((len(here), len(coming), len(jobs)), (parts, 1, 2*parts))
                np.testing.assert_array_equal(here[:, :3], [self.homes[0]]*parts)
                # The addresses are those of the home, which the program fills again with what it makes of the packets.
                for words in [0, 1, 2], [72, 73, 79]:
                    self.assertEqual(coming[0, words].tolist(), list(self.homes[1]))
                self.assertEqual(coming[0, 78], self.flag)
                segment, base = self.dev.ram[2, self.MISS]
                for records in self.bring(first, coming):
                    self.assertEqual(records.tolist(), [[segment+1, base+k*size, home, blocks]
                                                        for k, (home, blocks) in enumerate(zip(self.homes[1], expert_packets.WIDTHS))])
                # The jobs of an expert that more than eight rows use read host RAM themselves, but for the first one.
                rest = jobs[(jobs[:, 71] != 0) & (jobs[:, 71] != 256)]
                self.assertEqual(rest[:, 71].tolist(), [segment+1]*(parts-1))
                self.assertFalse(rest[:, [28, 29, 72, 73, 78, 79]].any())
                # A matrix that they bring has one dictionary. The others read it with every stripe.
                self.assertEqual(self.stats[[2, 4, 10]].tolist(), [parts, 3*parts, 3+(parts-1)*(2*72+160)])

    def test_others_come_first(self):
        """One of the cores has more than the records of one expert to do: the program reads host RAM itself, and fills the home."""
        self.boxes[:self.CORES, self.RING*4] = 7
        self.boxes[0, self.RING*4+16:][:self.CORES] = 7, 3, 7
        boxes = self.boxes.copy()
        jobs, parts = self.replay(self.MISS), -(-self.rows//8)
        segment, base = self.dev.ram[2, self.MISS]
        size = expert_packets.matrix_bytes(expert_packets.TI)
        self.assertEqual(jobs[:, [0, 1, 2, 71]].tolist(), [[base, base+size, base+2*size, segment+1]]*parts)
        self.assertEqual(jobs[:, [72, 73, 78, 79]].tolist(), [[*self.homes[0][:2], self.flag, self.homes[0][2]], *[[0]*4]*(parts-1)])
        self.assertEqual(self.stats[[2, 4, 10]].tolist(), [parts, 3*parts, parts*(2*72+160)])
        np.testing.assert_array_equal(self.boxes, boxes)

    def test_both_homes(self):
        """Two experts come at once: the matrices of Gate and Up of both go first. The next step needs nobody."""
        jobs = self.replay(self.MISS, self.LATE)
        coming = jobs[jobs[:, 71] == 256]
        self.assertEqual(len(coming), 2)
        records = self.bring(0, coming)[0]
        self.assertEqual(records[:, 3].tolist(), [20]*4+[9]*2)
        self.assertEqual(records[:, 2].tolist(), [*self.homes[0][:2], *self.homes[1][:2], self.homes[0][2], self.homes[1][2]])
        boxes = self.boxes.copy()
        jobs = self.replay(self.LATE, self.MISS)
        self.assertFalse(jobs[:, 71].any())
        np.testing.assert_array_equal(self.boxes, boxes)


@unittest.skipUnless(CXX, 'a C++ compiler')
class TemporaryHomes(Dispatchers, unittest.TestCase):
    rows = 8
    CORES, RING = AsideDispatcher.CORES, RECORDS
    bring = AsideDispatcher.bring

    def build(self):
        self.temp = [0x30000000+0x800000*i for i in range(3)]
        slots = {2: list(self.dev.panel_slots[2]) + [(13, *self.temp)], 3: [(17, 1, 2, 3)]}
        self.dev.transient = expert_loading.transient(slots, count=1)
        self.assertEqual(slots[2], list(self.dev.panel_slots[2]))
        return AsideDispatcher.build(self)

    def test_admission(self):
        # Even a visitor all eight rows need does not displace a more popular expert. A second visit tips the balance.
        self.state[4] = 30
        self.state[272+7] = (31*13+450) << 7 | 2
        first = self.replay(self.HIT, self.MISS)
        np.testing.assert_array_equal(first[1, :3], self.temp)
        self.assertEqual(self.state[23], 7)
        again = self.replay(self.HIT, self.MISS)
        np.testing.assert_array_equal(again[1, :3], self.homes[1])
        self.assertEqual(self.state[23], self.MISS)
        self.assertEqual(tuple(self.state[:4]), (2, 1, 1, 1))

    def test_temporary(self):
        self.assertEqual(self.defines['RAPIDTT_TRANSIENT'], '1')
        # Every permanent home is busy. One temporary home is available. Even the temporary visitor gets a score, not an owner entry.
        jobs = self.replay(self.HIT, 7, self.MISS, self.LATE)
        visitors = jobs[jobs[:, 71] == 256]
        self.assertEqual(len(visitors), 1)
        np.testing.assert_array_equal(visitors[0, :3], self.temp)
        self.assertFalse(visitors[0, 78:].any())
        np.testing.assert_array_equal(self.bring(0, visitors)[0, :, 2], self.temp)
        self.assertEqual(tuple(self.state[:4]), (2, 0, 2, 0))
        self.assertEqual(self.state[272+self.MISS] & 127, 0)
        self.assertNotEqual(self.state[272+self.MISS] >> 7, 0)
        # A chunk ahead of us: even temporary visitors do not lengthen the queue.
        self.boxes[:, self.RING*4] += 100
        jobs = self.replay(self.HIT, 7, self.MISS)
        self.assertFalse((jobs[:, 71] == 256).any())
        self.assertTrue((self.boxes[:self.CORES, self.RING*4] == 103).all())


class WideAsideDispatcher(AsideDispatcher):
    rows = 16


class Foresight(AsideDispatcher):
    """Before a step some experts are guessed (kernels/v41_expert_guess.cpp), and the borrowed cores begin to bring them."""
    count = 12
    test_hits_and_misses = test_who_comes = test_both_homes = test_others_come_first = None

    def build(self):
        for place in (expert_jobs, 'GUESSING', True), (expert_guess, 'experts', lambda rows: 3):     # as on one or two cards, with any rows
            guessing = patch.object(*place)
            guessing.start()
            self.addCleanup(guessing.stop)
        flag = super().build()
        self.dispatch = self.library
        self.guesses = np.zeros((self.rows, 32), 'I')
        weights = {('dispatch.bank', 2): self.tensors[1], ('panel.cache', 2): self.tensors[-2], ('panel.failed', 2): self.tensors[-1],
                   ('vec_mfpu', 'blk.2.ffn_gate_inp.foresee'): None}
        g = NS(batch=self.rows, card=HUB, rank=1, dev=self.dev, layer=2, weights=weights, op=Mock(), input=Mock())
        with patch.object(expert_guess, 'project') as router:
            expert_guess.append(g, 'x', self.guesses)
        self.assertEqual(router.call_args.args[1:4], ('x', 'blk.2.ffn_gate_inp.foresee', self.guesses))
        (name, tensors, args), op = g.op.call_args
        kernel = self.compile(name, op['defines'])
        self.library.lend.argtypes = [panel.ct.c_void_p, panel.ct.c_size_t]
        self.library.lend(self.boxes.ctypes.data, self.boxes[0].nbytes)
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in tensors], np.uintp)
        words = np.asarray([64, 128, 192, *args], 'I')
        self.guess = lambda: self.assertEqual(kernel(edges.ctypes.data, words.ctypes.data, len(words), op['scratch']), 0)
        self.most = int(op['defines']['FORESEE'])
        return flag

    def arrive(self, number):
        """All records before this one are in their homes; two of the cores may be further."""
        self.boxes[0, self.RING*4+16:self.RING*4+19] = number, *np.random.default_rng(number).integers(number, self.posted()+1, 2)

    def posted(self):
        return int(self.boxes[0, self.RING*4])

    def follow(self, before):
        """The records from this one on. Nobody writes to a home while another record for it is on its way."""
        for n in range(before, self.posted()):
            segment, offset, home, blocks = self.boxes[0, 4*(n % self.RING):4*(n % self.RING)+4].tolist()
            self.assertLessEqual(self.last.get(home, -1), self.boxes[0, self.RING*4+16], 'two records for one home are on their way')
            self.last[home], self.record[n] = n+1, (segment, offset, home, blocks)

    def test_a_long_time(self):
        rng, size = np.random.default_rng(1224), expert_packets.matrix_bytes(expert_packets.TI)
        some = np.arange(5, 5+2*40, 2)
        places = {eid: [(self.dev.ram[2, eid][0]+1, self.dev.ram[2, eid][1]+k*size, blocks) for k, blocks in enumerate(expert_packets.WIDTHS)] for eid in map(int, some)}
        self.last, self.record = {}, {}
        done, content = {tuple(home): 'seed' for home in self.homes}, {}
        for i, home in enumerate(self.homes):
            content[tuple(home)] = 5+2*i, True                          # who is there, and whether the packets are compact
        self.boxes[:self.CORES, self.RING*4], self.boxes[0, self.RING*4+16:self.RING*4+19] = 0, 0
        asked = right = alone = 0
        for step in range(1500):
            likely = 1/(1+(np.arange(40)+7*(step//60)) % 40)
            real = rng.choice(some, rng.integers(1, 7), replace=False, p=likely/likely.sum())
            guess = np.unique(np.r_[rng.choice(real, rng.integers(0, len(real)+1), replace=False), rng.choice(some, rng.integers(0, 3))])[:6]
            self.guesses[:] = MODEL.moe.experts
            guess, coeff = rng.permutation(guess), rng.random(len(guess)).astype('f')
            self.guesses[:, :len(guess)], self.guesses[:, 6:6+len(guess)] = guess, coeff.view('I')
            self.guesses[:, 12] = 0
            likeliest = guess[np.argsort(-coeff)].tolist()
            absent = [e for e in likeliest if e not in [who for who, _ in content.values()]]
            before = self.posted()
            self.guess()
            np.testing.assert_array_equal(self.boxes[:self.CORES, :self.RING*4+1], np.broadcast_to(self.boxes[0, :self.RING*4+1], (self.CORES, self.RING*4+1)))
            self.assertLessEqual(self.posted()-before, 3*self.most)
            self.assertEqual((self.posted()-before) % 3, 0)
            self.follow(before)
            came = []
            for n in range(before, self.posted(), 3):                   # an expert that is likely, and was not there
                home = tuple(self.record[n+k][2] for k in range(3))
                eid = next(e for e, what in places.items() if what[0][:2] == self.record[n][:2])
                self.assertIn(eid, guess)
                self.assertEqual([(*self.record[n+k][:2], self.record[n+k][3]) for k in range(3)], places[eid])
                self.assertNotIn(eid, [who for who, _ in content.values()])
                self.assertNotIn(content[home][0], guess)
                content[home] = eid, False
                came.append(eid)
                asked += 1
            self.assertEqual(came, absent[:len(came)])                  # the ones that the rows would take most from
            self.arrive(int(rng.integers(self.boxes[0, self.RING*4+16], self.posted()+1)))
            before = self.posted()
            jobs = self.replay(*real)
            self.follow(before)
            need, used = 0, set()
            for job in jobs:
                where, eid = tuple(job[:3].tolist()), None
                if job[71] == 0:                                        # compact, and nobody writes there
                    eid, compact = content[where]
                    self.assertTrue(compact)
                    self.assertLessEqual(self.last.get(where[0], 0), self.boxes[0, self.RING*4+16])
                elif job[71] == 256:
                    first = [int(job[28]), int(job[28])+1, int(job[29])]
                    self.assertEqual((job[78], *job[[72, 73, 79]]), (self.flag, *where))
                    if content[where][1] or first[0] >= before:         # it comes now
                        eid = next(e for e, what in places.items() if what[0][:2] == self.record[first[0]][:2])
                        self.assertEqual([(*self.record[n][:2], self.record[n][3]) for n in first], places[eid])
                        self.assertEqual([self.record[n][2] for n in first], list(where))
                    else:                                               # it was guessed: these records, or some that are there already
                        eid = content[where][0]
                        right += 1
                        self.assertTrue([self.last[home] for home in where] == [n+1 for n in first] or
                                        max(self.last[home] for home in where) <= self.boxes[0, self.RING*4+16] and first[-1] < self.boxes[0, self.RING*4+16])
                    need = max(need, first[-1]+1)
                else:                                                   # the program reads it itself: too many others come first, or nobody could leave
                    eid = next(e for e, what in places.items() if what[0][:2] == (int(job[71]), int(job[0])))
                    alone += 1
                    if not job[78]:
                        self.assertIn(eid, real)
                        continue
                    where = tuple(job[[72, 73, 79]].tolist())
                    self.assertLessEqual(self.last.get(where[0], 0), self.boxes[0, self.RING*4+16])
                self.assertNotIn(where, used)
                used.add(where)
                content[where] = eid, True
                self.assertIn(eid, real)
            self.assertEqual(len({who for who, _ in content.values()}), len(content))
            self.arrive(int(rng.integers(max(need, int(self.boxes[0, self.RING*4+16])), self.posted()+1)))      # the program has waited for these
        self.assertEqual(self.state[[7, 8]].tolist(), [asked, right])
        self.assertGreater(right, 300)
        self.assertGreater(asked, right+100)
        self.assertGreater(alone, 100)


@unittest.skipUnless(CXX, 'a C++ compiler')
class ChunkDispatcher(Dispatchers, unittest.TestCase):
    """The prefill takes the experts that are in compact homes, but puts none there."""
    rows, fills = 1024, False

    def build(self):
        g = NS(batch=self.rows, card=HUB, rank=1, dev=self.dev, layer=2, weights={}, const=np.copy, op=Mock(),
               experts_later=False, temp=lambda key, n, w: np.zeros((n, w), 'I'))
        rows, x, results = (np.zeros((self.rows, w), 'I') for w in (32, 16, 16))
        self.jobs = chunk_expert_jobs.dispatch(g, rows, x, x, results, np.zeros((self.rows, 16), 'I'), False)
        (name, self.tensors), op = g.op.call_args
        self.kernel, self.args, self.scratch = self.compile(name, op['defines']), op['args'], op['scratch']
        self.stats, self.state, _ = [t[0] for t in self.tensors[-3:]]
        return 64*len(self.tensors)

    def test_who_leaves_next(self):
        """This is for the steps to say: a chunk uses nearly everybody."""
        before = self.state[4:].copy()
        self.replay(self.HIT, self.MISS)
        np.testing.assert_array_equal(self.state[4:], before)


NATIVE, COMPACT, REPLACED = LAYERS = range(3)               # native pages, compact homes, and host RAM behind replaceable homes
POISON = 0x7fc17fc1                                         # the results of an expert whose weights did not come


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Steps(unittest.TestCase):
    """The same rows and weights in three layers give the same bits, whether an expert comes from host RAM, fills a home on the way, or is
    there."""
    def setUp(self):
        self.rng, everyone = np.random.default_rng(1920), range(2, 12, 2)
        self.card = Card(self, {layer: dict.fromkeys(everyone, form) for layer, form in zip(LAYERS, ('bfp2', 'compact', 'ram'))})
        self.card.replaceable(REPLACED, [2, 4])

    def step(self, rows, *experts, broken=False):
        """A step with these experts: the first one for all rows, the others for some of them. Returns the counters of the homes, and who is
        there."""
        ids = np.full((rows, TOP_K), NOBODY)
        for slot, eid in enumerate(experts):
            ids[self.rng.permutation(rows)[:rows if not slot else max(1, rows//3)], slot] = eid
        x, coeff = self.rng.standard_normal((rows, 5120), 'f'), self.rng.uniform(.05, .9, (rows, TOP_K)).astype('f')
        results = [self.card.run(layer, x, ids, coeff) for layer in LAYERS]
        here = ids != NOBODY
        self.assertTrue(np.isfinite(results[NATIVE][here].view('f')).all())
        for layer in LAYERS[1:]:
            for r, slot in zip(*np.nonzero(here)):
                with self.subTest(experts=experts, layer=layer, row=int(r), expert=int(ids[r, slot])):
                    lost = broken and layer == REPLACED and ids[r, slot] in broken
                    np.testing.assert_array_equal(results[layer][r, slot], POISON if lost else results[NATIVE][r, slot])
        if not broken:
            return self.card.inside(REPLACED)

    def play(self, rows):
        for experts, counts, owners in (((6, 2), (1, 1, 0, 1), [2, 6]),         # 6 comes and takes the home of 4
                                        ((6, 2), (3, 1, 0, 1), [2, 6]),         # now it is there
                                        ((8, 6, 10), (4, 2, 1, 2), [8, 6]),     # 8 replaces 2, and nobody can go for 10
                                        ((8, 4), (5, 3, 1, 3), [8, 4])):
            state, there = self.step(rows, *experts)
            self.assertEqual((tuple(state[:4]), there), (counts, owners))

    def test_1_row(self):
        self.play(1)

    def test_6_rows(self):
        self.play(6)

    def test_8_rows(self):
        self.play(8)

    def test_16_rows(self):
        """The first expert of each step has two jobs. If it comes from host RAM, one of them fills the home."""
        self.play(16)

    def test_what_did_not_come(self):
        """An expert that could not be read gives no results, and no later step takes its home for good."""
        meta = self.card.dev.weight_pages.meta
        good = meta.cpu().to_numpy().copy()
        bad = good.copy()
        bad[:, 3] = 64                                      # the length of the segments
        self.card.tt.copy_host_to_device_tensor(host_u32(self.card.tt, bad), meta)
        self.step(6, 6, 2, broken={6})
        self.assertEqual(self.card.storage.fixed[HUB]['panel.failed', REPLACED].cpu().to_numpy()[0, 0], 1)
        self.card.tt.copy_host_to_device_tensor(host_u32(self.card.tt, good), meta)
        state, there = self.step(6, 6, 2)
        self.assertEqual((state[2], state[6], sorted(there)), (0, 2, [2, 6]))
        self.step(6, 6, 2)


class StepsAside(Steps):
    """The same if others bring the experts to the compact homes (tests/v41_expert_card.py: Hands)."""
    def setUp(self):
        super().setUp()
        self.card.dev.fetch = self.hands = Hands(self.card, taken=2**32-5)      # the ring and the count begin again in the middle of a step

    def play(self, rows):
        super().play(rows)
        self.assertEqual(self.hands.taken, 2**32-5+3*3 & 2**32-1)

    test_what_did_not_come = None                       # they have the lengths of the segments themselves


class StepsForeseen(StepsAside):
    """The same if some of the experts have been guessed before (rapidtt/v41/expert_guess.py): what the programs compute with a guess, while it comes and later."""
    def setUp(self):
        for place in (expert_jobs, 'GUESSING', True), (expert_guess, 'experts', lambda rows: 3):
            guessing = patch.object(*place)
            guessing.start()
            self.addCleanup(guessing.stop)
        super().setUp()

    def test_transient(self):
        # Use the last tensor triple as scratch. Hands can write it, but it must never appear as a hit. The first visit crosses the ring wrap.
        self.card.replaceable(REPLACED, [2, 4, 6])
        dev = self.card.dev
        dev.transient = expert_loading.transient(dev.panel_slots, count=1)
        for who in (6, 8, 6):
            state, owners = self.step(8, 2, 4, who)
            self.assertEqual(owners, [2, 4, MODEL.moe.experts])
        self.assertEqual(state[:4], [6, 0, 3, 0])
        self.assertEqual(self.hands.taken, 4)

    def guess(self, rows, *experts, there):
        """The router has guessed that every row wants these. there: they have come before the next step begins."""
        routes = np.zeros((rows, 32), 'I')
        routes[:, :TOP_K] = NOBODY
        routes[:, :len(experts)] = experts
        g = Graph(self.card.storage, HUB, rows, [])
        g.layer, g.input = REPLACED, lambda name: None
        g.weights['vec_mfpu', f'blk.{REPLACED}.ffn_gate_inp.foresee'] = None
        with patch.object(expert_guess, 'project'):
            expert_guess.append(g, None, g.const(routes))
        tensors, program = g.beside
        self.card.tt.generic_op(tensors, program)
        self.card.tt.synchronize_device(self.card.device)
        g.close()
        if there:
            self.hands.work(REPLACED)

    test_16_rows = None                                 # a guess is for a tile of rows

    def play(self, rows):
        for guessed, there, experts, owners in (((6,), False, (6, 2), {2, 6}),              # 6 is on its way to a home when the step begins
                                                ((8,), True, (2,), {2}),                    # 8 has come for nothing, ...
                                                ((), True, (8, 2), {2, 8}),                 # ... but it is still there
                                                ((), True, (8, 2), {2, 8}),                 # now with compact packets
                                                ((10, 4), False, (10, 4), {4, 10})):
            if guessed:
                self.guess(rows, *guessed, there=there)
            ids = np.full((rows, TOP_K), NOBODY)
            ids[:, :len(experts)] = experts
            x, coeff = self.rng.standard_normal((rows, 5120), 'f'), self.rng.uniform(.05, .9, (rows, TOP_K)).astype('f')
            want, got = (self.card.run(layer, x, ids, coeff) for layer in (NATIVE, REPLACED))
            self.assertTrue(np.isfinite(want[ids != NOBODY].view('f')).all())
            np.testing.assert_array_equal(got[ids != NOBODY], want[ids != NOBODY])
            self.assertEqual(set(self.card.inside(REPLACED)[1])-{MODEL.moe.experts}, owners)
        self.assertEqual(self.card.storage.fixed[HUB]['panel.cache', REPLACED].cpu().to_numpy()[0, 7:9].tolist(), [4, 4])


if __name__ == '__main__':
    unittest.main()
