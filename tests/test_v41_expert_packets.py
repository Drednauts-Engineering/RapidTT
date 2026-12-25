"""Rocket-specific checks of actual dispatch/LRU and byte accounting. And on a host: whether its experts are what they should be."""
from dataclasses import replace
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

from rapidtt.v41 import trits
from rapidtt.v41.graph import Storage
from rapidtt.v41.expert_loading import counters
from rapidtt.v41.expert_packets import CODE, LUT, PAGES, TI, NativeStore, card_only, matrix_bytes, native, swizzle
from rapidtt.spec import LAYOUT, MACHINE, MODEL, PRECISION, PRECISIONS
from rapidtt.spec.precision import load
from tests import test_v41_expert_products as fast
from tests.test_v41_expert_jobs import resident, store


def expert_device(*args, **kwargs):
    # Three native slots, including one wider BFP4 slot.
    formats = {5:1,7:2,9:4,11:1,13:1,15:2,17:4,19:1,21:4}
    dev = resident(panel_cache=True, expert_set=store(lambda e: (formats[e],)*2, parts=lambda l,e: (matrix_bytes(max(formats[e],2)),)*3))
    bits,parts = dev.expert_set.wire_bits,dev.expert_set.wire_parts
    for i,eid in enumerate(formats):
        n = parts(2,eid)[0]
        dev.ram[2,eid] = i,0
        dev.plan.bank[2,eid] = (1 | bits(2,eid) | (i+1)<<8, 0, n, 2*n)
    dev.panel_slots = {2: tuple((eid, *(0x10000000+(3*i+j)*0x800000 for j in range(3)))
                                for i,eid in enumerate((5,7,9)))}
    return dev


class RocketLRUTests(unittest.TestCase):
    batch = 6
    seeds = None
    replay = fast.DispatchCacheTests.replay

    @classmethod
    def setUpClass(cls):
        with patch.object(fast,'tfmt_device',expert_device):
            fast.DispatchCacheTests.setUpClass.__func__(cls)

    def setUp(self):
        with patch.object(fast,'tfmt_device',expert_device):
            fast.DispatchCacheTests.setUp(self)

    def test_mixed_capacities(self):
        self.assertEqual(self.state[656], 0x30)
        self.route[:,:6]=384
        self.route[0,:5]=[5,11,15,17,13]
        self.route[0,6:11]=[0x7fc10000,1,2,3,4]
        jobs=self.replay()
        np.testing.assert_array_equal(jobs[:5,69:71], [[1,1],[1,1],[2,2],[4,4],[1,1]])
        np.testing.assert_array_equal(jobs[0,:3],self.dest[0])
        np.testing.assert_array_equal(jobs[1,[72,73,79]],self.dest[1])
        np.testing.assert_array_equal(jobs[2,[72,73,79]],self.dest[2])
        np.testing.assert_array_equal(jobs[3:5,72:74],0)
        self.assertEqual(jobs[0,5],0x7fc10000)
        np.testing.assert_array_equal(self.state[:4],[1,2,2,2])
        class Stat:
            def cpu(x): return x
            def to_numpy(x): return self.stats[None]
        usage=counters(NS(fixed=[{('supply.stats',2):Stat()},{}],dev=expert_device()))
        self.assertEqual(usage['ram_matrices_ti_2_4'],[[6,3,3],[0,0,0]])
        self.assertEqual(usage['ram_dma_bytes'][0], 6*1440*1792+608*1024+3*(matrix_bytes(2)+matrix_bytes(4)))
        self.route[0,:5]=[5,11,17,384,384]
        jobs=self.replay()
        np.testing.assert_array_equal(jobs[1,:3],self.dest[1])
        np.testing.assert_array_equal(jobs[:2,69:72],[[1,1,0],[1,1,0]])
        np.testing.assert_array_equal(jobs[:3,17],np.arange(3))
        np.testing.assert_array_equal(jobs[2,[72,73,79]],self.dest[2])
        self.failed[0]=1
        self.route[:,12]=1
        jobs=self.replay()
        self.assertEqual(jobs[0,77],0)
        self.assertEqual(self.state[6],3)

    def test_rejects_invalid_bank_and_large_batch(self):
        dev=expert_device()
        self.panel.build(Storage(dev,1,16),batch=16)
        with self.assertRaisesRegex(ValueError,'1 to 16 rows'):
            self.panel.build(Storage(dev,1,17),batch=17)
        dev.plan.bank[2,5,0] ^= np.uintp(0x30)
        with self.assertRaisesRegex(ValueError,'wrong transport for expert 5'):
            self.panel.build(Storage(dev,1,6),batch=6)


class NativeTests(unittest.TestCase):
    def test_only_what_can_be_in_host_ram_needs_packets(self):
        """The experts with a BFP4 matrix are on cards only: the packed set can lack them. A busy one in BFP2 is as any other."""
        gate_up, down = np.full((2, 40, 384), 2)
        gate_up[17, 4] = down[17, [4, 6]] = 4
        store, n = NativeStore(replace(PRECISION, experts=(gate_up, down)), 0), matrix_bytes(TI)
        store.index[17, 'rank0'] = {str(e): dict(calib_rank=place) for e, place in ((0, 1), (4, 300), (6, 0), (8, 96), (10, 7))}
        store.converted['rank0'] = True
        self.assertEqual([store.wire_formats(17, e) for e in (4, 6)], [(4, 4), (2, 4)])                 # it is not even opened
        self.assertEqual(store.wire_parts(17, 6), (*[matrix_bytes(2)]*2, matrix_bytes(4)))
        store.wire[17] = {'0': dict(calib_rank=1, gu2=[TI, 0], dn2=[TI, 2*n]), '8': dict(calib_rank=96, gu2=[TI, 3*n]),
                          '10': dict(calib_rank=8, gu2=[TI, 0], dn2=[TI, 2*n])}
        self.assertEqual((store.wire_formats(17, 0), store.wire_parts(17, 0)), ((TI, TI), (n,)*3))
        with self.assertRaisesRegex(ValueError, 'inconsistent native/TI calibration order'):           # packed from another set
            store.wire_formats(17, 10)
        with self.assertRaisesRegex(ValueError, 'no valid dn2 packets of expert 17/8, which can be in host RAM'):
            store.wire_formats(17, 8)

    def test_a_host_with_a_part_of_the_converted_experts(self):
        """It needs those with BFP4 there. The pages of all others come from the packets, also if one is there with other formats."""
        gate_up, down = np.full((2, 40, 384), 2)
        gate_up[17, [4, 6]] = 4
        store = NativeStore(replace(PRECISION, experts=(gate_up, down)), 0)
        store.index[17, 'rank0'] = {'4': dict(calib_rank=3, gu4=[0, 1], dn2=[0, 1]), '8': dict(calib_rank=5, gu4=[0, 1], dn2=[0, 1])}
        store.converted['rank0'] = True
        self.assertEqual([store.has(17, e) for e in (0, 4, 6, 8)], [False, True, False, False])
        store.wire[17] = {'0': dict(calib_rank=1, gu2=[TI, 0], dn2=[TI, 0]), '8': dict(calib_rank=5, gu2=[TI, 0], dn2=[TI, 0])}
        store._native = lambda layer, eid: eid
        self.assertEqual([store.matrices(17, e) for e in (0, 8)], [0, 8])
        self.assertEqual(store.wire_formats(17, 8), (TI, TI))
        with self.assertRaisesRegex(ValueError, 'has no gu4 pages of expert 17/6, which the precision profile asks for'):
            store.matrices(17, 6)

    def test_swizzle(self):
        for k in (20,9):
            for bits in (2,4):
                pitch = matrix_bytes(bits)//1440
                raw = np.zeros((1440//k,k|1,pitch//4),'I')
                raw[:,:k,0] = np.arange(1440).reshape(-1,k)
                raw[:,:k,-1] = 0x7fc17fc1
                data = native(raw.reshape(-1,pitch//4),k)
                self.assertEqual(data.nbytes, matrix_bytes(bits))
                np.testing.assert_array_equal(np.sort(data[:,0]),np.arange(1440))
                np.testing.assert_array_equal(data[:,-1],0x7fc17fc1)
                np.testing.assert_array_equal(data[swizzle(k),0],np.arange(1440))
                for p,v in enumerate(data[:,0]):
                    s,b = divmod(int(v),k)
                    self.assertEqual(p,b*(1440//k)+8*(s//8)+(s+3*b+5)%8)
                if k == 20:
                    raw[0,20,0] = 1
                    with self.assertRaises(ValueError): native(raw,k)


@unittest.skipUnless(os.getenv('RAPIDTT_WEIGHTS'), 'needs the experts of a host')
class SetsOfThisHost(unittest.TestCase):
    """`bin/rapidtt python -m tests.on_cards tests.test_v41_expert_packets.SetsOfThisHost`, on each of both hosts."""
    def setUp(self):
        self.rank = next(r for r in range(LAYOUT.ranks) if (MACHINE.weights/PRECISION.source['experts']/f'rank{r}').is_dir())
        self.levels = [load(path, MODEL) for path in sorted(PRECISIONS.glob('*.json'))]

    def test_every_level_finds_every_expert(self):
        """What cannot be packed at some level is known (test_v41_step_homes). The packets of a layer follow each other in its file."""
        from tests.test_v41_step_homes import FALLBACK
        for precision in self.levels:
            store, whole = NativeStore(precision, self.rank), set()
            for layer in range(MODEL.depth):
                ends = set()
                for e in LAYOUT.experts(self.rank):
                    bits, forms = store.formats(layer, e), store.wire_formats(layer, e)
                    if card_only(*bits):
                        self.assertEqual(forms, bits)
                        continue
                    if forms != (TI, TI):
                        whole.add(layer*MODEL.moe.experts+e)
                    ends |= {(at, at+matrix_bytes(form)) for form, at in store._record(layer, e)}
                if ends:
                    self.assertLessEqual(max(ends)[1], len(store.stream[layer, f'rank{self.rank}']))
                    self.assertTrue(all(a[1] <= b[0] for a, b in zip(sorted(ends), sorted(ends)[1:])))
            self.assertEqual(whole, {i for i in FALLBACK if i % LAYOUT.ranks == self.rank}-{
                i for i in FALLBACK if card_only(*(t.flat[i] for t in precision.experts))})

    def test_packets_and_homes_have_the_numbers_of_the_pages(self):
        """Of two experts in every layer: from the packets and from the compact home come the pages of source.experts, bit for bit."""
        compact = next(p for p in self.levels if p.name == 'compact')
        pages, homes, rng = NativeStore(compact, self.rank), NativeStore(compact, self.rank), np.random.default_rng(self.rank)
        for layer in range(MODEL.depth):
            some = [e for e in LAYOUT.experts(self.rank) if pages.wire_formats(layer, e) == (TI, TI)]
            for e in (min(some, key=lambda e: pages.entry(layer, e)['calib_rank']), int(rng.choice(some))):
                homes.warm = {(layer, e)}
                for want, home, (form, at) in zip(pages.matrices(layer, e), homes.matrices(layer, e), pages._record(layer, e), strict=True):
                    want, home = want.view('u1').reshape(PAGES, -1), home.view('u1').reshape(PAGES+8, -1)
                    packets = np.array(pages._image(layer, e, at, form))
                    np.testing.assert_array_equal(trits.native(*trits.from_t1792(packets[:-LUT].reshape(PAGES, -1)), packets[-LUT:].view('<u4')), want)
                    np.testing.assert_array_equal(trits.native(*trits.decode(home[:PAGES]), home[-1, :LUT].copy().view('<u4')), want)


if __name__ == '__main__':
    unittest.main()
