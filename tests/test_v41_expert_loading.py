"""Loading the experts of a rank: homes, copies, replaceable homes and host RAM, and two ranks that wait for each other."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Barrier, Event
from time import sleep
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.v41 import expert_packets
from rapidtt.v41.expert_jobs import _bank
from rapidtt.v41.reference_experts import names
from rapidtt.v41.card_weights import Resident
from rapidtt.v41.expert_loading import ahead, coverage, counters, preload
from rapidtt.v41.expert_packets import LUT, PAGES, PITCH, TI, matrix_bytes

CARD, WIRE = (128, 128, 192), (64, 64, 128)     # bytes of Gate, Up and Down on a card and in host RAM
RANK = 1
HOMES = {(20, 1): 0, (20, 3): 1, (39, 5): 0}
SEEDS = {(20, 7), (3, 9)}
COPIES = {(20, 3): 0}


class Experts:
    """Stands for rocket.NativeStore. Every matrix has its own content, and another one for host RAM."""
    rocket, warm, mid = True, frozenset(), (1, 1)

    def __init__(self):
        self.parts = self.part = lambda layer, eid: CARD
        self.wire_parts = lambda layer, eid: WIRE
        self.wire_formats = lambda layer, eid: (2, 2) if (layer, eid) in HOMES else (TI, TI)
        self.bits = lambda layer, eid: 0x50
        self.wire_bits = lambda layer, eid: 0x50 if (layer, eid) in HOMES else 0xf0

    @staticmethod
    def image(layer, eid, role, size, ram):
        return np.full((size//64, 16), layer << 16 | eid << 4 | ram << 3 | role, np.uint32)

    def matrices(self, layer, eid):
        return [self.image(layer, eid, i, n, 0) for i, n in enumerate(CARD)]

    def compact(self, layer, eid):
        return [self.image(layer, eid, i, expert_packets.COMPACT//3, 2) for i in range(3)]

    def wire_matrices(self, layer, eid, out):
        for i, n in enumerate(WIRE):
            data, out = out[:n], out[n:]
            data[:] = self.image(layer, eid, i, n, 1).view('u1').ravel()
            yield data


def place(dev, rank, parts, permanent, meet):
    assert permanent == HOMES.keys() and len(parts) == 7680 and parts[20, 1] == CARD
    dev.mirror_targets = dict(COPIES)
    size = sum(CARD)
    return dict(HOMES), set(SEEDS), [(2+1)*size+len(SEEDS)*expert_packets.COMPACT, size], meet(7)


class Pages:
    """Stands for host_pages.WeightPages: segments of 1,024 experts."""
    def __init__(self, tt, card):
        self.card, self.chunks, self.log = card, [], []

    def reserve(self, sizes, *, segment_bytes):
        self.sizes = list(sizes)
        self.rooms = [np.empty(n, 'u1') for n in reversed(self.sizes)]

    def room(self):
        return self.rooms.pop()

    def add(self, data):
        self.chunks.append(data.tobytes())
        n = len(self.chunks)-1
        return n//1024, n % 1024*sum(WIRE)

    def finish(self):
        self.log.append('finish')
        self.meta = self.log

    def close(self):
        self.log.append('close')


class Borrowed:
    """Stands for expert_fetch.Fetch, and writes into the log of the pages that it reads."""
    def __init__(self, tt, card, log, segments):
        self.log = log
        log.append((card, segments))

    def close(self):
        self.log.append('given back')


class Loaded(unittest.TestCase):
    def setUp(self):
        for target, value in (('expert_loading.place', place), ('host_pages.WeightPages', Pages), ('expert_fetch.Fetch', Borrowed),
                              ('card_weights.card_budgets', lambda tt, cards: [1 << 30]*2),
                              ('card_weights.host_budget', lambda: 1 << 30)):
            self.enterContext(patch('rapidtt.v41.'+target, value))
        self.enterContext(patch.object(Resident, '_pin_projections', self.dense))

    @staticmethod
    def dense(dev, rank):
        dev.pinned.update({n: (1, 0, 0, 64*layer) for layer in range(20*rank, 20*rank+20) for n in names(layer, None)})

    def device(self, address=None):
        """A device without cards. address: what the allocator returns instead of the next free address."""
        def cards(dev, store, trace_bytes, chunked):
            dev.store, dev.cards, dev.tt, dev.constants = store, ['c0', 'c1'], NS(synchronize_device=Mock()), {}

        def pin(card, data):
            dev.memory.append((card, data))
            return 0x100000+64*len(dev.memory) if address is None else address
        store = NS(tensors={n: NS(kind=16) for layer in range(40) for n in names(layer, 0)})
        with patch('rapidtt.v41.card_weights.Blackhole.__init__', cards):
            dev = Resident(store, chunked=False)
        self.addCleanup(dev.workers.shutdown)
        dev.expert_set, dev.memory, dev.pin = Experts(), [], pin
        return dev


class HomeTests(Loaded):
    def test_every_expert_is_where_the_plan_says(self):
        dev = self.device()
        dev.preload(RANK)

        def content(card, addresses, key, form='matrices'):
            for address, want in zip(addresses, getattr(dev.expert_set, form)(*key), strict=True):
                where, data = dev.memory[(int(address)-0x100000)//64-1]
                self.assertEqual(where, card)
                np.testing.assert_array_equal(data, want)

        self.assertEqual((dev.on_card, dev.bank.keys()), (HOMES, HOMES.keys()))
        for key, card in HOMES.items():
            lane, *addresses = dev.plan.bank[key]
            self.assertEqual((lane, tuple(addresses)), ((card+1) | 0x50, dev.bank[key]))
            content(card, addresses, key)
        self.assertEqual(dev.mirror_bank.keys(), COPIES.keys())
        for key, card in COPIES.items():
            content(card, dev.mirror_bank[key], key)
        self.assertEqual({(layer, eid) for layer, rows in dev.panel_slots.items() for eid, *_ in rows}, SEEDS)
        for layer, rows in dev.panel_slots.items():
            for eid, *addresses in rows:
                content(0, addresses, (layer, eid), 'compact')

        # Everything that is not at home on a card is in host RAM, also what a replaceable home starts with.
        ram = sorted({(layer, eid) for layer in range(40) for eid in range(1, 384, 2)}-HOMES.keys())
        self.assertEqual(sorted(dev.ram), ram)
        self.assertEqual(dev.weight_pages.sizes, [sum(WIRE)]*len(ram))
        for n, key in enumerate(ram):
            segment, base = n//1024, n % 1024*sum(WIRE)
            self.assertEqual(dev.ram[key], (segment, base))
            np.testing.assert_array_equal(dev.plan.bank[key], [0xf1+(segment+1 << 8), base, base+64, base+128])
        for n in (0, 1023, 1024, ram.index((20, 7))):
            self.assertEqual(dev.weight_pages.chunks[n],
                             b''.join(Experts.image(*ram[n], role, size, 1).tobytes() for role, size in enumerate(WIRE)))
        self.assertEqual((dev.weight_pages.card, dev.weight_pages.log), ('c0', ['finish', ('c0', 1)]))

        # The dispatcher checks the same table again before it copies it to a card.
        for card in (0, 1):
            bank = _bank(NS(dev=dev, rank=RANK, layer=20, card=card, weights={}, const=np.copy)).reshape(384, 4)
            self.assertEqual([bank[e, 0] & 15 for e in (1, 3, 7)], [[2, 9, 5], [0, 9, 0]][card])

    def test_account(self):
        dev = self.device()
        dev.preload(RANK)
        plan = dev.stats()['placement']
        self.assertEqual(dev.used, plan['expert_bytes'])
        self.assertEqual(dev.host_used, plan['ram_bytes'])
        self.assertEqual((plan['experts'], plan['per_card'], plan['panel_slots'], plan['resident'], plan['mirrors']), (3, [2, 1], 2, 5, 1))
        self.assertEqual(plan['native_top'], 7)
        self.assertEqual((plan['mirror_bytes'], plan['ram_experts'], plan['ram_segments']), ([sum(CARD), 0], 7677, 1))
        self.assertTrue(dev.panel_cache)
        with patch('rapidtt.v41.expert_loading.place', lambda *a: (*place(*a)[:2], [0, 0], 0)), self.assertRaisesRegex(RuntimeError, 'differs from'):
            self.device().preload(RANK)

    def test_invalid_or_aliased_addresses_of_replaceable_homes(self):
        for address in (0, 63, 1 << 32, 64):            # 64: a legal one, but three times
            with self.subTest(address=address), self.assertRaisesRegex(ValueError, 'invalid panel slot'):
                self.device(address).preload(RANK)

    def test_too_little_host_ram_is_found_before_anything_is_loaded(self):
        for target, value, text in (('card_weights.host_budget', lambda: 7677*sum(WIRE)-1, 'the host has'),
                                    ('host_pages.MAX_SEGMENTS', 0, 'segments')):
            dev = self.device()
            with self.subTest(target=target), patch('rapidtt.v41.'+target, value), self.assertRaisesRegex(MemoryError, text):
                dev.preload(RANK)
            self.assertFalse(dev.memory or dev.weight_pages)

    def test_close_releases_the_pages_of_the_host_before_the_cards(self):
        """Cores beside the programs bring experts from these pages, as long as they are there."""
        dev = self.device()
        dev.preload(RANK)
        with patch('rapidtt.v41.card_weights.Blackhole.close', lambda dev, meet: dev.weight_pages.log.append(meet)):
            dev.close('cards')
        self.assertEqual(dev.weight_pages.log, ['finish', ('c0', 1), 'given back', 'close', 'cards'])
        self.assertFalse(dev.bank or dev.ram or dev.weights or dev.panel_slots)


class TwoRankTests(Loaded):
    def pair(self, left, right):
        """What preload raised on each rank."""
        queues = Queue(), Queue()
        tt = NS(distributed_context_barrier=Barrier(2, timeout=5).wait)

        def start(rank, dev):
            def recv(kind, layer, n, size):
                *header, data = queues[rank].get(timeout=5)
                self.assertEqual((*header, len(data)), (kind, layer, n, size))
                return data
            preload(NS(rank=rank, tt=tt, recv=recv, send=lambda *a: queues[1-rank].put(a)), dev)

        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(start, r, dev) for r, dev in enumerate((left, right))]
        self.assertTrue(all(q.empty() for q in queues))
        return [type(job.exception()) for job in jobs]

    def device(self, fail=None):
        """fail: before or after the ranks meet. Each has another line, and what it hears is that of both."""
        dev = super().device()
        dev.loads, dev.top = 0, None

        def load(rank, meet):
            if fail == 'before':
                raise OSError('bad file')
            dev.top = meet((384, 260)[rank])
            dev.loads += 1
            if fail == 'after':
                raise MemoryError
        dev.preload = load
        return dev

    def test_both_load_or_both_fail(self):
        none, os, memory, peer = type(None), OSError, MemoryError, RuntimeError
        for fails, errors, loads in (((None, None), [none, none], [1, 1]), (('before', None), [os, peer], [0, 0]),
                                     ((None, 'before'), [peer, os], [0, 0]), (('before', 'before'), [os, os], [0, 0]),
                                     (('after', None), [memory, peer], [1, 1]), (('after', 'after'), [memory, memory], [1, 1])):
            with self.subTest(fails=fails):
                devs = [self.device(f) for f in fails]
                self.assertEqual(self.pair(*devs), errors)
                self.assertEqual([d.loads for d in devs], loads)
                self.assertEqual([d.top for d in devs], [260 if n else None for n in loads])


class Sharing(unittest.TestCase):
    """Both hosts agree before either loads. Only packets that would otherwise be in the other host's RAM travel twice from disk."""
    pair = TwoRankTests.pair

    def test_offers(self):
        # Each host has eight experts per layer in RAM; the busiest six can have a second copy.
        def device(rank, spare, other, full=True):
            n = 40*8
            versions = [b'a', b'b']
            versions[1-rank] = other
            dev = NS(host_budget=(n+spare)*expert_packets.PACKED, prior=np.tile(np.arange(384)%16, (40, 1)), expert_set=NS(edition=versions.__getitem__))
            def load(r, meet):
                self.assertEqual(r, rank)
                meet(0)
                dev.extra = meet.share([(l, e) for l in range(40) for e in range(rank, 16, 2)], {(l, rank) for l in range(40 if full else 39)})
            dev.preload = load
            return dev

        with patch('rapidtt.v41.expert_loading.LAYOUT', NS(name='2x1', ranks=2)), patch('rapidtt.v41.expert_loading.PRECISION', NS(name='standard')):
            for left, right, helper in [((240, b'b'), (240, None), 0), ((239, b'b'), (240, None), None),
                                        ((240, b'x'), (240, None), None), ((240, b'b'), (250, b'a'), 1),
                                        ((240, b'b', False), (250, b'a'), None), ((0, b'b'), (10, b'a'), None)]:
                with self.subTest(left=left, right=right):
                    a, b = device(0, *left), device(1, *right)
                    self.assertEqual(self.pair(a, b), [type(None)]*2)
                    self.assertEqual((a.helper, b.helper), (helper, helper))
                    if helper is None:
                        self.assertFalse(a.extra or b.extra)
                    else:
                        selected = {(l, e) for l in range(40) for e in range(5-helper, 16, 2)}
                        self.assertEqual(a.offered, b.offered)
                        self.assertEqual(selected, a.offered)
                        self.assertEqual(a.extra, sorted(selected) if helper == 0 else [])
                        self.assertEqual(b.extra, sorted(selected) if helper == 1 else [])


class AheadTests(unittest.TestCase):
    """Two threads that work ahead of the one that has the cards."""
    def setUp(self):
        self.enterContext(patch('rapidtt.v41.expert_loading.os.cpu_count', return_value=2))
        self.begun, self.go = [], Event()

    def make(self, n):
        self.begun.append(n)
        self.go.wait(5)
        if n == 6:
            raise OSError('bad file')
        return n*n

    def test_in_order_and_not_too_far_ahead(self):
        self.go.set()
        taken = []
        made = ahead(self.make, (taken.append(n) or n for n in range(6)))
        self.assertEqual(taken, [])
        self.assertEqual((next(made), taken), (0, [0, 1, 2, 3]))
        self.assertEqual((next(made), taken), (1, [0, 1, 2, 3, 4]))
        self.assertEqual([*made], [4, 9, 16, 25])
        self.assertEqual([*ahead(self.make, ())], [])

    def test_a_failure_comes_in_its_turn(self):
        self.go.set()
        got = []
        with self.assertRaisesRegex(OSError, 'bad file'):
            for x in ahead(self.make, range(20)):
                got.append(x)
        self.assertEqual(got, [0, 1, 4, 9, 16, 25])
        self.assertLess(len(self.begun), 11)

    def test_close_waits_for_what_has_begun_and_drops_the_rest(self):
        made = ahead(self.make, range(20))
        with ThreadPoolExecutor(1) as other:
            first = other.submit(next, made)
            while len(self.begun) < 2:
                sleep(.001)
            self.go.set()
            self.assertEqual(first.result(5), 0)
        made.close()
        begun = len(self.begun)
        self.assertLessEqual(begun, 4)
        sleep(.01)
        self.assertEqual(len(self.begun), begun)


class ReportTests(unittest.TestCase):
    def test_coverage_exchanges_no_addresses(self):
        link = Mock(rank=0)
        bank = np.zeros((40, 384, 4), np.uintp)
        dev = NS(plan=NS(bank=bank))
        bank[1, 382, 0] = 0x8001
        bank[1, 382, 1:] = 0xffffffff
        self.assertIsNone(coverage(link, dev))
        payload = link.send.call_args.args[-1].tobytes()
        self.assertEqual(len(payload), 40*48)
        self.assertEqual(sum(payload), 64)
        link.rank = 1
        link.recv.return_value = payload
        bank.fill(0)
        bank[1, 383, 0] = 2
        mask = coverage(link, dev)
        self.assertEqual(mask[1, 11], 0xc0000000)
        self.assertEqual(np.count_nonzero(mask), 1)
        link.recv.return_value = bytes([0x55])*(40*48)
        bank[:, 1::2, 0] = 1
        self.assertIsNone(coverage(link, dev))  # Complete weights need no guard.

    def test_counters(self):
        def buf(*values):
            return NS(cpu=lambda: NS(to_numpy=lambda: np.array([values], np.uint32)))

        # jobs on cards, compact ones; then 64-bit words: jobs from RAM, their matrices TI/2/4, dictionaries; mirrors
        hub = buf(3, 1, 4, 0, 6, 0, 3, 0, 3, 0, 700, 0, 1, 2, 3, 4)
        leaf = buf(8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9)
        fixed = [{('supply.stats', 0): hub, ('panel.cache', 0): buf(0xffffffff, 1, 1, 0, 2, 3, 0),
                  ('panel.cache', 1): buf(2, 1, 1, 1, 4, 5, 1)},
                 {('supply.stats', 1): leaf, ('panel.cache', 0): object()}]
        report = counters(NS(fixed=fixed))
        self.assertEqual(report, dict(
            gddr_jobs=[3, 8], warm_jobs=[1, 2], ram_jobs=[4, 0], ram_matrices_ti_2_4=[[6, 3, 3], [0, 0, 0]],
            ram_payload_bytes=[6*matrix_bytes(TI)+3*matrix_bytes(2)+3*matrix_bytes(4), 0],
            ram_dma_bytes=[PAGES*(6*PITCH[TI]+3*PITCH[2]+3*PITCH[4])+700*LUT, 0], mirror_picks_moves=[1, 2, 3, 4],
            panel_hits=(1 << 32)+1, panel_fills=2, panel_bypasses=2,
            panel_evictions=1, panel_clock=6, panel_capacity=8, panel_discarded=1))
        fixed[0]['supply.stats', 0] = buf(3, 1, 4, 0, *[0]*12)
        with self.assertRaisesRegex(ValueError, 'incomplete rocket traffic'):
            counters(NS(fixed=fixed))
