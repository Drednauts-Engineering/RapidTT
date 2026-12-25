"""The experts of a chunk that come from host RAM a layer ahead (rapidtt/v41/chunk_expert_fetch.py).

    python3 -m unittest tests.test_v41_chunk_expert_fetch
    tools/sim 1 -m unittest tests.test_v41_chunk_expert_fetch.Programs
    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_expert_fetch.Programs"""
from copy import copy
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import chunk_expert_fetch, chunk_expert_jobs, expert_packets, weight_stream, chunk_expert_products
from rapidtt.v41.chunk_expert_fetch import EXPERTS, LAYERS, Lots, share, turns
from rapidtt.v41.chunk_views import Device, Scratch
from rapidtt.v41.expert_jobs import BROUGHT, _bank, _table
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.step_commands import Commands
from tests.test_v41_expert_fetch import LUT, MATRIX, PAGE, SIMULATED, WIRE, Fetched
from tests.test_v41_expert_jobs import resident, store
from tests.v41_expert_card import Card
from tests.v41_graph import execute

FORMATS = store(lambda eid: (1, 1), warm_packet=1920, parts=lambda layer, eid: (expert_packets.COMPACT//3,)*3)
TURNS = range(len(turns(0, 0)))         # of a layer on the first host


def homes(count, first=1 << 20):
    """The addresses of so many homes in GDDR."""
    size = expert_packets.COMPACT//3//8
    return [tuple(first+(3*i+k)*size for k in range(3)) for i in range(count)]


def world(rng, wanted, slots):
    """Experts in host RAM, so many for each layer, and replaceable homes: so many for each layer."""
    ram = {(layer, int(eid)) for layer in LAYERS for eid in rng.choice(EXPERTS, wanted(layer), replace=False)}
    there, given = homes(sum(slots.values())), {}
    for layer, count in slots.items():
        mine, there = there[:count], there[count:]
        given[layer] = tuple((2*i, *home) for i, home in enumerate(mine))
    return ram, given


class Shares(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(350)

    def test_every_expert_is_there_when_its_turn_comes(self):
        """The copies may come at once when somebody asks for them, or only when somebody waits. In both cases each turn of a layer finds its
        experts, through two chunks behind each other."""
        ram, slots = world(self.rng, lambda layer: self.rng.integers(300, 384), {layer: int(self.rng.integers(9, 65)) for layer in LAYERS})
        donors, lots = share(0, ram, slots)
        for (layer, turn), lot in lots.items():
            self.assertEqual(list(lot), sorted(e for l, e in ram if l == layer and e % LAYOUT.expert_shards == turns(0, layer)[turn]))
        for layer in LAYERS:
            places = [a for turn in TURNS for home in lots[layer, turn].values() for a in home]
            self.assertEqual(len(places), len(set(places)))
        lent = {a for layer in donors for _, *home in slots[layer] for a in home}
        for late in False, True:
            there, asked = {}, {}

            def post(layer, turn):
                asked[turn] = {a: (layer, eid, k) for eid, home in lots[layer, turn].items() for k, a in enumerate(home)}
                self.assertLessEqual(asked[turn].keys(), lent)
                if not late:
                    there.update(asked[turn])
            for turn in TURNS:
                post(0, turn)
            for chunk in range(2):
                for layer in LAYERS:
                    for turn in TURNS:
                        there.update(asked[turn])
                        for eid, home in lots[layer, turn].items():
                            self.assertEqual([there[a] for a in home], [(layer, eid, k) for k in range(3)])
                        if layer < LAYERS[-1] or not chunk:
                            post((layer+1) % len(LAYERS), turn)

    def test_few_layers_lend_their_homes(self):
        ram, slots = world(self.rng, lambda layer: 40, {3: 20, 5: 30, 8: 12, 9: 30})
        donors, lots = share(0, ram, slots)
        most = sum(max(len(lots[layer, turn]) for layer in LAYERS) for turn in TURNS)
        self.assertEqual(donors, [5, 9, 3, 8][:len(donors)])
        self.assertLess(sum(len(slots[layer]) for layer in donors[:-1]), most)
        self.assertGreaterEqual(sum(len(slots[layer]) for layer in donors), most)

    def test_too_few_homes(self):
        ram, slots = world(self.rng, lambda layer: 100, {3: 20, 5: 15})
        self.assertIsNone(share(0, ram, slots))
        self.assertIsNone(Lots.of(NS(rank=0, dev=NS(ram=ram, panel_slots=slots, fetch=NS()))))
        self.assertIsNone(Lots.of(NS(rank=0, dev=NS(ram={}, panel_slots={}))))

    def test_two_hosts(self):
        """Together they bring what the only one does, each the experts of its own shard."""
        ram, slots = world(self.rng, lambda layer: 200, {layer: 30 for layer in LAYERS})
        with patch.object(chunk_expert_fetch, 'LAYOUT', NS(expert_shards=2, first_shard=lambda layer: int(layer >= 20), shards_of=lambda rank: [rank])):
            both = [share(rank, ram, slots)[1] for rank in (0, 1)]
        with patch.object(chunk_expert_fetch, 'LAYOUT', NS(expert_shards=2, first_shard=lambda layer: int(layer >= 20), shards_of=lambda rank: [0, 1])):
            _, alone = share(0, ram, slots)
        for layer in LAYERS:
            self.assertEqual(sorted(e for lots in both for e in lots[layer, 0]), sorted(e for turn in (0, 1) for e in alone[layer, turn]))
            for rank, lots in enumerate(both):
                self.assertEqual({e % 2 for e in lots[layer, 0]}, {rank})


class Turns(unittest.TestCase):
    """Whose lots a chunk takes, and when somebody asks for those of the first layer."""
    def setUp(self):
        self.done = done = []

        def lots(name, **what):
            some = Lots.__new__(Lots)
            some.first, some.few = NS(submit=lambda: done.append(name)), {}
            vars(some).update(what)
            return some
        self.lots = lots('all', enough=1025, few={1024: lots('1024'), 512: lots('512')}, _empty=lambda own: done.append(['borrowed', 'returned'][own]))

    def test_a_prompt(self):
        """Two whole chunks and a short one. The homes stay borrowed until the end."""
        lots = self.lots
        lots.begin(None)
        lots.chunk(None, [(4096, None), (8192, 300)])
        self.assertIs(lots.now, lots)
        self.assertIs(lots.then, lots)
        lots.chunk(None, [(8192, 300)])
        self.assertIs(lots.then, lots.few[512])
        lots.chunk(300, ())
        self.assertIs(lots.now, lots.few[512])
        self.assertIsNone(lots.then)
        lots.give_back()
        self.assertEqual(self.done, ['borrowed', 'all', 'returned'])            # the programs of the chunks have asked for the rest
        lots.begin(513)
        lots.chunk(513, ())
        self.assertIs(lots.now, lots.few[1024])
        self.assertEqual(self.done[3:], ['borrowed', '1024'])

    def test_without_smaller_lots(self):
        self.lots.few.clear()
        self.lots.begin(300)
        self.lots.chunk(300, ())
        self.assertEqual((self.done, self.lots.now), ([], None))

    def test_who_is_among_the_few(self):
        """Those that the calibration uses most of the experts without a replaceable home of their own, in homes of the whole lots. A layer that lends
        its homes has none."""
        rng = np.random.default_rng(512)
        ram, slots = world(rng, lambda layer: 200, {layer: 30 for layer in LAYERS})
        donors, lots = share(0, ram, slots)
        dev = resident(expert_set=FORMATS, prior=rng.integers(1000, size=(MODEL.depth, EXPERTS)), panel_slots=slots)
        dev.ram.update({key: (0, 0) for key in ram})
        q = NS(dev=dev, rank=0, layer=0, const=np.copy, weights={})
        with patch.object(Lots, 'post'), patch('rapidtt.v41.expert_jobs._panel_cache', lambda q, _: q.weights.setdefault(('panel.cache', q.layer))):
            whole = Lots(q, donors, lots, 1025, {512: 7, 1024: 500})
        left_out = 0
        for (layer, turn), lot in lots.items():
            few, may = whole.few[512].lots[layer, turn], set(lot)-(set() if layer in donors else {eid for eid, *_ in slots[layer]})
            worst = min(dev.prior[layer, eid] for eid in few)
            self.assertEqual((len(few), set(few) <= may, set(few.values()) <= set(lot.values())), (7, True, True))
            self.assertLessEqual(max(dev.prior[layer, eid] for eid in may-set(few)), worst)
            self.assertEqual(set(whole.few[1024].lots[layer, turn]), may)
            left_out += len(lot)-len(may)
        self.assertGreater(left_out, len(LAYERS))
        self.assertFalse(whole.few[512].caches)


class Tables(unittest.TestCase):
    def test_brought(self):
        """The experts of host RAM have their homes in the table, and a mark. All others stay as they are."""
        dev, size = resident(expert_set=FORMATS), expert_packets.matrix_bytes(expert_packets.TI)
        ids = LAYOUT.experts(0)
        warm, cold = ids[0], ids[1:4]
        dev.plan.bank[2, warm] = 1 | 0xf0, 64, 128, 192
        for i, eid in enumerate(cold):
            dev.ram[2, eid] = 4, 3*i*size
            dev.plan.bank[2, eid] = 1 | 0xf0 | 5 << 8, *(3*i*size+k*size for k in range(3))
        g = NS(dev=dev, layer=2, card=HUB, rank=0)
        places = dict(zip(cold, homes(3)))
        plain, brought = (_table(g, dev.plan.bank[2], 0, some) for some in (None, places))
        np.testing.assert_array_equal(brought[cold], [(0xf0 | BROUGHT, *places[eid]) for eid in cold])
        plain[cold] = brought[cold] = 0
        np.testing.assert_array_equal(plain, brought)
        self.assertEqual(brought.any(1).sum(), 1)
        for wrong in (0, 64, 128), (64, 128), (64, 128, 200), (64, 128, 1 << 32):
            with self.assertRaisesRegex(ValueError, 'invalid homes'):
                _table(g, dev.plan.bank[2], 0, {**places, cold[1]: wrong})
        some = _table(g, dev.plan.bank[2], 0, dict(list(places.items())[1:]))           # nobody brings the first one: it stays where it was
        self.assertEqual([int(m) & 15 for m in some[cold, 0]], [5, BROUGHT, BROUGHT])


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Programs(Fetched):
    def engine(self, wanted, **how):
        """A hub with experts in host RAM, {layer: experts}, that has as many replaceable homes as Lots needs."""
        self.ram(sum(map(len, wanted.values())), segment=4)
        keys = [(layer, eid) for layer, some in wanted.items() for eid in some]
        most = sum(max(sum(e % 2 == turns(0, layer)[turn] for e in some) for layer, some in wanted.items()) for turn in TURNS)
        self.there = [self.homes(3) for _ in range(most+1)]
        dev = resident(tt=self.tt, cards=[self.mesh]*LAYOUT.cards, expert_set=FORMATS, panel_cache=True,
                       plan=NS(bank=np.zeros((MODEL.depth, EXPERTS, 4), np.uintp)))
        for i, key in enumerate(keys):
            segment, offset = i//4, i % 4*3*MATRIX
            dev.ram[key] = segment, offset
            dev.plan.bank[key] = 1 | 0xf0 | segment+1 << 8, offset, offset+MATRIX, offset+2*MATRIX
        self.number = {key: i for i, key in enumerate(keys)}
        # The first layer has one home, those behind it all that Lots needs.
        left, dev.panel_slots = list(enumerate(self.there)), {}
        for layer, some in wanted.items():
            mine = [eid for eid in some if eid % 2 == 0][:None if dev.panel_slots else 1][:len(left)]
            if mine:
                dev.panel_slots[layer] = tuple((eid, *self.addresses(i)) for eid, (i, _) in zip(mine, left))
                left = left[len(mine):]
        self.assertFalse(left, 'more even experts, please')
        dev.fetch = self.fetch(**how)
        q = Graph(Storage(dev, 0, 1), HUB, 4096, [])
        self.addCleanup(q.close)
        return q

    def addresses(self, i):
        return [t.buffer_address() for t in self.there[i]]

    def state(self, q, layer):
        return q.weights['panel.cache', layer].cpu().to_numpy()[0]

    def test_a_chunk(self):
        """Every layer finds its experts where its table says, and the copies of the next one are under way meanwhile. The programs are in the
        queue all at once. The numbers of the records begin again at 0 in between."""
        rng = np.random.default_rng(4096)
        counts = ((2, 1), (6, 2), (3, 1)) if SIMULATED else ((14, 10), (40, 25), (20, 11), (16, 24), (9, 8))       # even and odd experts
        wanted = {layer: sorted(2*int(eid)+odd for odd, n in enumerate(some) for eid in rng.choice(EXPERTS//2, n, replace=False))
                  for layer, some in enumerate(counts)}
        q = self.engine(wanted, first=2**32-20)
        lots = Lots(q, *share(0, q.dev.ram, q.dev.panel_slots))
        self.assertEqual(next(iter(lots.caches)), 1)            # the layer with the most homes
        self.assertNotIn(0, lots.caches)
        seen, layers, by_address = [], list(wanted), {t.buffer_address(): t for home in self.there for t in home}
        lots.borrow()
        self.assertEqual(self.state(q, 1)[5], 0)

        def commands(build):
            q.order, start = [], len(q.ops)
            build()
            order, q.order = q.order, []
            self.assertEqual(len(order), len(q.ops)-start)
            return Commands([q], order)

        def everything():
            for turn in TURNS:
                lots.post(q, 0, turn)
            for chunk in range(2):
                for layer in layers:
                    for turn in TURNS:
                        lots.wait(q, layer, turn)
                        for eid, home in lots.lots[layer, turn].items():
                            for k, address in enumerate(home):
                                out = q.empty(expert_packets.PAGES+8, PAGE//4)          # what a program finds there
                                q.copy(by_address[address], out)
                                seen.append(((layer, eid, k), out))
                        if layer < layers[-1] or not chunk:
                            lots.post(q, layers[(layer+1) % len(layers)], turn)
        commands(everything).submit()
        self.tt.synchronize_device(self.mesh)
        self.assertEqual(len(seen), 2*3*sum(sum(some[:len(TURNS)]) for some in counts))
        for (layer, eid, k), out in seen:
            self.is_matrix(out, 3*self.number[layer, eid]+k)
        self.assertFalse(lots.fault.cpu().to_numpy().any())
        lots.give_back()
        state, slots = self.state(q, 1), len(q.dev.panel_slots[1])
        self.assertEqual((state[5], set(state[19:16+4*slots:4]), state[272:272+EXPERTS].any()), (slots, {EXPERTS}, False))
        np.testing.assert_array_equal(state[16:16+4*slots].reshape(-1, 4)[:, :3], [home for _, *home in q.dev.panel_slots[1]])

    def is_matrix(self, home, matrix):
        got, wire = home.cpu().to_numpy().view('u1').reshape(expert_packets.PAGES+8, PAGE), self.data[matrix]
        self.assertTrue(np.array_equal(got[expert_packets.swizzle(expert_packets.WIDTHS[matrix % 3]), :WIRE], wire[:-LUT].reshape(expert_packets.PAGES, WIRE)))
        self.assertTrue((got[expert_packets.PAGES:, :LUT] == wire[-LUT:]).all())

    def test_what_does_not_come(self):
        """A record that is not possible: the program that waits for it ends at once, and tells the host."""
        q = self.engine({0: [2, 5], 1: [4, 6], 2: [4, 6]})
        lots = Lots(q, *share(0, q.dev.ram, q.dev.panel_slots))
        segment, _ = q.dev.ram[0, 2]
        q.dev.ram[0, 2] = segment, 1 << 30                      # behind the end of the segment
        bad = Lots(q, list(lots.caches), lots.lots)
        for turn in TURNS:
            bad.post(q, 0, turn)
            bad.wait(q, 0, turn)
        Commands([q], q.order).submit()
        self.assertEqual(bad.fault.cpu().to_numpy()[0, 0], 1)
        with self.assertRaisesRegex(RuntimeError, 'not in the RAM of the host'):
            bad.borrow()

    def test_nobody_has_asked(self):
        """A wait for a lot when the last request was for another one: the homes have the experts of that one, and the host learns it."""
        q = self.engine({0: [2, 5], 1: [4, 6, 7], 2: [4, 6, 9]})
        lots = Lots(q, *share(0, q.dev.ram, q.dev.panel_slots))

        def fault(layer, ask):
            q.order = []
            if ask:
                lots.post(q, layer, 0)
            lots.wait(q, layer, 0)
            self.assertEqual(len(q.order), 1+ask)
            Commands([q], q.order).submit()
            return int(lots.fault.cpu().to_numpy()[0, 0])
        self.assertEqual([fault(0, True), fault(0, False), fault(1, True)], [0, 0, 0])       # one may wait twice (chunk_experts_few.py: again)
        self.assertEqual(fault(2, False), 1)

    def test_tables(self):
        """The table of a shard has the homes that the lot of this shard goes to."""
        q = self.engine({0: [2, 6], 1: [4, 6, 8]})
        lots = Lots(q, *share(0, q.dev.ram, q.dev.panel_slots))
        for q.layer in 0, 1:
            table = _bank(q, 0, lots).cpu().to_numpy().reshape(EXPERTS, 4)
            self.assertIsNot(_bank(q, 0, lots), _bank(q, 0))
            found = {int(e): tuple(map(int, table[e, 1:])) for e in np.flatnonzero(table.any(1))}
            self.assertEqual(found, lots.lots[q.layer, turns(0, q.layer).index(0)])
            self.assertEqual({int(m) for m in table[list(found), 0]}, {0xf0 | BROUGHT})


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Weights(unittest.TestCase):
    """The programs of a chunk (chunk_expert_products.py) compute the same words with an expert from a compact home, from one where the packets are those of host RAM,
    and from host RAM itself."""
    ROWS = 700

    def test_every_place(self):
        rng, wanted = np.random.default_rng(1920), {2: .9, 4: .5, 6: .13, 8: .05, 10: .05, 12: .007}       # share of the rows
        card = Card(self, {0: dict.fromkeys(wanted, 'compact'), 1: dict.fromkeys(wanted, 'ram'), 2: dict.fromkeys(wanted, 'ram')})
        card.dev.fetch = NS()                           # so the programs know that some experts are brought
        self.places = {}
        for eid in wanted:
            self.places[eid] = [weight_stream.place(card.tt, card.device, self.brought(m)) for m in card.experts[eid]]
        ids = np.array([np.where(rng.random(self.ROWS) < share, eid, 1) for eid, share in wanted.items()], 'I').T
        route = np.zeros((4096, 32), 'I')
        route[self.ROWS:, 13] = 1                       # rows that do not exist
        route[:self.ROWS, :6], route[:self.ROWS, 6:12] = ids, rng.uniform(.1, 1, ids.shape).astype('f').view('I')
        x = (rng.standard_normal((4096, MODEL.hidden), 'f').view('I') >> 16).astype('H')
        want, *others = [self.results(card, layer, route, x) for layer in range(3)]
        self.assertTrue(np.isfinite(want.view('f')).all() and want.any(-1).all())
        for words in others:
            np.testing.assert_array_equal(words, want)

    def brought(self, matrix):
        """What v41_expert_fetch.cpp leaves of a matrix, in the place of its compact home."""
        pages = np.zeros((expert_packets.PAGES+8, PAGE), 'u1')
        pages[:expert_packets.PAGES, :WIRE], pages[expert_packets.PAGES:, :LUT] = matrix.packets, matrix.table.view('u1')
        return pages.view('<u4')

    def results(self, card, layer, route, x):
        """The words that all experts give for the rows that asked for them."""
        q = Graph(card.storage, HUB, 4096, [])
        self.addCleanup(q.close)
        q.layer, q.chunk_paged, q.panel_views, q.panel_shared, q.experts_later, q.tt = layer, True, True, {}, False, Device(q.tt)
        room, there = Scratch(q), np.isin(route[:, :6], list(self.places))
        pages = x.view('u1').reshape(-1, 8, 5, 2048).swapaxes(1, 2)             # rows of five pages, each in a bank of its own
        card.tt.copy_host_to_device_tensor(weight_stream.host_u32(card.tt, np.ascontiguousarray(pages).reshape(-1, 2048).view('<u4')), room.buffers[2])
        experts, more = chunk_expert_jobs.Expert(q, None, q.const(route)), copy(q)
        more.ops, more.order, more.locals = [], [], {key: q.locals[key] for key in ('scratch.mid', 'scratch.y', 'scratch.rotated', 'scratch.index')}
        lots = NS(homes=lambda *_: {eid: [t.buffer_address() for t in home] for eid, home in self.places.items()}, wait=lambda *_: None)
        experts.assign(False, chunk_expert_jobs.Expert(more, None, None), lots if layer == 2 else None)
        experts.stream(rotate=False)
        execute(q)
        jobs = experts.jobs.cpu().to_numpy()
        self.assertEqual(jobs[0, 77], len(self.places))
        self.assertEqual(set(jobs[:len(self.places), 72].tolist()), {0x42524754*(layer == 2)})
        work, index = (q.locals[key].cpu().to_numpy() for key in ('jobs.work', 'scratch.index'))
        self.assertEqual(work[0, 249:255].tolist(), [there.sum(), len(self.places), len(self.places), len(self.places)*(layer == 1), 0, 0])
        self.assertEqual(work[0, chunk_expert_products.LEFT], 0)           # one pass is enough
        self.assertFalse(q.locals['jobs.fault'].cpu().to_numpy().any())
        return experts.y.cpu().to_numpy()[index[:, 6:12][there]]


if __name__ == '__main__':
    unittest.main()
