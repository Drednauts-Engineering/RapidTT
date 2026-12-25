"""The expert planner (expert_homes.py): its budgets, the homes it gives in both production configurations, what it refuses."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from rapidtt import placement, run
from rapidtt.spec import ACTIVE, HUB, LAYOUT, MACHINE, MODEL, PRECISIONS, machine
from rapidtt.spec.layout import Layout
from rapidtt.spec.precision import load
from rapidtt.v41 import kv_plan, expert_packets, expert_homes
from tests import test_v41_step_homes as x

# Bytes that the reserves leave for experts on the cards, [rank][card]
FREE = ((30090742784, 31173536768), (26917043200, 28757617664))


def mib(rows):
    return [[round(b/(1 << 20), 2) for b in row] for row in rows]


class Configured(unittest.TestCase):
    chunked = False

    def setUp(self):
        self.addCleanup(kv_plan.configure)
        kv_plan.configure()                                # decode: one sequence of 1M

    def serving(self):
        kv_plan.configure_paged(8, 2 << 20)
        self.chunked = True


EXAMPLE = x.ROOT/'config/machines/example-2x2.json'           # two hosts with two P150A each


class MachineProfile(unittest.TestCase):
    def test_the_examples(self):
        """One host with one card and with two, and two hosts with two. Every model has a place for its release, and the speeds are known."""
        models = {p.stem for p in (x.ROOT/'config/models').glob('*.json')}
        for hosts, cards in (1, 1), (1, 2), (2, 2):
            with self.subTest(hosts=hosts, cards=cards):
                m = machine.load(EXAMPLE.with_name(f'example-{hosts}x{cards}.json'), 'qwen4-35b-a3b', Layout(MODEL, hosts, cards))
                self.assertEqual((len(m.hosts), m.cards, m.pcie, m.gddr_gib, m.ram_gib), (hosts, cards, ((5, 16), (4, 4))[:cards], 32, 122))
                self.assertLessEqual(models, m.releases.keys())
                self.assertGreater(m.speed['standard']['generate'], 100)

    def test_other_machines_are_refused(self):
        folder = EXAMPLE.parent
        with self.assertRaisesRegex(ValueError, 'there is no machine p300-1x4: .*p300-1x4.json does not exist'):
            machine.load(folder/'p300-1x4.json', ACTIVE['model'], LAYOUT)
        for y in Layout(MODEL, 2, 4, parts=8), Layout(MODEL, 4, 2, 4, 4, 8):
            with self.assertRaisesRegex(ValueError, f'machine example-2x2 has 2 hosts with 2 cards, not {y.name}'):
                machine.load(EXAMPLE, ACTIVE['model'], y)

    def test_what_was_not_measured(self):
        """Every model runs on a machine that only says what it has. The speeds are for tools/levels.py."""
        said = {k: v for k, v in json.loads(EXAMPLE.read_text()).items() if k != 'measured'}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'new.json'
            path.write_text(json.dumps(said))
            for model in ACTIVE['model'], 'qwen4-35b-a3b':
                m = machine.load(path, model, LAYOUT)
                self.assertEqual(m, replace(machine.load(EXAMPLE, model, LAYOUT), name='new', speed=None))
            path.write_text(json.dumps(said | dict(cache_slots=[800, 1000])))
            with self.assertRaisesRegex(ValueError, 'machine new: nobody reads cache_slots'):
                machine.load(path, ACTIVE['model'], LAYOUT)

    def test_which_cards(self):
        """Experts come from host RAM eight times as fast to card 0 as to card 1."""
        def used(layout, visible=None):
            with patch.dict('os.environ', {} if visible is None else {'TT_VISIBLE_DEVICES': visible}):
                m = machine.load(EXAMPLE, ACTIVE['model'], Layout(MODEL, *layout))
            return m.used, [round(m.from_ram(c)/1e9, 1) for c in range(layout[1])]
        self.assertEqual(used((2, 2)), ((0, 1), [63.0, 7.9]))
        self.assertEqual(used((1, 1)), ((0,), [63.0]))
        self.assertEqual(used((1, 1), '1'), ((1,), [7.9]))
        self.assertEqual(used((1, 2), '1,0'), ((1, 0), [7.9, 63.0]))
        self.assertEqual(used((1, 1), '0,1'), ((0,), [63.0]))

    def test_nothing_else_names_a_place(self):
        """An absolute path or a host in the code would be wrong on the next machine."""
        def text(p):
            """Without the patterns by which tools/publish_weights.py looks for such places in what it publishes."""
            return p.read_text().replace("r'/home/', r'/mnt/', ", '')
        named = [str(p) for d in ('rapidtt', 'tools') for p in (x.ROOT/d).rglob('*.py')
                 if re.search(r'/home/|/mnt/|@\d+\.', text(p))]
        self.assertEqual(named, [])


class Budgets(Configured):
    def test_decode(self):
        self.assertEqual(mib([b-f for b, f in zip(expert_homes.expert_budgets(r, FREE[r]), FREE[r])] for r in (0, 1)),
                         [[552-24, 376-248], [800-56, 266-76]])

    def test_serving(self):
        self.serving()
        self.assertEqual(mib(expert_homes.reclaimed(r) for r in (0, 1)), [[459.91, 286.53], [703.09, 176.53]])
        self.assertEqual(mib([b-f for b, f in zip(expert_homes.expert_budgets(r, FREE[r], prefill=True), FREE[r])] for r in (0, 1)),
                         [[-372.09, -585.47], [-416.91, -555.47]])
        kv_plan.configure_paged(8, 2 << 20)
        self.assertEqual(mib([[expert_homes.expert_budgets(0, FREE[0])[0]-FREE[0][0]]]), [[435.91]])

    def test_what_the_levels_of_precision_are_measured_with(self):
        """experts_mib of spec/room.py is what run.reserved() and the planner leave for experts in the server."""
        self.serving()
        for rank, (left, want) in enumerate(zip(expert_homes.ROOM.left_mib, expert_homes.ROOM.experts_mib)):
            free = [(m << 20)-k for m, k in zip(left, run.reserved(rank, dspark=True, chunked=True, images=True))]
            for ours, theirs in zip(expert_homes.expert_budgets(rank, free, prefill=True), want, strict=True):
                self.assertTrue(0 <= (theirs << 20)-ours+(1 << 20) < 2 << 20, (ours/(1 << 20), theirs))

    def test_state_of_more_kv_slots(self):
        """The windows and rings of slots 2.. come out of the idle GDDR, at most 49 MiB per rank whose layers a card holds,
        and on the card with the draft model 0.94 MiB per slot."""
        for slots, context, want in ((1, 1 << 20, [[552, 376], [800, 266]]), (4, 1 << 18, [[512.53, 337.66], [758.47, 227.66]]),
                                     (8, 1 << 17, [[459.91, 286.53], [703.09, 176.53]]), (16, 1 << 16, [[454, 278], [687.94, 168]])):
            kv_plan.configure(slots, context)
            self.assertEqual(mib(expert_homes.reclaimed(r) for r in (0, 1)), want)

    def test_small_cards_and_large_pools(self):
        small = 22 << 30, 23 << 30
        self.assertEqual(expert_homes.expert_budgets(1, small), (small[0]-(56 << 20), small[1]-(76 << 20)))
        # What a larger pool takes does not make the card a small one.
        for pool, idle in ((1 << 20, False), (2 << 20, False), (4 << 20, True)):
            kv_plan.configure_paged(8, pool)
            self.assertEqual([expert_homes._can_reclaim(r, small) for r in (0, 1)], [idle]*2)


class Homes(Configured):
    """Another number here means that experts have moved."""
    def plan(self, rank, free, **kw):
        """What expert_loading.prepare decided, after the checks that hold on every machine: all experts are somewhere, and there is room for them."""
        dev, parts, permanent = x.three_tier(rank, free, chunked=self.chunked, **kw)
        plan, homes, warm, copies = dev.supply_plan, dev.on_card, dev.expert_set.warm, dev.mirror_targets
        self.assertTrue(permanent <= homes.keys() and not permanent & warm and warm <= homes.keys())
        self.assertTrue(all(k not in warm and homes[k] == 1-c for k, c in copies.items()))
        self.assertEqual(plan['ram_experts']+len(homes), 40*192)
        self.assertEqual(plan['ram_bytes'], plan['ram_experts']*expert_packets.PACKED)
        budgets = expert_homes.expert_budgets(rank, free, prefill=self.chunked)
        for card in (0, 1):
            used = sum(3*1448*1920 if k in warm else sum(parts[k]) for k, c in homes.items() if c == card or k in copies)
            self.assertEqual(plan['expert_bytes'][card], used + (0 if card else plan['panel_slots']*expert_packets.COMPACT))
            self.assertLessEqual(plan['expert_bytes'][card], budgets[card])
        return dev, plan, permanent

    def place(self, rank, free, **kw):
        dev, plan, _ = self.plan(rank, free, **kw)
        self.assertEqual(plan['native_top'], 0)
        where = json.dumps(sorted((l, e, c, (l, e) in dev.expert_set.warm) for (l, e), c in dev.on_card.items()))
        return (plan['per_card'], plan['warm'], plan['panel_slots'], plan['mirrors'], plan['resident'],
                hashlib.sha256(where.encode()).hexdigest()[:16])

    def test_decode(self):
        self.assertEqual([self.place(r, list(FREE[r])) for r in (0, 1)],
                         [([2539, 3382], [2263, 3023], 800, 36, 6721, '39db20c149dec802'),
                          ([1965, 3050], [1640, 2619], 1000, 17, 6015, '168b827148aeb7f5')])

    def test_serving(self):
        """All levels of precision. In "compact" the busiest experts of all are in BFP2: they have native pages on both cards."""
        self.serving()
        want = dict(compact=[([2720, 3642], [2707, 3614], 800, 36, 7162, '075e0d62693ac6dc'),
                             ([2152, 3368], [2145, 3348], 1000, 17, 6520, '41ec02e777bcd99e')],
                    standard=[([2426, 3293], [2150, 2934], 800, 36, 6519, '19ec90b997ad2c00'),
                              ([1819, 2956], [1494, 2525], 1000, 17, 5775, 'cc59d0264b156a1f')],
                    high=[([1864, 2525], [1053, 1439], 800, 36, 5189, 'fdbcf52886264ef1'),
                          ([1252, 2159], [407, 1008], 1000, 17, 4411, '55411182bdb949f7')])
        self.assertEqual({level: [self.place(r, list(FREE[r]), level=level) for r in (0, 1)] for level in want}, want)

    def test_small_cards(self):
        self.assertEqual([self.place(r, [22 << 30]*2) for r in (0, 1)],
                         [([1694, 2430], [1418, 2071], 800, 36, 4924, '4a3db625afc6bb0e'),
                          ([1469, 2400], [1144, 1969], 1000, 17, 4869, '041ffc7d8a583488')])

    def test_no_room_for_second_homes(self):
        """Then who is in BFP2 has one compact home like any other. The others are on a card anyway."""
        for level in ('standard', 'compact'):
            _, parts, permanent = x.three_tier(1, FREE[1], level=level)
            half = sum(sum(parts[k]) for k in permanent)//2+(125 << 20)         # and 250 MiB beside them
            dev, plan, permanent = self.plan(1, [half+(m << 20) for m in expert_homes.ROOM.plans_mib[1]], level=level, host_budget=1 << 37)
            self.assertEqual((plan['mirrors'], set(dev.on_card)-dev.expert_set.warm), (0, permanent))
            self.assertTrue(dev.expert_set.warm)

    def test_little_host_ram(self):
        """There are fewer replaceable homes, and more permanent ones, so that host RAM holds the rest."""
        free = [14 << 30]*2
        _, plan, _ = self.plan(0, free, level='compact')
        self.assertEqual(plan['panel_slots'], expert_homes.ROOM.cache_slots[0])
        ram = plan['ram_bytes']-(1 << 30)
        _, less, _ = self.plan(0, free, level='compact', host_budget=ram)
        self.assertTrue(ram-2*expert_packets.PACKED < less['ram_bytes'] <= ram)
        self.assertTrue(400 < less['panel_slots'] < expert_homes.ROOM.cache_slots[0])

    def test_replaceable_homes(self):
        """The hub reads compact experts in all of their layers."""
        dev, plan, _ = self.plan(0, [14 << 30]*2, level='compact')
        self.assertEqual(plan['panel_slots'], expert_homes.ROOM.cache_slots[0])
        self.assertEqual({layer for card, layer in dev.expert_set.warm_layers if card == HUB}, set(range(MODEL.depth)))

    def test_native_pages_for_what_is_left(self):
        """With a home for everyone nothing is in host RAM. The busiest experts of every layer have native pages, down to the same line
        on both ranks, and one of them has no room for a lower line."""
        def plans(free, meet):
            return [self.plan(r, free, level='compact', meet=meet) for r in (0, 1)]
        for free in ([33 << 30]*2, [36 << 30, 35 << 30], [44 << 30]*2):
            alone = [plan['native_top'] for _, plan, _ in plans(free, lambda line: line)]
            top = min(alone)
            self.assertNotEqual(*alone) if top < 384 else self.assertEqual(alone, [384]*2)
            for dev, plan, permanent in plans(free, lambda line: min(line, top)):
                self.assertEqual((plan['native_top'], plan['ram_experts'], plan['panel_slots']), (top, 0, 0))
                place = expert_packets.places(dev.prior, dev.routes)
                compact = {k for k in dev.on_card if k not in permanent and k not in dev.mirror_targets and place[k] >= top}
                self.assertEqual(dev.expert_set.warm, compact)
                self.assertEqual(dev.expert_set.warm_layers, {(dev.on_card[k], k[0]) for k in compact})


class OtherMachines(Configured):
    """What the description of a machine changes: where the experts are, and whether they fit."""
    def machine(self, **has):
        return self.enterContext(patch.multiple(expert_homes, MACHINE=replace(MACHINE, **has)))

    def test_slow_slots(self):
        """An expert in host RAM costs more, so others move to the leaf. As many as before have a home on each card."""
        self.serving()
        self.assertEqual(expert_homes.ram_time(), 50)
        usual = Homes.plan(self, 1, FREE[1])[0]
        self.machine(pcie=((4, 8), (3, 4)))
        self.assertEqual(expert_homes.ram_time(), 125)
        slow, plan, _ = Homes.plan(self, 1, FREE[1])
        self.assertEqual(usual.on_card.keys(), slow.on_card.keys())
        self.assertEqual(usual.supply_plan['per_card'], plan['per_card'])
        moved = [k for k, c in usual.on_card.items() if slow.on_card[k] != c]
        self.assertTrue(0 < len(moved) < len(usual.on_card)/2, len(moved))

    def fits(self, level, **has):
        """The GB in the RAM of the hosts, or why it does not fit."""
        with patch.multiple(expert_homes, MACHINE=replace(MACHINE, **has), PRECISION=load(PRECISIONS/f'{level}.json', MODEL)):
            try:
                return [round(b/1e9) for b in run.check_room(NS(dspark=True, chunked=True, images=True))]
            except SystemExit as said:
                return str(said)

    def test_before_a_card_is_taken(self):
        self.serving()
        self.assertEqual([self.fits(level, ram_gib=58) for level in ('compact', 'standard', 'high')], [[13, 19], [18, 25], [28, 35]])
        self.assertEqual(self.fits('standard', gddr_gib=24, ram_gib=58), [35, 42])
        self.assertRegex(self.fits('high', gddr_gib=24, ram_gib=58), 'the experts of precision high do not fit on 2x2 of machine .*: '
                         r'\d+\.\d GB on the cards of host 1 are missing. `bin/rapidtt levels deepseek-v4.1-flash-1214` says what fits')
        with patch.object(expert_homes, 'ROOM', None):
            self.assertIn('spec/room.py does not say yet what DeepSeek V4.1 takes of the cards on 2x2', self.fits('standard'))
        self.assertRegex(self.fits('high', gddr_gib=16), r': \d+\.\d GB on the cards of host 0, \d+\.\d GB on the cards of host 1 are missing')

    def test_no_more_host_ram_than_the_machine_has(self):
        """A job can be told that the hosts have less than they have."""
        for free, ram, want in (100, 122, 100), (120, 58, 58), (6, 4, 4):
            with patch.multiple(placement, host_free=lambda: free << 30, host_taken=lambda: dict(own=0), MACHINE=replace(MACHINE, ram_gib=ram)):
                self.assertEqual(placement.host_budget(), placement.for_experts(want << 30))

    def test_what_the_engine_has_taken_is_not_taken_off_twice(self):
        """On a machine with little RAM the start has as much for experts as check_room() said before a card was taken."""
        for free, own, ram, processes in (117, 5.5, 122, 1), (53, 5.5, 58, 1), (47.5, 5.5, 58, 2):
            machine = replace(MACHINE, ram_gib=ram, processes=processes)
            with self.subTest(ram=ram, processes=processes), \
                    patch.multiple(placement, host_free=lambda: int(free*(1 << 30)), host_taken=lambda: dict(own=own), MACHINE=machine):
                self.assertEqual(placement.host_budget(), placement.for_experts(machine.ram))

    def test_two_processes_share_a_host(self):
        """One host with four cards, as two ranks with two each: they divide its RAM, and TT_VISIBLE_DEVICES says which cards are whose."""
        said = {k: v for k, v in json.loads(EXAMPLE.read_text()).items() if k != 'measured'}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'one.json'
            path.write_text(json.dumps(said | dict(hosts=['a'], cards=4, pcie=[[5, 16], [4, 4], [5, 8], [4, 4]], ram_gib=250)))
            with patch.dict('os.environ', TT_VISIBLE_DEVICES='2,3'):
                m = machine.load(path, ACTIVE['model'], LAYOUT)
            self.assertEqual((m.processes, m.used, m.ram, round(m.from_ram(0)/1e9, 1)), (2, (2, 3), 125 << 30, 31.5))
            self.assertEqual(machine.load(path, ACTIVE['model'], Layout(MODEL, 1, 2)).processes, 1)
            path.write_text(json.dumps(said | dict(hosts=['a'], cards=2)))
            with self.assertRaisesRegex(ValueError, 'machine one has 1 hosts with 2 cards, not 2x2'):
                machine.load(path, ACTIVE['model'], LAYOUT)
        self.assertEqual((MACHINE.processes, MACHINE.ram), (1, MACHINE.ram_gib << 30))
        with patch.multiple(placement, host_free=lambda: 190 << 30, host_taken=lambda: dict(own=5), MACHINE=replace(MACHINE, ram_gib=250, processes=2)):
            self.assertEqual(placement.host_budget(), placement.for_experts(100 << 30))
        self.serving()
        self.assertEqual(self.fits('standard', ram_gib=122, processes=2), [18, 25])
        self.assertRegex(self.fits('high', ram_gib=58, processes=2), r': \d\.\d GB of RAM of process 0, \d\.\d GB of RAM of process 1 are missing')

    def test_the_log_names_the_estimates(self):
        left = [m << 20 for m in expert_homes.ROOM.left_mib[1]]
        said = expert_homes.origin(1, left, 50 << 30)
        self.assertIn(f'Estimated from its description: ram_time=50 (host RAM at 63.0 GB/s), at most 50.0 GiB of experts in RAM (of {MACHINE.ram_gib}). ', said)
        self.assertIn(f'measured with such cards: plans_mib={expert_homes.ROOM.plans_mib[1]} ', said)
        self.assertIn(f'The cards have {[*expert_homes.ROOM.left_mib[1]]} MiB left, by the same table {[*expert_homes.ROOM.left_mib[1]]}', said)
        self.machine(gddr_gib=24, pcie=((4, 8), (3, 4)), name='other')
        said = expert_homes.origin(1, left, 50 << 30)
        self.assertRegex(said, '^machine other as 2x2. .* ram_time=125 .host RAM at 15.8 GB/s.*, estimated for 24 GiB from cards with 32: plans_mib=')
        self.assertNotIn('\n', said)


class Room(unittest.TestCase):
    """What expert_homes.py and tools/levels.py share."""
    def test_the_line_of_the_native_pages(self):
        """All experts before it have room, and all of one place are on the same side."""
        more, place = expert_packets.NATIVE-expert_packets.COMPACT, [3, 0, 9, 1, 0, 3]
        for left, top in ((-1, 0), (0, 0), (more, 0), (2*more-1, 0), (2*more, 1), (3*more, 3), (4*more, 3), (5*more, 9), (6*more, 384)):
            self.assertEqual(expert_packets.native_top(place, left), top)
        self.assertEqual(expert_packets.native_top([], 0), 384)         # a card without compact homes sets no line

    def test_replaceable_homes(self):
        """As many as wanted, or as there are experts, or as there is room beside permanent homes for those that host RAM cannot take."""
        def homes(experts=1000, room=20 << 30, ram=1 << 40):
            return expert_packets.replaceable(600, experts, room, ram)
        self.assertEqual((homes(), homes(experts=50), homes(room=10*expert_packets.COMPACT-1)), (600, 50, 9))
        room = 500*expert_packets.COMPACT
        self.assertEqual([homes(room=room, ram=n*expert_packets.PACKED) for n in (1000, 800, 500, 0)], [500, 300, 0, 0])


class Refused(Configured):
    def refused(self, text, kind=ValueError, free=FREE[0], **dev):
        dev = NS(**{'expert_set': NS(warm_packet=1920), 'budgets': free, 'chunked': False, **dev})
        with self.assertRaisesRegex(kind, text):
            expert_homes.place(dev, 0, {}, set(), None)

    def test_graphs_that_were_not_measured(self):
        text = 'numbers for the placement policy tb_w4 .* were measured with tb1920 homes'
        self.refused(text, expert_set=NS(warm_packet=1792))

    def test_unknown_policy(self):
        with patch.object(expert_homes, 'PRECISION', NS(placement='tb_w5')):
            self.refused('unknown placement policy tb_w5')

    def test_too_little_room(self):
        self.refused('rank 0: negative expert budget', MemoryError, free=(1 << 20, 1 << 30))
        with self.assertRaisesRegex(MemoryError, 'rank 0: mandatory experts do not fit'):
            x.three_tier(0, [5 << 30]*2)


if __name__ == '__main__':
    unittest.main()
