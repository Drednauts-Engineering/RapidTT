"""What the layout changes on the way to the first step: the parts of the matrices, the room for experts, the homes, the link. Each
test holds for any layout. A process has only one, so Everywhere runs this file again in copies of the tree (tools/layout.py)."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rapidtt import run
from rapidtt.placement import for_experts, load_calibration
from rapidtt.spec import HUB, LAYOUT, LEAF, MACHINE, MODEL, PRECISION, PRECISIONS
from rapidtt.spec.precision import load
from rapidtt.spec.room import LAYOUTS
from rapidtt.v41 import bfp, kv_plan, fabric, expert_homes, parallel, weight_shares
from rapidtt.v41.expert_packets import COMPACT, NATIVE, warm_mode
from tools import layout

RANKS, CARDS = range(LAYOUT.ranks), range(LAYOUT.cards)


class Parts(unittest.TestCase):
    def test_every_card_finds_its_columns(self):
        """A row of pages for each 32 columns, with their number. A card has its columns in one piece, in the order of the parts, and a program reads
        a part from an address of its own. The pages lie in the eight banks in turn."""
        size, banks = bfp.page_bytes(4), 8
        for name, n, k, parts in (('blk.0.attn_q_b.weight', 32768, 1280, 4), ('blk.0.attn_output_a.weight', 8192, 4096, 4),
                                  ('blk.0.attn_output_b.weight', 5120, 8192, None), ('output.weight', 129280, 5120, None),
                                  ('blk.1.engram_kv.weight', 25600, 6144, None)):
            with self.subTest(name):
                split, step, seen = parallel.partition(name), k//256 | 1, []
                rows = np.repeat(np.arange(n//32, dtype=np.uint32), step)[:, None].repeat(size//4, 1)
                for rank in RANKS:
                    first, own = sum(split[:LAYOUT.shard(rank, HUB)])*step, parallel.of_rank(split, rank)
                    there = {}                                          # what a card has, by an address far from those of the others

                    def pin(card, pages):
                        address = len(there)+1 << 32
                        there[address] = card, pages
                        return address
                    dev = NS(tp_segments={name: rows[first:first+sum(own)*step]}, pinned={}, pin_bytes=[0]*LAYOUT.cards, pin=pin)
                    widths, found = {}, []
                    weight_shares.pin(dev, rank, NS(name=name, shape=(n, k)), widths)
                    for card in CARDS:
                        stripes = own[card]                             # none of O_b, if the hub is a hand and the leaf is not
                        for i, count in enumerate(parallel.pieces(name, stripes) if stripes else ()):
                            where, _, width, address = dev.pinned[parallel.entry(name, card, i)]
                            begin = address >> 32 << 32
                            page = (address-begin)//size*banks
                            has, pages = there[begin]
                            self.assertEqual((where, has, width, (address-begin) % size), (card, card, k, 0))
                            found.append((card, address))
                            mine = pages[page:page+count*step]
                            self.assertEqual(len(mine), count*step)
                            seen += mine[::step, 0].tolist()
                    self.assertEqual((widths, dev.tp_segments), (dict.fromkeys(found, 4), {}))
                    self.assertEqual([card for card, _ in there.values()], [card for card in CARDS if own[card]])
                    self.assertEqual(sum(dev.pin_bytes), sum(own)*step*size)
                    if parts:
                        self.assertEqual(len(found), parts//LAYOUT.ranks)
                self.assertEqual(seen, list(range(n//32)))


class Room(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)
        self.free = [30 << 30]*LAYOUT.cards

    def test_every_card_keeps_its_state(self):
        """The planes of one sequence of 1M, beside room for a step."""
        for slots in 1, 8:
            kv_plan.configure(slots) if slots == 1 else kv_plan.configure_paged(slots, 2 << 20)
            for rank in RANKS:
                room = run.reserved(rank, dspark=False, chunked=False, images=False)
                self.assertEqual(len(room), LAYOUT.cards)
                for card, size in enumerate(room):
                    self.assertGreater(size, kv_plan.kv_bytes(rank, card)+(100 << 20))
                    self.assertLess(size, kv_plan.kv_bytes(rank, card)+(1800 << 20))

    def test_the_table_of_the_layout(self):
        """spec/room.py has what the experts get in the server (experts_mib), and it follows from what the matrices leave (left_mib)."""
        self.assertEqual((expert_homes.ROOM, len(expert_homes.ROOM.left_mib)), (LAYOUTS[LAYOUT.name], LAYOUT.ranks))
        kv_plan.configure_paged(8, 2 << 20)
        for rank, (left, want) in enumerate(zip(expert_homes.ROOM.left_mib, expert_homes.ROOM.experts_mib)):
            free = [(m << 20)-k for m, k in zip(left, run.reserved(rank, dspark=True, chunked=True, images=True), strict=True)]
            for ours, theirs in zip(expert_homes.expert_budgets(rank, free, prefill=True), want, strict=True):
                self.assertLessEqual(abs(ours/(1 << 20)-theirs), 1)

    def test_what_fits(self):
        """Asked with nothing but the description of the machine, before a card is taken."""
        kv_plan.configure_paged(8, 2 << 20)
        server = NS(dspark=True, chunked=True, images=True)
        for level, ram_gib in ('compact', 122), ('compact', 58), ('standard', 122), ('high', 122):
            with patch.multiple(expert_homes, PRECISION=load(PRECISIONS/f'{level}.json', MODEL), MACHINE=replace(MACHINE, ram_gib=ram_gib)):
                said = None
                try:
                    in_ram = run.check_room(server)
                except SystemExit as refused:
                    said = str(refused)
            with self.subTest(level, ram_gib=ram_gib):
                self.assertEqual(said is None, LAYOUT.name in dict(
                    compact=('1x1', '1x2', '2x1', '2x2') if ram_gib == 122 else ('2x1', '2x2'), standard=('1x2', '2x1', '2x2'), high=('2x2',))[level], said)
                if said is None:
                    self.assertTrue(len(in_ram) == LAYOUT.ranks and max(in_ram) <= for_experts(ram_gib << 30), in_ram)
                else:
                    self.assertRegex(said, rf'precision {level} do not fit on {LAYOUT.name} of machine {MACHINE.name}: \d+\.\d GB (on the cards|of RAM).* missing')

    def test_homes(self):
        """All experts of a rank, in BFP2. The homes fit into the budgets, and the rest has replaceable homes on the hub."""
        prior, routes = load_calibration(PRECISION.calibration)
        parts = {(l, e): (NATIVE//3,)*3 for l in range(MODEL.depth) for e in LAYOUT.experts(0)}
        for budget in 20 << 30, 26 << 30:
            planner = expert_homes.Planner(0, prior, routes, parts, set(), [budget]*LAYOUT.cards, 110 << 30)
            homes, twice, warm, seeds, used, top = planner.plan(lambda line: line)
            self.assertLessEqual(set(homes.values()), set(CARDS))
            self.assertTrue(all(u <= budget for u in used), used)
            self.assertFalse(seeds & homes.keys())
            self.assertEqual(sum(used), COMPACT*(len(warm)+len(seeds))+NATIVE*(len(homes)-len(warm)+len(twice)))
            if LAYOUT.ranks == 1:
                wanted = 40*64 if LAYOUT.name == '1x2' and PRECISION.name == 'compact' else expert_homes.ROOM.cache_slots[0]
                self.assertEqual((len(seeds), top), (wanted, 0))
                self.assertGreater(sum(used), .99*budget*LAYOUT.cards)
            if LAYOUT.cards == 1:
                self.assertFalse(twice)

    def test_the_programs_of_the_hub_know_its_homes(self):
        """A layer is compiled for compact homes where it has one, also a replaceable one."""
        prior, routes = load_calibration(PRECISION.calibration)
        parts = {(l, e): (NATIVE//3,)*3 for l in range(MODEL.depth) for e in LAYOUT.experts(0)}
        dev = NS(expert_set=NS(warm_packet=1920), budgets=[20 << 30]*LAYOUT.cards, chunked=False, prior=prior, routes=routes, host_budget=110 << 30)
        homes, seeds, *_ = expert_homes.place(dev, 0, parts, set(), lambda line: line)
        self.assertTrue(seeds)
        for layer in range(MODEL.depth):
            compact = any((layer, e) in dev.expert_set.warm and homes[layer, e] == HUB for e in LAYOUT.experts(0))
            lent = any(l == layer for l, _ in seeds)
            self.assertEqual(warm_mode(dev.expert_set, HUB, layer), 2 if compact or lent else 0)


class Alone(unittest.TestCase):
    @unittest.skipUnless(LAYOUT.ranks == 1, 'there is another rank')
    def test_the_cards_of_one_host(self):
        """TT-Metal gets the description of the two cards, and links between them. A single card needs neither."""
        tt = Mock()
        with patch.dict(sys.modules, ttnn=tt), patch.dict(os.environ):
            os.environ.pop('TT_MESH_GRAPH_DESC_PATH', None)
            link = fabric.OneHost()
            link.initialize()
            graph = os.environ.get('TT_MESH_GRAPH_DESC_PATH')
        tt.init_distributed_context.assert_called_once_with()
        self.assertEqual(tt.set_fabric_config.call_count, LAYOUT.cards-1)
        self.assertEqual(graph and Path(graph).read_text().count('dims: [ 1, 2 ]'), 1 if LAYOUT.cards > 1 else None)
        link.connect(NS(cards=['hub', 'leaf'][:LAYOUT.cards]))
        link.send(4, 40, 1, b'1234')            # nobody hears it
        link.hello([[1]], 1, False)
        link.close(success=True)
        tt.synchronize_device.assert_called_once_with('hub')

    def test_the_command_line(self):
        if LAYOUT.ranks == 1:
            self.assertEqual(run.options(['--graph']).rank, 0)
        else:
            with self.assertRaises(SystemExit), patch('sys.stderr'):
                run.options(['--graph'])


@unittest.skipUnless(LAYOUT.name == '2x2', 'a copy itself')
class Everywhere(unittest.TestCase):
    def test_fewer_cards(self):
        for name in '1x1', '1x2', '2x1':
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                tree = layout.copy(name, tmp)
                done = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'tests.test_v41_layouts'], cwd=tree, capture_output=True, text=True,
                                      env=os.environ | {'PYTHONPATH': str(tree)})
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])


if __name__ == '__main__':
    unittest.main()
