"""Who has a place on the cards when not all experts do (rapidtt/kernels/nn_carry_state.hpp), without cards. tests/test_nn_tiers.py has the cores that carry them."""
from ctypes import CDLL, c_uint32, c_void_p
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn import tiers
from rapidtt.nn.moe import Shape
from rapidtt.spec import CONFIG
from rapidtt.spec.model import load
from tests.test_nn_whole import Hollow

KERNELS, CXX = Path(__file__).resolve().parents[1]/'rapidtt/kernels', shutil.which('c++')
FAR, HERE, NOBODY = 0xffff, 0xfffe, 0xffffffff
SOON, ALWAYS, CALM = 4, 255, 254        # as in kernels/nn_carry_state.hpp


class State:
    """What a core knows that carries. It gets posts."""
    lib = {}

    def __init__(self, layers, experts, kept, spare=0, here=(), seats=(), slow=False, kinds=None, till=None):
        """here: experts that never leave a card. seats: those that have them at the beginning, or NOBODY. slow: whether the card with the seats brings some of those who
        are missing. kinds: of every expert how large he is, and where the places of each kind begin in the ring and among the seats, and where the last ones end.
        till: how many pages the KV can have while somebody is in each of the places, or CALM. None: they are not in the KV"""
        kind, ring, at = kinds or (np.zeros(layers*experts), (0, kept), (0, len(seats)))
        self.sizes = sizes = layers, experts, kept, spare, len(seats), len(ring)-1, int(slow)
        if sizes not in self.lib:
            with tempfile.TemporaryDirectory() as folder:
                subprocess.run([CXX, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-Wno-volatile', '-shared', '-fPIC', '-DNN_POST=8', f'-I{KERNELS}',
                                f'-DSIZES={",".join(map(str, sizes))}', str(Path(__file__).with_name('carry_state.cpp')), '-o', f'{folder}/state.so'], check=True)
                lib = self.lib[sizes] = CDLL(f'{folder}/state.so')
            lib.make.restype, lib.make.argtypes, lib.drop.argtypes = c_void_p, [c_void_p]*5, [c_void_p]
            lib.post_lend.argtypes = [c_void_p, c_uint32, c_void_p]
            lib.post_step.restype, lib.post_step.argtypes = c_uint32, [c_void_p, c_uint32, c_void_p, c_uint32, *[c_void_p]*4]
            lib.post_guess.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p]
            lib.post_chunk.restype, lib.post_chunk.argtypes = c_uint32, [c_void_p, c_uint32, c_void_p, c_void_p, c_uint32, c_uint32, *[c_void_p]*4]
            lib.look.argtypes = lib.post_over.argtypes = lib.told.argtypes = [c_void_p, c_void_p]
        self.c, self.all, self.spare, self.ring, self.places = self.lib[sizes], layers*experts, spare, kept+spare, kept+spare+len(seats)
        never, seats = np.zeros(self.all, np.uint8), np.array(seats, np.uint32)
        never[list(here)] = 1
        kind, begin = np.array(kind, np.uint8), np.array([*ring, *at], np.uint32)
        till = np.full(self.places, ALWAYS, np.uint8) if till is None else np.array(till, np.uint8)
        self.s = self.c.make(never.ctypes.data, *(a.ctypes.data for a in (seats, kind, begin, till)))
        self.kind = kind.astype(int)                    # and of every place
        self.kind_of = np.concatenate([np.repeat(range(len(ring)-1), np.diff(ring)), np.full(spare, len(ring)-2), np.repeat(range(len(ring)-1), np.diff(at))])

    def __del__(self):
        self.c.drop(self.s)

    def step(self, layer, who):
        """Those that had to come, the places that they all have for this step, [who has arrived, at which seat, who has left, which one, for whom], NOBODY
        if there was no exchange, and the places of those whom guess() has brought and who are not wanted."""
        who, come, at, exchanged = np.array(who, np.uint32), np.zeros(len(who), np.uint8), np.zeros(len(who), np.uint32), np.zeros(5, np.uint32)
        dropped = np.zeros(SOON+1, np.uint32)
        if self.c.post_step(self.s, layer, who.ctypes.data, len(who), *(a.ctypes.data for a in (come, at, exchanged, dropped))) == NOBODY:
            raise AssertionError('no place for an expert')
        return who[come > 0].tolist(), at.tolist(), exchanged.tolist(), dropped[:list(dropped).index(NOBODY)].tolist(), []

    def guess(self, who):
        """Whom the next layer will probably want, the likeliest first. Returns [who, his place] of those that come."""
        who, ahead = np.array(who, np.uint32), np.zeros(2*SOON+1, np.uint32)
        self.c.post_guess(self.s, who.ctypes.data, len(who), ahead.ctypes.data)
        return ahead[:list(ahead).index(NOBODY)].reshape(-1, 2).tolist()

    def chunk(self, layer, who, takes, rows):
        """takes: how many of the rows take each of them. Behind what step() returns the places of those who had come for this layer and are not wanted, and
        [who, his place] of those that come for the next one."""
        who, takes, come, at = np.array(who, np.uint32), np.array(takes, np.uint32), np.zeros(len(who), np.uint8), np.zeros(len(who), np.uint32)
        dropped, ahead = np.zeros(self.places+self.spare+SOON+1, np.uint32), np.zeros(2*self.spare+1, np.uint32)
        if self.c.post_chunk(self.s, layer, who.ctypes.data, takes.ctypes.data, rows, len(who), *(a.ctypes.data for a in (come, at, dropped, ahead))) == NOBODY:
            raise AssertionError('no place for an expert')
        some = ahead[:list(ahead).index(NOBODY)]
        return who[come > 0].tolist(), at.tolist(), [NOBODY]*5, dropped[:list(dropped).index(NOBODY)].tolist(), some.reshape(-1, 2).tolist()

    def over(self):
        """The last chunk has gone. Returns the places of those who had come for its next layer."""
        dropped = np.zeros(self.spare+SOON+1, np.uint32)
        self.c.post_over(self.s, dropped.ctypes.data)
        return dropped[:list(dropped).index(NOBODY)].tolist()

    def lend(self, count):
        """The KV has so many pages now. Returns the places that somebody has lost."""
        dropped = np.zeros(self.places+SOON+1, np.uint32)
        self.c.post_lend(self.s, count, dropped.ctypes.data)
        return dropped[:list(dropped).index(NOBODY)].tolist()

    def told(self):
        """Whose place has changed since the last call: the routers have to know."""
        a = np.zeros(4*(self.all+self.places), np.uint32)
        return a[:self.c.told(self.s, a.ctypes.data)]

    def look(self):
        """All that it knows, and of that the keys, the owners of the places, the places that a step and a chunk need, and where everybody is."""
        a = np.zeros(self.c.size(), np.uint32)
        self.c.look(self.s, a.ctypes.data)
        blocks = -(-self.places//32)
        key, owner, *used, _, rest = np.split(a, np.cumsum([self.all, self.places, blocks, blocks, 2*self.sizes[0]]))
        of_step, of_chunk = (np.unpackbits(u.view(np.uint8), bitorder='little')[:self.places].astype(bool) for u in used)
        return a, key, owner, of_step, of_chunk, rest.view('<u2')[:self.all]


class Card:
    """One of two cards of a host: where its routers read who is there, and who really is there."""
    def __init__(self, reads, state, seats):
        self.reads, self.state = reads, state
        self.there = {p: e for p, e in enumerate(seats.tolist(), state.ring) if e != NOBODY} if not reads else {}       # place -> whose weights are complete there
        self.page = self.now()

    def now(self):
        """Where everybody is: his place, if this card computes him, FAR if he is missing, or -1."""
        where = self.state.look()[5].astype(int)
        return np.where((where == FAR) | ((where >= self.state.ring) != self.reads), where, -1)


SLOTS = 63e9, 7.9e9                     # bytes a second from the RAM of a host to its cards: Gen5 x16 and Gen4 x4
NANO, FLASH = (29*512, 3538944), (37*512, 12386304)         # experts, and the bytes of one


class Plan(unittest.TestCase):
    def share(self, model, free, ram, slots=SLOTS, hosts=1, sizes=None):
        """free: GB of a card for experts, as tests/test_nn_whole.py has it with the encoder of images. ram: GiB of a host, with what the process needs. sizes: as
        share() wants to have it, or None: all experts are as large."""
        count, size = model
        return tiers.share(count*size, sizes or (lambda parts: [np.full(count, size)]*2), int(free*1e9), (ram << 30)-tiers.SPARE, slots, 320+512+448, hosts)

    def test_who_reads(self):
        """The card in the fast slot, or all of them where hardly any expert has to come or the slots are alike."""
        one, all_ = (0, None, 1, None), (0, 1, 2, 3)
        self.assertEqual(self.share(FLASH, 20.8, 122, hosts=2), (one, 3358, 3358, 913))
        self.assertEqual(self.share(FLASH, 20.8, 122, SLOTS[::-1], 2).readers, (None, 0, None, 1))
        self.assertEqual(self.share(FLASH, 20.8, 122, (15.75e9, 3.9e9), 2).readers, one)        # Gen4 x8 and Gen3 x4
        for slots in (63e9, 63e9), (15.75e9, 15.75e9), (63e9, 31.5e9*1.01):
            self.assertEqual(self.share(FLASH, 20.8, 122, slots, 2).readers, all_)
        self.assertEqual(self.share(NANO, 26, 122), ((0, 1), 14693, 0, 0))                      # 155 of 14,848 do not fit
        self.assertEqual(self.share(NANO, 20, 122).readers, (0, None))
        self.assertIsNone(self.share(NANO, 26.3, 122))
        self.assertEqual(self.share(NANO, 22, 122, SLOTS[:1]), ((0,), 6216, 0, 0))

    def test_little_ram(self):
        """Those that have no room there stay on the cards for good. If they cannot, it says how much is missing."""
        self.assertEqual(self.share(NANO, 22, 58, SLOTS[:1]), ((0,), 6216, 2712, 2712))
        self.assertEqual(self.share(NANO, 26, 58), ((0, 1), 14693, 2712, 2712))
        self.assertEqual(self.share(NANO, 26, 23), ((0, 1), 14693, 13331, 13331))
        with self.assertRaisesRegex(ValueError, r'take 52\.5 GB.* 22\.0 GB .*\(1\).* 11\.8 .*They need 23\.3 GB more of the RAM'):
            self.share(NANO, 22, 29, SLOTS[:1])
        # With 100 GiB one reader is too few: what stays on the cards that read counts, too
        self.assertEqual(self.share(FLASH, 20.8, 100, hosts=2), ((0, 1, 2, 3), 6717, 4728, 4728))
        with self.assertRaisesRegex(ValueError, r'take 234\.6 GB.* 20\.8 GB .*\(4\).* 42\.9 .*\(2\).*They need 40\.7 GB more of the RAM'):
            self.share(FLASH, 20.8, 58, hosts=2)
        with self.assertRaisesRegex(ValueError, r'They need 3\.5 GB more of every card'):
            self.share(NANO, 1, 122, SLOTS[:1])

    def test_smaller_experts(self):
        """If some of their inner values do nothing, more of them have a place, and fewer have none in the RAM."""
        count, size = FLASH
        some = np.where(np.arange(count) % 3, 1., .25)
        sizes = lambda parts: [(some*size).astype(int), (np.maximum(some, .5)*size).astype(int)]
        readers, places, stay, never = self.share(FLASH, 20.8, 122, hosts=2, sizes=sizes)
        self.assertEqual((readers, never), ((0, None, 1, None), 0))                             # 3/4 of 234.6 GB have room in the RAM of the two
        self.assertAlmostEqual(places/3358, 6/5, 2)
        self.assertEqual(stay, places)
        self.assertEqual(self.share(FLASH, 20.8, 100, hosts=2, sizes=sizes).readers, (0, None, 1, None))
        with self.assertRaisesRegex(ValueError, r'They need 13\.6 GB more of the RAM'):
            self.share(FLASH, 20.8, 58, hosts=2, sizes=sizes)

    def test_a_host_with_less_than_it_says(self):
        with self.assertRaisesRegex(MemoryError, r'111\.7 GB of experts .*, and 107\.4 GB of it are free.*here\.json says 122 GiB'):
            self.homes(122, free=100)

    def test_before_a_card_is_opened(self):
        """What the index of a set says is enough to refuse a host with much too little RAM."""
        for name, hosts, cards, least in ('mistral-5-flash', 2, 2, 74), ('mistral-5-nano', 1, 1, 46), ('mistral-5-nano', 1, 2, 0), ('mistral-5-nano', 2, 2, 0):
            net, weights = Mistral5.of(load(CONFIG/f'models/{name}.json')), Hollow(name)
            for ram in 16, 29, 58, 90, 122:
                machine = SimpleNamespace(name='small', ram_gib=ram, ram=ram << 30, gddr_gib=32, from_ram=lambda card: SLOTS[card])
                with self.subTest(name, cards=hosts*cards, ram=ram), patch.object(tiers, 'MACHINE', machine):
                    if ram >= least:
                        net.require(weights, hosts, cards)
                    else:
                        with self.assertRaisesRegex(ValueError, 'more of the RAM of every host.*small.json: 32 GiB of a card') as said:
                            net.require(weights, hosts, cards)
                        print(f'{name}, {hosts}x{cards}, {ram} GiB: {said.exception}')

    def test_all_experts_are_alike(self):
        """Everybody can come to any place, and the cores of all layers have one program. A set with other formats somewhere, or in the draft model, is refused before a card is opened."""
        net, weights = Mistral5.of(load(CONFIG/'models/mistral-5-nano.json')), Hollow('mistral-5-nano')
        size = tiers.Sizes(weights, net.experts(), np.zeros((29, 512))).bytes
        for name in (f'{net.experts()[i][0]}.up' for i in (0, 5, -1)):
            with self.subTest(name), patch.dict(weights.tensors[name], format='bfp2_t'), self.assertRaisesRegex(ValueError, 'bfp2_t and mxfp4.*all experts have to be alike'):
                net.require(weights, 1, 1)
        for name, _ in net.experts():
            weights.tensors[f'{name}.up']['format'] = 'bfp2_t'
        net.require(weights, 1, 1)
        self.assertEqual(tiers.Sizes(weights, net.experts(), np.zeros((29, 512))).bytes*9, size*7)

    def test_more_places_than_the_cores_can_know(self):
        """What the cores that carry know of a place is in their L1. If that is too small for all of them the KV keeps those that it would want back first."""
        rng = np.random.default_rng(0)
        for room in 1 << 30, 650000, 600000, 100:
            tills = [np.append(rng.integers(0, tiers.PICTURES, n), [tiers.PICTURES]*20+[tiers.CALM]*30+[tiers.ALWAYS]*3000) for n in (6000, 3000)]
            homes = SimpleNamespace(units=np.zeros((37, 512)), most=320, spare=448, spots=[(0, i, t) for i, t in enumerate(tills[0])], seats=[(0, i, t, NOBODY) for i, t in enumerate(tills[1])])
            homes._known = lambda *some: tiers.Homes._known(homes, *some)
            tiers.Homes._fit(homes, room)
            left, need = [np.array([place[2] for place in some]) for some in (homes.spots, homes.seats)], homes._known(len(homes.spots), len(homes.seats))
            least = min(map(min, left))
            for before, after in zip(tills, left):
                np.testing.assert_array_equal(after, before[before >= least])
            print(f'{room} bytes: {len(left[0])}+{len(left[1])} places, for which they need {need}. The least of them stays until the KV has {least} pages')
            if room == 100:
                self.assertEqual((least, len(left[0])), (tiers.ALWAYS, 3000))           # Aside.room() says that this is too little
            else:
                self.assertLessEqual(need, room)
                self.assertEqual(least > 0, room < 1 << 30)

    def homes(self, ram, layers=37, cards=4, free=128, live=None):
        """What Homes gets for Mistral 5 Flash on cards with 26 GB of room, two of a host with so many GiB of RAM, of which `free` are free. live: a weights.Live"""
        shape = Shape(hidden=5632, width=1536, experts=512, chosen=10, inner=7168, gated=False, activation='relu2', score='sigmoid', bias='score')
        room = SimpleNamespace(largest_contiguous_bytes_free_per_bank=27 << 27)
        tt = SimpleNamespace(get_memory_view=lambda *_: room, BufferType=SimpleNamespace(DRAM=0))
        used = np.random.default_rng(0).permutation(layers*512).reshape(layers, 512)
        machine = SimpleNamespace(name='here', ram_gib=ram, ram=ram << 30, gddr_gib=32, from_ram=lambda card: SLOTS[card])
        with patch.object(tiers, 'MACHINE', machine), patch.object(tiers, 'Homes') as made, patch.object(tiers, 'host_free', lambda: free << 30):
            tiers.homes(SimpleNamespace(tt=tt, mesh=None, n=cards, per_host=2), SimpleNamespace(format=lambda name: 'mxfp4', folder=Path('nowhere'), live=live),
                        [(str(i), shape) for i in range(layers)], used)
        (_, stay, places, most, readers, spare, never), self.sizes = made.call_args
        return used, stay, places, never

    def test_who_never_leaves(self):
        """Whoever can leave the slow card needs a copy in the RAM of the host. If that is too small for all, those that are used most stay for good."""
        size = 2*48*224*576//2                          # bytes that each host has of an expert
        for ram, all_leave in (130, True), (122, False), (102, False):
            used, stay, places, never = self.homes(ram)
            some, stays = sum(map(len, never)), sum(map(len, stay))
            self.assertEqual(places, 0)
            for a, b in zip(never, stay):
                self.assertLessEqual(set(a), set(b))
            if all_leave:
                self.assertEqual(some, 0)
            else:                                       # the RAM is full, and nobody who can leave is used more than one who stays
                self.assertLessEqual((37*512-some)*size, (ram << 30)-tiers.SPARE)
                self.assertGreater((37*512-some+1)*size, (ram << 30)-tiers.SPARE)
                self.assertGreater(min(used[i, e] for i, a in enumerate(never) for e in a),
                                   max(used[i, e] for i, (a, b) in enumerate(zip(stay, never)) for e in set(a)-set(b)))
            print(f'{ram} GiB: {stays} of {37*512} experts are there from the beginning, {some} of them never leave')
        self.assertEqual((self.sizes['rooms'].tolist(), np.unique(self.sizes['units']).tolist(), self.sizes['live']), ([56], [56], None))

    def test_places_of_some_sizes(self):
        """With experts whose inner values do not all do something: each has a place that is large enough and hardly too large, and all of them have room. If there would be
        too few of the largest places, all are as large."""
        rng, unit = np.random.default_rng(0), 2*2*48*576
        for few in False, True:
            units = np.where(rng.random((37, 512)) < (.05 if few else .6), 56, rng.integers(13, 53, (37, 512))).astype(np.uint8)
            live = SimpleNamespace(shares=2, units=lambda name: units[int(name)])
            used, stay, places, never = self.homes(122, live=live)
            rooms, some = self.sizes['rooms'], [e+512*i for i, them in enumerate(stay) for e in them]
            theirs = rooms[np.searchsorted(rooms, units.ravel()[some])]
            print(f'places for {rooms.tolist()} units: {np.bincount(np.searchsorted(rooms, theirs)).tolist()}')
            self.assertEqual((rooms[-1], self.sizes['live'], sum(map(len, never))), (56, live, 0))
            np.testing.assert_array_equal(self.sizes['units'], units)
            self.assertEqual(rooms.tolist(), [56] if few else [*range(16, 57, 4)])
            self.assertTrue((few or (theirs-units.ravel()[some] < 4).all()) and (theirs >= units.ravel()[some]).all())
            self.assertGreaterEqual(np.count_nonzero(theirs == 56), 640)
            self.assertLessEqual(theirs.sum()*unit, (27 << 30)-(1536 << 20))
            self.assertGreater((theirs.sum()+56)*unit, (27 << 30)-(1536 << 20))


@unittest.skipUnless(CXX, 'a C++ compiler')
class Carry(unittest.TestCase):
    def posts(self, rng, layers, experts, often, count, most=8, lean=2., guesses=False, kv=0):
        """Random ones, (layer, experts of it, how many rows take each, rows), None in place of the last two for a step. A step goes through all layers, and
        between two steps there can be some layers of a chunk. Then it can be over: (None, None, None, None). lean: how much the steps prefer the same experts.
        guesses: between two layers of a step there is (layer, experts, 'guess', None): most of whom it will want at the next one, and others. kv: between two steps,
        and between two layers of a chunk, there can be (None, count, 'lend', None): the KV has so many of its `kv` pages now."""
        liked, at, chunk, soon = rng.gumbel(size=(layers, experts)), 0, 0, None
        for _ in range(count):
            if kv and at == 0 and rng.random() < .1:
                yield None, int(rng.integers(1, kv+1)), 'lend', None
            liked += .05*rng.standard_normal(liked.shape)                       # the text goes on
            if at == 0 and rng.random() < often:
                layer, some = chunk, np.argsort(-2*liked[chunk]-rng.gumbel(size=experts))[:rng.integers(experts//2, experts+1)]
                chunk = (chunk+1) % layers
                yield layer, some+layer*experts, np.sort(rng.integers(1, 257, len(some)))[::-1], 256
                if rng.random() < .1:
                    yield None, None, None, None
            else:
                layer, at = at, (at+1) % layers

                def some(layer):
                    return np.sort(np.argsort(-lean*liked[layer]-rng.gumbel(size=experts))[:rng.integers(1, most+1)])+layer*experts
                yield layer, some(layer) if soon is None else soon, None, None
                soon = some(at) if at and guesses else None
                if soon is not None and rng.random() < .8:
                    names = np.concatenate([soon[rng.random(len(soon)) < .8], rng.integers(0, experts, rng.integers(1, 6))+at*experts])
                    yield at, rng.permutation(np.unique(names)), 'guess', None

    def tell(self, cards):
        """The cores that carry have told the routers who has come or gone. Then these know where everybody is."""
        for card in cards:
            who, now = card.state.told(), card.now()
            card.page[who] = now[who]
            np.testing.assert_array_equal(card.page, now)

    def test_all_know_the_same(self):
        """Two cards of a host with some cores each: all of them have the same state after every one of 10,000 posts. Each expert that a router finds is on one
        of the cards, with his own weights, and nobody loses his place whom a step or a chunk still needs. The routers of both cards know who is missing, and
        find out by themselves which of these the slow card brings. In the last cases some of the places are in the KV, which has more or fewer pages every
        now and then: nobody is in those that it has. And in others there is only somebody when no chunk has come for two steps."""
        layers, most = 5, 24
        for experts, kept, spare, seats, often, slow, kinds, kv in (
                (32, 24, 0, 0, 0, 0, 1, 0), (32, 56, 24, 0, .3, 0, 1, 0), (32, 24, 0, 40, 0, 0, 1, 0), (32, 56, 24, 60, .3, 0, 1, 0), (32, 24, 0, 60, 0, 1, 1, 0),
                (64, 32, 0, 96, 0, 1, 1, 0), (64, 88, 24, 96, .3, 1, 1, 0), (32, 44, 0, 60, 0, 1, 3, 0), (64, 60, 0, 96, 0, 1, 2, 0), (64, 128, 24, 120, .3, 1, 4, 0),
                (32, 56, 24, 0, .3, 0, 1, 9), (64, 88, 24, 96, .3, 1, 1, 30), (64, 128, 24, 120, .3, 1, 4, 30)):
            rng = np.random.default_rng(1)
            order = rng.permutation(layers*experts)
            here, seated = order[:10], order[10:10+seats]
            # As with some layers whose experts are small, and others where few are
            kind = np.minimum(np.random.default_rng(2).integers(0, 2*kinds, (layers, experts))*(np.arange(layers) % 2+1)[:, None]//2, kinds-1).ravel()
            small = (kept-(most if kinds > 1 else 0))//kinds                    # a step can want the largest ones alone
            own = np.array([small]*(kinds-1)+[kept-small*(kinds-1)]), np.bincount(kind[seated], minlength=kinds)
            lent = [a//3 if kv else a*0 for a in own]                           # of each kind, before the others
            tills = [np.concatenate([part for a, b in zip(more, some) for part in (np.where(np.arange(a) % 3, rng.integers(1, kv+1, a) if kv else 0, CALM), np.full(b, ALWAYS))])
                     for more, some in zip(lent, own)]
            seated = np.concatenate([part for k in range(kinds) for part in (np.full(lent[1][k], NOBODY), seated[kind[seated] == k])])     # the smallest ones first
            begins = [np.append(0, np.cumsum(a+b)) for a, b in zip(lent, own)]
            till = np.concatenate([tills[0], np.full(spare, ALWAYS), tills[1]]).astype(int)
            cores = [State(layers, experts, len(tills[0]), spare, here, seated, slow, (kind, *begins), till) for _ in range(4)]
            cards = [Card(i == 0, s, seated) for i, s in enumerate(cores[:2])] if seats else []
            came, moved, aside, held, early, right = 0, 0, 0, {}, {}, []        # held: what the last chunk needs, [card, place] -> who. early: who comes for the next one
            now, guessed, wanted, gave = {}, {}, [], [0, 0]                     # who has which place for the last post of a step, and who came behind it for the next one
            since, shut = 0, np.zeros(len(till), bool)                          # posts of steps since the last one of a chunk, and the places that are closed
            for layer, who, takes, rows in self.posts(rng, layers, experts, often, 10000, most, .4 if slow else 2., True, kv):
                if isinstance(takes, str) and takes == 'lend':
                    shut[till != CALM] = till[till != CALM] < who
                    before, (dropped, *others), look = cores[0].look()[2].copy(), [s.lend(who) for s in cores], [s.look() for s in cores]
                    self.assertEqual(others, [dropped]*3)
                    for a in look:
                        np.testing.assert_array_equal(a[0], look[0][0])
                    self.assertEqual(sorted(dropped), np.flatnonzero(shut & (before != NOBODY)).tolist(), 'whoever is in a page that the KV has')
                    self.assertTrue((look[0][2][shut] == NOBODY).all())
                    gave[0] += len(dropped)
                    for p in dropped if cards else ():
                        beside = p >= cores[0].ring
                        cards[beside].there.pop(p, None)                        # he can have been on his way there
                        held.pop((beside, p), None), now.pop((beside, p), None)
                    self.tell(cards)
                    continue
                if layer is None:                                               # now steps can have the places of the chunk
                    (dropped, *others), look = [s.over() for s in cores], [s.look() for s in cores]
                    self.assertEqual((others, sorted(dropped)), ([dropped]*3, sorted(early)))
                    self.assertFalse(look[0][4].any())
                    for a in look:
                        np.testing.assert_array_equal(a[0], look[0][0])
                    for p in dropped if cards else ():
                        del cards[0].there[p]
                    held, early = {}, {}
                    self.tell(cards)
                    continue
                if isinstance(takes, str):                                      # a guess
                    before, (ahead, *others), look = cores[0].look()[5].copy(), [s.guess(who) for s in cores], [s.look()[0] for s in cores]
                    self.assertEqual(others, [ahead]*3)
                    for a in look:
                        np.testing.assert_array_equal(a, look[0])
                    missing = [e for e in who.tolist() if before[e] == FAR]
                    self.assertEqual([e for e, _ in ahead], missing[:len(ahead)], 'the likeliest of those who are missing')
                    self.assertTrue(len(ahead) == min(len(missing), SOON) or kept < 2*most, 'as many as there are places that nobody needs')
                    guessed = {p: e for e, p in ahead}
                    self.assertTrue(all(p < cores[0].ring and (False, p) not in now | held and cores[0].kind_of[p] >= kind[e] for p, e in guessed.items()))
                    came += len(ahead)
                    if cards:
                        cards[0].there |= guessed
                        for (card, p), e in (held | now).items():
                            self.assertEqual(cards[card].there[p], e, 'a step or a chunk still needs him there')
                    self.tell(cards)
                    continue
                before = cores[0].look()[2].copy()
                closed = np.flatnonzero((till == CALM) & (before != NOBODY)).tolist() if takes is not None else []         # where the chunk computes: they have to go
                computes, missing = {}, 0                                       # what the routers of this layer find: whether the slow card computes an expert
                for e in who.tolist() if cards else ():
                    if e not in here:
                        reader, beside = (card.page[e] for card in cards)
                        if FAR in (reader, beside):
                            self.assertEqual(reader, beside, 'both know that he is missing')
                            computes[e] = bool(slow and takes is None and layer < layers-2 and missing % 8 == 7)
                            missing += 1
                        else:
                            self.assertNotEqual(reader < 0, beside < 0, 'one of the cards has him')
                            self.assertTrue(beside < 0 or cards[1].there.get(beside) == e, 'his weights are there')
                            computes[e] = bool(beside >= 0)
                done = [s.step(layer, who) if takes is None else s.chunk(layer, who, takes, rows) for s in cores]
                (new, at, (arrived, seat, left, given, to), dropped, ahead), look = done[0], [s.look()[0] for s in cores]
                self.assertEqual(dropped[:len(closed)], closed)
                dropped, gave[1] = dropped[len(closed):], gave[1]+len(closed)
                since = since+1 if takes is None else 0
                shut[till == CALM] = since < 2*layers
                self.assertTrue((cores[0].look()[2][shut] == NOBODY).all(), 'nobody is where something else is')
                for p in closed if cards else ():
                    cards[p >= cores[0].ring].there.pop(p, None)
                for d, a in zip(done, look):
                    self.assertEqual(d, done[0])
                    np.testing.assert_array_equal(a, look[0])
                now = {(p >= cores[0].ring, p): e for e, p in zip(who.tolist(), at) if p != HERE}
                self.assertTrue(all(p != FAR for p in at) and len(now) == len(set(who.tolist())-set(here.tolist())), 'everybody has a place of his own')
                self.assertTrue(all(cores[0].kind_of[p] >= kind[e] for (_, p), e in now.items()), 'which is large enough')
                self.assertEqual(computes, {e: card for (card, _), e in now.items()} if cards else {}, 'the cores that carry say the same as the routers')
                if takes is None:
                    self.assertEqual(sorted(dropped), sorted(p for p, e in guessed.items() if e not in who), 'whoever has come and is not wanted')
                    wanted += [e in who for e in guessed.values()]
                    guessed = {}
                else:
                    self.assertTrue(all(early[p] not in who or cores[0].look()[5][early[p]] != p for p in dropped), 'nobody is dropped whom this chunk wants')
                    right += [e in who for e in early.values()]
                    early = {p: e for e, p in ahead}
                    self.assertTrue(all(e//experts == layer+1 for e in early.values()))
                if cards:
                    for p in dropped:                                           # his copy may have been given up
                        del cards[0].there[p]
                    cards[0].there |= {p: e for e, p in ahead}
                    for e, p in zip(who.tolist(), at):
                        if e in new:
                            cards[p >= cores[0].ring].there[p] = e
                            aside += p >= cores[0].ring
                    if to != NOBODY:
                        self.assertNotEqual(to, left)
                        self.assertEqual(cards[1].there.pop(given, NOBODY), left)       # somebody else is written there now. NOBODY had the seat, or has left it
                    if takes is not None:
                        held = now | {(False, p): e for e, p in ahead}
                    for (card, p), e in (held | now).items():
                        self.assertEqual(cards[card].there[p], e, 'a step or a chunk still needs him there')
                    if arrived != NOBODY:                                       # his copy is complete now, however long that took
                        cards[1].there[seat] = arrived
                    self.tell(cards)
                    if (arrived, to) != (NOBODY, NOBODY):
                        self.assertLess(layer, layers-2, 'another router of this step comes behind it, and waits until it is done')
                came, moved = came+len(new)+len(ahead), moved+(to != NOBODY)
            _, _, owner, _, _, where = cores[0].look()
            there = np.flatnonzero(owner != NOBODY)
            self.assertLessEqual(np.count_nonzero(where[owner[there]] != there), seats > 0, 'only who is on his way to a seat has two places')
            self.assertTrue((cores[0].kind_of[there] >= kind[owner[there]]).all(), 'nobody has a place that is too small for him')
            print(f'{kept}+{spare} places and {seats} seats of {kinds} kinds'
                  f'{f", and {sum(map(sum, lent))} that are not always open: {gave[0]} went because of the KV, and {gave[1]} because of a chunk," if kv else ""} '
                  f'for {layers*experts-len(here)} experts: {came} came in 10,000 posts, {aside} of them to the slow card, '
                  f'{moved} got a seat. '
                  f'{len(right)} came ahead of a chunk, which wanted {np.mean(right or [0]):.2f} of them, and {len(wanted)} ahead of a layer of a step, which wanted '
                  f'{np.mean(wanted or [0]):.2f}', flush=True)

    def test_images_and_kv(self):
        """Reclaim just the encoder's places even next to a KV page with the highest number, and reopen them without giving back the KV."""
        till = [ALWAYS]*8+[tiers.PICTURES-1, tiers.PICTURES]*4
        s = State(4, 32, 16, till=till)
        s.lend(tiers.PICTURES-1)
        s.step(0, range(8))
        s.step(1, range(32, 40))
        self.assertCountEqual(s.lend(256+tiers.PICTURES-1), [9, 11, 13, 15])
        self.assertEqual(s.lend(256), [])
        missing, places, *_ = s.step(1, range(32, 40))
        self.assertCountEqual(missing, [33, 35, 37, 39])
        self.assertFalse(set(places) & {9, 11, 13, 15})
        self.assertEqual(s.lend(0), [])
        self.assertTrue({9, 11, 13, 15} <= set(s.step(2, range(64, 72))[1]))

    def test_the_least_used_goes(self):
        """Against counts in floating point: of the places that the hand comes to next, the one whose expert has the smallest count."""
        rng, layers, experts, kept = np.random.default_rng(2), 4, 64, 100
        s, count, last, hand = State(layers, experts, kept), np.zeros(layers*experts), np.zeros(layers*experts), 0
        look, half, off = 32, 16, 0
        for n, (layer, who, _, _) in enumerate(self.posts(rng, layers, experts, 0, 4000)):
            now, owner = n//layers, s.look()[2].astype(int)
            needed, (new, *_) = {int(s.look()[5][e]) for e in who}, s.step(layer, who)
            for e in new:
                some = []
                while len(some) < look:
                    if hand not in needed:
                        some.append(hand)
                    hand = (hand+1) % kept
                    if some and owner[some[-1]] == NOBODY:
                        break
                counts = [0 if owner[p] == NOBODY else count[owner[p]]*2**((last[owner[p]]-now)/half) for p in some]
                place = int(s.look()[5][e])
                self.assertIn(place, some)
                least = min(counts)
                self.assertLessEqual(counts[some.index(place)], least*2**.25)
                off += counts[some.index(place)] > least
                if owner[place] != NOBODY and owner[place] not in new:
                    self.assertEqual(s.look()[5][owner[place]], FAR)
                owner[place] = e
                needed.add(place)
            count[who] = count[who]*2.**((last[who]-now)/half)+1
            last[who] = now
        print(f'{off} times another one of nearly the same count')

    def test_seats_go_to_those_who_are_used(self):
        """A text that uses other experts than those that have the seats: in the end they have them, and hardly anybody comes from RAM any more."""
        layers, experts, rng = 6, 64, np.random.default_rng(3)
        used = np.stack([rng.permutation(experts)[:16]+layer*experts for layer in range(layers)])
        others = np.setdiff1d(np.arange(layers*experts), used.ravel())
        s, came = State(layers, experts, 60, seats=rng.permutation(others)[:60]), []
        for n in range(100*layers):
            layer = n % layers
            came.append(len(s.step(layer, np.sort(rng.permutation(used[layer])[:8]))[0]))
        first, last = (sum(came[i*layers:(i+10)*layers])/10 for i in (3, 90))
        where = s.look()[5]
        print(f'{first:.1f} of {8*layers} come in a step at first, {last:.1f} in the end; {np.sum((where[used] >= 60) & (where[used] != FAR))} of 60 seats are theirs')
        self.assertLess(last, first/10)

    def test_the_cards_have_as_much_to_do(self):
        """One text that goes on, and takes some experts of a layer in every step and others now and then. Both cards compute about half of them, though those of the seats
        are the ones that others use most. And there is a place for everybody who is used, so hardly one has to come in the end."""
        layers, experts, rng = 6, 128, np.random.default_rng(4)
        some = np.stack([rng.permutation(experts)[:40]+layer*experts for layer in range(layers)])
        chance = np.r_[np.ones(4), np.full(6, .5), np.full(30, .1)]             # that a step takes them
        begin = [*some[:, :10].ravel(), *np.setdiff1d(np.arange(layers*experts), some.ravel())[:60]]                    # the seats have those it likes most, and others
        s, came, share = State(layers, experts, 150, seats=rng.permutation(begin)), [], []
        for n in range(400*layers):
            who = np.sort(some[n % layers][rng.random(40) < chance])
            new, places, *_ = s.step(n % layers, who)
            came.append(len(new)), share.append(np.mean(np.array(places) >= 150))
        shares, last = [np.mean(share[i*layers:(i+100)*layers]) for i in (0, 100, 200, 300)], np.sum(came[200*layers:])/200
        print(f'on the seats are {", ".join(f"{x:.2f}" for x in shares)} of those that a step takes. {last:.2f} come in a step')
        self.assertLess(abs(shares[-1]-.5), .15)
        self.assertLess(last, .1)


if __name__ == '__main__':
    unittest.main()
