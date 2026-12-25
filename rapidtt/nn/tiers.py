"""Experts that do not all fit on the cards: in GDDR as many as there is room for, the others in the RAM of the hosts.

nn/moe.py computes an expert where its weights are in GDDR. The experts that a workload uses most stay there. The others are in pinned memory
of the host, which a card on PCIe Gen5 x16 reads with 51 GB/s, and share some places on the card: whoever a row needs is copied to one, and
stays until it goes to somebody else. The cores that copy (kernels/nn_carry.cpp) are borrowed ones (aside.py). They go on beside the programs of
a step. A router tells them which experts its rows take, and while the missing ones come, the others are computed. The host has no part in it: a
recorded step does all of this by itself. They also count how many rows chose every expert, for the next time that somebody has to say who is there
from the beginning: counts().

A chunk needs more experts than there are places, layer after layer. So most of what it needs goes through some places of its own (`spare`), and the
others keep what they have.

The cards divide an expert between them. Those in RAM are divided over the cards that read it, one of each host (`readers`), and those that stay
over the other cards, if there are any: the slots of the others are slower. A tensor is at the same address on all cards. So the memory
that has on some cards what stays is, on the readers, places for those who come. What "stays" is not the same for long: every text uses other experts. A few of
them are exchanged in every step, and the slow card copies those that come to it beside the programs. Of those who are missing it brings an eighth
(kernels/nn_carry_state.hpp). They need a copy in the RAM, too. If that is too small for all, the ones that a workload uses most really stay.

Some of the inner values of an expert can do nothing (weights.Live). Then he has fewer units (moe.py), takes less of the RAM, and comes sooner. The places have some
sizes, as many of each as it takes for the experts that a workload uses most.

The KV takes its pages from the first one on (engine.py), and most of the time it needs few of them. In the others experts have places, too: borrow(). Before somebody
writes to one of these pages the KV gets it back: lend(). Nobody has to wait for more than that program, and whoever was there comes from the RAM again. The same goes for
memory that only chunks use: `results`. The weights of the image encoder have a copy in RAM when there is room. Then experts get places
there as well: the encoder takes them back when an image comes, and keeps them for a few steps in case there are more.

    homes = homes(cards, weights, layers, used)                 # None if the cards have room for all of them
    experts = Experts(cards, weights, name, shape, homes=homes)         # layer after layer
    homes.ready()                                               # when all are there. Or ready(False), and when the KV has its pages, too:
    homes.borrow(planes, pages), homes.start()
    homes.lend(16)                                              # between two programs: from now on the KV has the first 16 of them
    y = experts.step(z, router.step(x, rows, experts), rows)
    homes.end_chunk()                                           # when a chunk has computed what it wants from its experts
    homes.close()                                               # after the last step
"""
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import os
from types import SimpleNamespace

import numpy as np

from ..aside import Aside
from ..placement import host_free
from ..spec import MACHINE
from ..weight_dma import DMASegments, HUGE
from .launch import Kept, Launch
from .moe import BANKS, near, pages, store
from .rows import NONE, STEP, everywhere
from .weights import TILE_BYTES

SPARE = 18 << 30                    # bytes of the RAM that MACHINE says is free: they are for the process, and the experts of a layer on their way
SEGMENT = 1 << 30                   # bytes that are pinned together at most
CORES, SLOTS = 4, 4                 # as in kernels/nn_carry.hpp
SPARE_PLACES = 448                  # for chunks: what a layer lacks, up to 200 experts for 2,048 rows of Mistral 5, and those that come for the next one meanwhile. With
                                    # 256 a layer takes 5 to 13 % longer (computed)
LOADS, BURST = 4*8, 16384           # pieces that a core has room for, and bytes of one: Jobs and Copies of kernels/nn_carry.cpp
NOBODY, ALWAYS, CALM, PICTURES = 0xffffffff, 255, 254, 253   # as in kernels/nn_carry_state.hpp
KEEP = 64                           # steps after an image before the weights make room again
WORK = 320 << 20                    # leave this much of engine.SPARE in one piece: the programs take up to 297 MB (tests/test_nn_whole.py)
FEWEST = 4                          # pages that the KV has at least
KINDS = 14                          # sizes of places at most, if experts have fewer units: each has room for 1/14 of a whole one more. With half as many kinds 5 % more
                                    # bytes come, with twice as many 2 to 3 % fewer (computed for Mistral 5 Flash)


def plan(used, room):
    """used: how often a workload chose every expert [layers, experts]. The `room` most used ones, as a list for every layer."""
    best = np.argsort(-used.ravel(), kind='stable')[:room]
    stay = np.zeros(used.size, bool)
    stay[best] = True
    return [np.flatnonzero(row).tolist() for row in stay.reshape(used.shape)]


Share = namedtuple('Share', 'readers places stay never')


def share(whole, sizes, free, ram, speeds, least, hosts=1):
    """How the cards and the RAM of the hosts divide the experts, whose weights take `whole` bytes. None: all of them fit on the cards. Else `readers` of Homes, how
    many experts have a place for one part of them on a card, how many are there from the beginning, and how many of these have no copy in the RAM. sizes(parts): the bytes
    of every expert in the RAM, the most used ones first, and those of the place that he takes on the cards, if they are divided into so many parts. free: bytes of
    a card for them. ram: those of a host. speeds: bytes a second from there to each card of a host. least: so many places of a card change hands.
    ValueError if there is no room."""
    each = len(speeds)
    cards, missing = hosts*each, whole-free*hosts*each
    if missing <= 0:
        return None
    fast = max(range(each), key=speeds.__getitem__)
    one, every, ram_lacks, card_lacks = tuple(i//each if i % each == fast else None for i in range(cards)), tuple(range(cards)), [], []
    # One card of a host reads for all, and the others keep what they have: then a slow slot holds nobody up. Or all cards read, and divide every expert as if
    # all of them were there. That is better if hardly any has to come, or if the slowest slot is fast enough for its part.
    for readers in (every, one) if missing <= whole//16 or each*min(speeds) > max(speeds) else (one, every):
        parts, own = (len([r for r in some if r is not None]) for some in (readers, readers[:each]))        # of an expert, and those that a host has
        copy, place = (np.cumsum(x) for x in sizes(parts))
        places = int(np.searchsorted(place, max(0, free)*parts, 'right'))
        # What a text uses differs from what others use. So nobody stays for good, unless the RAM is too small for all.
        never = int(np.searchsorted(np.append(0, copy), copy[-1]-max(0, ram)*parts//own))
        stay, change = (places, places) if parts < cards else (never, places-never)
        if stay >= never and change >= least:
            return Share(readers, places, stay, never)
        if places < least:
            card_lacks.append((place[min(least, len(place))-1]-max(0, free)*parts)/parts)
        else:
            short = max(never-stay, least-change)
            ram_lacks.append((copy[never-1]-(copy[never-short-1] if never > short else 0))*own/parts)
    lacks = f'{min(ram_lacks)/1e9:.1f} GB more of the RAM of every host' if ram_lacks else f'{min(card_lacks)/1e9:.1f} GB more of every card'
    raise ValueError(f'the experts take {whole/1e9:.1f} GB. Beside all else there are {max(0, free)/1e9:.1f} GB for them on every card ({cards}), and '
                     f'{max(0, ram)/1e9:.1f} in the RAM of every host ({hosts}). They need {lacks}')


def bytes_of(shape, format):
    """Of the weights of an expert."""
    tile = TILE_BYTES[format]
    return shape.io//32*shape.inner//32*((1+shape.gated)*tile+(TILE_BYTES['mxfp4'] if format == 'bfp2_t' else tile))


def moving(shape, chunks):
    """Experts of a step in a layer at most, places that are for chunks, and how many places of a card change hands at least: a step can come while a chunk
    has all experts of its layer there."""
    most, spare = min(STEP*shape.chosen, shape.experts), min(SPARE_PLACES, shape.experts) if chunks else 0
    return most, spare, most+max(most, shape.experts if chunks else 0)+spare


def minimum(shape, layers, format, hosts, cards, ram_gib):
    """Per card, with full-size places. Either all read RAM and keep a moving ring, or each reader shares places with keepers."""
    unit, count, least = bytes_of(shape, format), shape.experts*layers, moving(shape, True)[-1]
    never = max(0, count-hosts*max(0, (ram_gib << 30)-SPARE)//unit)
    places = min(count, never+least)
    if cards > 1:
        places = min(places, cards*max(never, least))
    return -(-(places*unit)//(hosts*cards))


class Sizes:
    """Of the experts of some layers, [(name, moe.Shape)], on cards that divide each of them into so many parts. used: how often a workload chose every one [layers, experts].
    kinds: whether there are places of several sizes."""
    def __init__(self, weights, layers, used, kinds=True):
        (name, self.shape), *_ = layers
        formats = {n: tuple(weights.format(f'{n}.{m}') for m in ('up', 'down')) for n, _ in layers}
        if other := next((n for n in formats if formats[n] != formats[name]), None):        # everybody can come to any place, and the cores have one program for all
            raise ValueError(f'{other} has up and down in {" and ".join(formats[other])}, and {name} in {" and ".join(formats[name])}: all experts have to be alike')
        self.names, self.live, self.kinds, self.count = [n for n, _ in layers], getattr(weights, 'live', None), kinds, len(layers)*self.shape.experts
        self.order, self.bytes = np.argsort(-used.ravel(), kind='stable'), bytes_of(self.shape, formats[name][0])      # the most used ones first

    def whole(self, parts):
        """Units (moe.py) of one that has all of his inner values."""
        return self.shape.inner//32//self.shape.columns//parts

    def of(self, parts):
        """weights.Live, if it has them in so many parts."""
        return self.live if self.live and self.live.shares == parts else None

    def units(self, parts):
        """[layers, experts]"""
        live = self.of(parts)
        return np.stack([live.units(n) for n in self.names]).astype(int) if live else np.full((len(self.names), self.shape.experts), self.whole(parts))

    def rooms(self, parts):
        """For how many units the places of each kind have room, the smallest first."""
        whole = self.whole(parts)
        step = max(1, whole//KINDS)
        return np.unique([whole, *(np.minimum(whole, -(-np.unique(self.units(parts))//step)*step) if self.kinds else ())])

    def __call__(self, parts):
        """For share(): the bytes of every expert, and of the place that he takes."""
        units, rooms, unit = self.units(parts).ravel()[self.order], self.rooms(parts), self.bytes//self.whole(parts)
        return units*unit, rooms[np.searchsorted(rooms, units)]*unit


def divide(sizes, free, least, hosts, cards):
    """share() on this machine, `cards` of each of so many hosts."""
    try:
        return share(sizes.count*sizes.bytes, sizes, free, MACHINE.ram-SPARE, [MACHINE.from_ram(i) for i in range(cards)], least, hosts)
    except ValueError as e:
        raise ValueError(f'{e}. (config/machines/{MACHINE.name}.json: {MACHINE.gddr_gib} GiB of a card, and of the RAM of a host {MACHINE.ram_gib}, of which '
                         f'{SPARE >> 30} are for the process)') from None


def ram_left(weights, layers, hosts):
    """Bytes of the RAM of a host that nobody needs, if it has a copy of its part of all experts of `layers`, as homes() gets them."""
    copies, _ = Sizes(weights, layers, np.zeros((len(layers), layers[0][1].experts)))(hosts)
    return MACHINE.ram-SPARE-int(copies.sum())//hosts


def require(weights, layers, hosts, cards, beside=0, chunks=True):
    """ValueError if the experts of `layers`, as homes() gets them, have no room on so many cards of each of `hosts` hosts, even if nothing was there but the
    other weights and `beside` bytes on every card. It looks at the index of the set alone: before a card is opened, and before weights are read. homes()
    knows all that there is, and may still find that there is no room."""
    name, shape = layers[0]
    theirs = {f'{n}.{m}' for n, _ in layers for m in ('up', 'down')}
    others = sum(weights.size(n) for n in weights.tensors if n not in theirs)
    try:
        divide(Sizes(weights, layers, np.zeros((len(layers), shape.experts))), (MACHINE.gddr_gib << 30)-others//(hosts*cards)-beside, moving(shape, chunks)[2], hosts,
               cards)
    except ValueError as e:
        raise ValueError(str(e).replace('They need', 'They need at least')) from None


def homes(cards, weights, layers, used=None, reserve=1536 << 20, chunks=False):
    """What Experts gets for `layers`, [(name, moe.Shape)], if they are loaded now, after all else: None if all of them fit on the cards.
    used: how often a workload chose every expert [layers, experts]. If it is None, usage.npy in the set of the weights says it. reserve: bytes of a card for
    all that comes later. chunks: whether there will be any."""
    shape = layers[0][1]
    free = cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.DRAM).largest_contiguous_bytes_free_per_bank*BANKS-reserve
    most, spare, least = moving(shape, chunks)
    if used is None and (weights.folder/'usage.npy').exists():
        used = np.load(weights.folder/'usage.npy')[:len(layers)]
    used = np.zeros((len(layers), shape.experts)) if used is None else used
    for kinds in True, False:
        sizes = Sizes(weights, layers, used, kinds)
        how = divide(sizes, free, least, cards.n//cards.per_host, cards.per_host)
        if how is None:
            return None
        parts, own = (len([r for r in some if r is not None]) for some in (how.readers, how.readers[:cards.per_host]))
        units, rooms = sizes.units(parts), sizes.rooms(parts)
        # The ring has places like those of these. Everybody can take one of the largest kind: of those there have to be enough
        ring = sizes.order[0 if parts < cards.n else how.never:how.places]
        places = np.bincount(np.searchsorted(rooms, units.ravel()[ring]), minlength=len(rooms))
        if places[-1] >= least:
            break
    copy, _ = sizes(parts)
    if (pinned := int(copy[how.never:].sum())*own//parts) > (there := host_free()):       # the kernel would end this process, or others
        raise MemoryError(f'{pinned/1e9:.1f} GB of experts go into the RAM of this host, and {there/1e9:.1f} GB of it are free. '
                          f'config/machines/{MACHINE.name}.json says {MACHINE.ram_gib} GiB')
    often = getattr(weights, 'often', None)
    return Homes(cards, plan(used, how.stay), 0 if parts < cards.n else places, most, how.readers, spare, plan(used, how.never), units=units, rooms=rooms,
                 live=sizes.of(parts), often=often if often and often.shares == parts else None)


class Homes:
    def __init__(self, cards, stay, places, most, readers=(0,), spare=0, never=None, units=None, rooms=None, live=None, often=None):
        """stay: for every layer the experts that do. places: for others, besides those in the memory of what stays on other cards: so many, or so many of each kind.
        most: experts of a step in a layer. readers: for every card which part of the experts in RAM it reads, or None. spare: so many of the places are
        for chunks. The others have to be enough for a layer and `most`: a step can come while a chunk keeps all experts of its layer there, and the cores
        that carry do not look whether there is a place. never: for every layer those of `stay` that have no copy in the RAM, so they never leave: by
        default none. On a card that reads the RAM itself all of them stay for good. units: those of every expert [layers, experts], and rooms: for how many the
        places of each kind have room, the smallest first. None: all experts have as many, and all places are as large. live: whose units these are (weights.Live).
        often: a weights.Often: whoever comes to the ring leaves there the rows of `down` that are seldom needed, and the cores of a step read them there. So the ring has places
        for more of them (moe.near())."""
        if len(readers) != cards.n:
            raise ValueError(f'readers names {len(readers)} cards, there are {cards.n}')
        self.cards, self.stay, self.extra, self.most, self.readers, self.spare = cards, stay, places, most, readers, spare
        self.units, self.rooms, self.live, self.often = units, rooms, live, often
        self.parts = len([r for r in readers if r is not None])
        self.keepers = [i for i, r in enumerate(readers) if r is None] or list(range(cards.n))
        if len(self.keepers) != self.parts:
            raise ValueError(f'{len(self.keepers)} cards have what stays, {self.parts} what comes: their parts of an expert are not equal')
        self.never = stay if None not in readers or len(stay) < 3 else never or [[]]*len(stay)          # 3: State::TURNS of nn_carry_state.hpp
        self.moves = None in readers and any(set(some)-set(others) for some, others in zip(stay, self.never))           # whether cards exchange experts
        self.mine = range(cards.first, cards.first+cards.per_host)
        # The memory that each card reads. For each layer who is there. [kind, address, till] of the places in the ring, and [kind, address, till, who] of the seats. till: how
        # many pages the KV can have while somebody is there, by `grain`, or ALWAYS, CALM, PICTURES. Where the routers read who is where, a tensor for each layer: Experts puts them here
        self.memory, self.away, self.spots, self.seats, self.places, self.asides = {}, [], [], [], [], []
        self.below, self.marks = [], []                 # [address, bytes in a bank] on the readers of what stays on the other cards. For each layer a tensor with the marks of `often`
        self.kv, self.pages_of_kv, self.programs = [], 0, Kept()     # the address of each part of the KV, and the bytes of a page there in every bank; how many it has
        self.grain = 1                                  # so many of these pages count as one for the cores that carry, which have a byte for it
        self.results = None                             # a tensor in the GDDR for what the experts of a chunk give. Each chunk posts before it writes there, so experts
                                                        # have places in it as long as none comes
        self.pictures, self.keep_images = False, 0             # the encoder has its weights, and for how many more steps it wants them
        self.post_bytes = -(-(8+2*most)//64)*64         # kernels/nn_carry.hpp
        # The borrowed cores are there when the first router is made ready: it has to know where they are.
        for i in self.mine:
            self.asides.append(Aside(cards.tt, cards.mesh, CORES, divmod(i, cards.shape[1])))
        (self.x, self.y), *others = self.asides[0].places
        if any(a.places != [(self.x, self.y+k) for k in range(CORES)] for a in self.asides):
            raise RuntimeError(f'the cores beside the programs do not stand below each other: {[a.places for a in self.asides]}')
        self.box = self._room(SLOTS*self.post_bytes+64)

    def slow(self, layer=0):
        """Whether the slow card brings some of those who are missing in a step at this layer: if there are seats enough for all that a chunk and a step can need
        there at the same time, and a router comes behind it (State::TURNS of kernels/nn_carry_state.hpp)."""
        return layer < len(self.stay)-2 and sum(till == ALWAYS for _, _, till, _ in self.seats) > self.units.shape[1]+self.most+1

    def _plan(self, load):
        """How large everybody is, and where he stands in the RAM: [layers, experts, 2], the segment and the first byte there."""
        shape, whole = (len(self.stay), load.count), load.units(self.parts)
        if self.units is None:
            self.units, self.rooms = np.full(shape, whole), [whole]
        self.rooms, self.pages, self.unit = np.array(self.rooms), load.pages, load.pages//BANKS*load.bytes        # of a unit the pages, and the bytes in a bank
        self.often = self.often if load.sparse else None
        self.near = near(load.shape, load.up, self.often.kept) if self.often else self.unit               # and those of them that come to the ring
        self.kind, self.spot, self.lengths = np.searchsorted(self.rooms, self.units), np.zeros((*shape, 2), int), []
        self.there = np.ones(shape, bool)               # who has a copy
        for layer, never in enumerate(self.never):
            self.there[layer, list(never)] = False
        for layer, e in np.argwhere(self.there):
            size = self.units[layer, e]*self.unit*BANKS
            if not self.lengths or self.lengths[-1]+size > SEGMENT:             # an expert is in one piece
                self.lengths.append(0)
            self.spot[layer, e] = len(self.lengths)-1, self.lengths[-1]
            self.lengths[-1] += size

    def keep(self, load):
        """The experts of the next layer. load: moe.Load. Returns the tensor with those that stay, None if there are none, and [cards, experts, 2]: address and units of
        each. For one that comes from RAM the address is NONE, or if cards exchange experts what nn_carry.hpp says."""
        cards, layer, experts, held = self.cards, len(self.away), load.count, None
        if not layer:
            self._plan(load)
        units, kind, stay = self.units[layer], self.kind[layer], sorted(self.stay[layer])
        gone, first = sorted(set(range(experts))-set(stay)), np.cumsum([0, *self.rooms[kind[stay]]*load.pages]).tolist()        # the first page of everybody who stays
        where, pages, begin = np.zeros((cards.n, experts, 2), '<u4'), {}, dict(zip(stay, first))
        for part in {self.readers[i] if self.readers[i] is not None else self.keepers.index(i) for i in self.mine}:
            keeper, reader = (next((i for i in self.mine if some(i) == part), None) for some in (
                lambda i: self.keepers.index(i) if i in self.keepers else None, lambda i: self.readers[i]))
            if stay and keeper is not None:
                pages[keeper] = np.zeros((first[-1], load.bytes), np.uint8)
            which = [e for e in range(experts) if e in begin and keeper in pages or self.there[layer, e] and reader is not None]
            rooms = self._rooms(reader, layer, which) if reader is not None else {}

            def give(i, some, which=which, to=pages.get(keeper), rooms=rooms):
                if (e := which[i]) in begin and to is not None:
                    to[begin[e]:][:len(some)] = some
                if e in rooms:                          # in RAM one bank behind the other
                    rooms[e].reshape(BANKS, -1, load.bytes)[:] = some.reshape(-1, BANKS, load.bytes).swapaxes(0, 1)
            load.each(which, part, self.parts, give, self.live, self.often)
            for e, room in rooms.items():
                self.memory[reader].add(*self.spot[layer, e], room)
        if stay:
            some = next(iter(pages.values()))           # it stands on the readers, too, until somebody comes there
            held = store(cards, [pages.get(i, some) for i in self.mine])
            address = held.buffer_address()+np.array(first[:-1])//BANKS*load.bytes
            where[:, stay, 0], where[np.ix_(self.keepers, stay, [1])] = address, units[stay, None]
            if self.readers[self.keepers[0]] is None:   # the readers have places there
                if self.near == self.unit:
                    self.spots += [(kind[e], a, ALWAYS) for e, a in zip(stay, address)]
                self.below.append((held.buffer_address(), first[-1]//BANKS*load.bytes))
                self.seats += [(kind[e], a, ALWAYS, layer*experts+e) for e, a in zip(stay, address) if self.there[layer, e]]
        if self.often:
            self.marks.append(self._marks(load.name, experts))
        for i in self.mine:
            if self.readers[i] is not None:
                where[i, gone] = np.stack([units[gone] << 2 | 1 if self.moves else np.full(len(gone), NONE), units[gone]], 1)
                if self.moves:
                    where[self._beside(i), gone, 0] = units[gone] << 2 | 2
        self.away.append(gone)
        return held, where

    def _marks(self, name, experts):
        """For the cores of a step: of every expert in a page, and there of each of his units, which rows of `down` come first. A bit for each, the lowest one of a word first."""
        def part(card):
            return self.keepers.index(card) if self.readers[card] is None else self.readers[card]

        def table(part):
            each = self.often.marks(name, part)
            out = np.zeros((experts, -(-int(self.rooms[-1])*each[0].shape[1]//64)*64), np.uint8)
            for e, x in each.items():
                out[e, :x.size] = x.reshape(-1)
            return out.view('<u4')
        tables = {p: table(p) for p in {part(i) for i in self.mine}}
        some = next(iter(tables.values()))              # what the cards of another host get, that one knows
        return self.cards.put(np.stack([tables.get(part(i), some) for i in range(self.cards.n)])[:, None], self.cards.tt.uint32, split=0,
                              layout=self.cards.tt.ROW_MAJOR_LAYOUT)

    def _beside(self, card):
        """The card of the same host with the same part of the experts that stay."""
        beside = self.keepers[self.readers[card]]
        if beside not in self.mine:
            raise ValueError(f'card {card} reads the RAM, and card {beside} of another host has what it would exchange')
        return beside

    def _device(self, card):
        return SimpleNamespace(get_device_ids=lambda: [self.cards.mesh.get_device_ids()[card-self.cards.first]])

    def _rooms(self, card, layer, which):
        """{expert: the memory for him that this card reads}, for those of a layer who have a copy."""
        if card not in self.memory:
            self.memory[card] = DMASegments(self.cards.tt, self._device(card), self.lengths, 0)
        return {e: self.memory[card].room(*self.spot[layer, e], int(self.units[layer, e])*self.unit*BANKS) for e in which if self.there[layer, e]}

    def ready(self, start=True):
        """All layers are there: now their addresses in RAM are known, and the cores that copy begin, or start() lets them."""
        try:
            self._prepare()
            if start:
                self.start()
        except BaseException:
            self.close()                                # a core that is at work when the card is closed can leave it stuck
            raise

    def _prepare(self):
        """What takes memory of the cards."""
        cards, tt, (layers, experts) = self.cards, self.cards.tt, self.units.shape
        away = np.full((cards.n, layers, experts, 2), NONE, '<u4')
        for card, memory in self.memory.items():
            segment, first = self.spot[self.there].T
            for i in (card, self._beside(card)) if self.seats else (card,):     # the same memory has other addresses for another card
                table = memory.table if i == card else memory.also(self._device(i))
                address = (table[:, 0] | table[:, 1].astype(np.uint64) << np.uint64(32))[segment]+first.astype(np.uint64)
                away[i, self.there] = np.stack([address & np.uint64(0xffffffff), address >> np.uint64(32)], 1)
        if self.near < self.unit and self.below:
            self._divide([(a, bytes, 0) for a, bytes in self.below], ALWAYS, self.spots, self.near, [self.kind[layer, e] for layer, some in enumerate(self.stay) for e in some])
        if (extra := np.broadcast_to(self.extra, len(self.rooms)) if np.ndim(self.extra) else np.eye(len(self.rooms), dtype=int)[-1]*self.extra).any():
            kinds = np.repeat(range(len(self.rooms)), extra)
            units = np.cumsum(np.append(0, self.rooms[kinds]))
            page = self.unit*BANKS//self.pages
            self.room = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((int(units[-1])*self.pages, page//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT,
                                                                   buffer_type=tt.BufferType.DRAM), cards.mesh)
            if self.near < self.unit:
                self._divide([(self.room.buffer_address(), int(units[-1])*self.unit, 0)], ALWAYS, self.spots, self.near, kinds)
            else:
                self.spots += [(kind, a, ALWAYS) for kind, a in zip(kinds, self.room.buffer_address()+units[:-1]*self.unit)]
        if x := self.results:
            self._cut([(x.buffer_address(), x.buffer_num_pages()//BANKS*x.buffer_aligned_page_size(), 0)])
        self.late = everywhere(cards, 4*self.most+16)   # and behind it `news` of kernels/nn_carry.hpp
        self.stage = pages(cards, CORES, 8*experts+64)
        self.table = cards.put(away.reshape(cards.n, 1, layers, -1), tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT)

    def borrow(self, planes, pages):
        """Experts get places in the KV, too. planes: its tensors, which all have `pages` pages of it, one behind the other. All of the places are closed until lend()."""
        self.pages_of_kv, self.grain = pages, -(-pages//(PICTURES-1))
        for x in planes:
            rows, size = x.buffer_num_pages()//pages, x.buffer_aligned_page_size()
            if rows % BANKS:
                raise ValueError(f'a page of the KV has {rows} pages of the memory')
            self.kv.append((x.buffer_address(), rows//BANKS*size))
        self._cut([(address, pages*page, page) for address, page in self.kv])

    def borrow_images(self, streams, room):
        """After the encoder is ready and before start(). Its streams are the same on all cards: one copy in the RAM of a host, if there is room for all."""
        cards, tt = self.cards, self.cards.tt
        parts = [(x.buffer_address(), x.buffer_num_pages()//BANKS*x.buffer_aligned_page_size(), 0) for x in streams]
        lengths = [n*BANKS for _, n, _ in parts]
        if sum(-(-n//HUGE)*HUGE for n in lengths) > room:
            return False
        self.memory['images'] = memory = DMASegments(tt, self._device(cards.first), lengths, 0)
        for i, x in enumerate(streams):
            # A page in each bank, repeatedly. Put one bank behind the other, as for the experts.
            a = cards.read_all([x], same=1)[0][0].reshape(-1, BANKS, x.shape[-1])
            data = memory.room(i, 0, lengths[i])
            data.view('<u4').reshape(BANKS, -1, x.shape[-1])[:] = a.swapaxes(0, 1)
            memory.add(i, 0, data)
        table = np.zeros((cards.n, len(parts), 16), '<u4')
        for i in self.mine:
            table[i] = memory.table if i == cards.first else memory.also(self._device(i))
        table[:, :, 2], table[:, :, 3] = [a for a, _, _ in parts], lengths
        self.image_table = cards.put(table, tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT)
        self._restore(0, 0)                             # compile before anything is recorded
        self._cut(parts, PICTURES)
        return True

    def reserve(self):
        """After the KV has its pages and before the recordings take their temporary places."""
        tt = self.cards.tt
        n = min(440_000_000, max(self.cards.holes())-WORK)//(BANKS*BURST)
        if n > 0:
            self.rest = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((n*BANKS, BURST//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT,
                                                                  buffer_type=tt.BufferType.DRAM), self.cards.mesh)
            self._cut([(self.rest.buffer_address(), n*BURST, 0)], ALWAYS)

    def _cut(self, parts, till=CALM):
        """Places in other memory, for the ring and for seats. parts: address, and in every bank the bytes, and of these the bytes of a page of the KV, or 0."""
        some = [kind for kind, *_ in self.spots]
        if self.near == self.unit:
            return self._divide(parts, till, self.spots, self.unit, some, self.seats)
        self._divide(parts, till, self.spots, self.near, some)
        if self.seats:
            self._divide([x for x in parts if self._again(x[2], till)], till, self.seats, self.unit, [kind for kind, *_ in self.seats])

    def _again(self, page, till):
        """Whether there can be a seat in memory that somebody else wants back at times: who loses it to a chunk can need another one."""
        return page or till != CALM or self.slow()

    def _divide(self, parts, till, places, unit, kinds, beside=None):
        """Adds places in these parts, for experts that take `unit` bytes of a bank for each of their units. The places that the KV needs last come first, and of every size there are as
        many as among `kinds`. beside: places for seats that are the same."""
        share, given = np.bincount(kinds, minlength=len(self.rooms))/len(kinds), np.zeros(len(self.rooms))
        left, seats = {i: bytes for i, (_, bytes, _) in enumerate(parts)}, places is self.seats                  # left: below the places of a part
        while left:
            i = max(left, key=lambda i: left[i]/parts[i][1])
            address, _, page = parts[i]
            fits = [k for k, room in enumerate(self.rooms) if left[i]-room*unit >= FEWEST*page]
            if not fits:
                del left[i]
                continue
            k = max(fits, key=lambda k: share[k]*(given.sum()+1)-given[k])
            left[i], given[k] = int(left[i]-self.rooms[k]*unit), given[k]+1
            place = k, address+left[i], left[i]//page//self.grain if page else till
            places.append((*place, NOBODY) if seats else place)
            if beside and self._again(page, till):
                beside.append((*place, NOBODY))

    def _known(self, ring, seats):
        """Bytes of what a core that carries knows if there are so many places: kernels/nn_carry.cpp, and State of nn_carry_state.hpp. A multiple of 64"""
        layers, experts = self.units.shape
        state = 8*layers*experts+4*(ring+seats+2*-(-(ring+seats)//32)+2*layers)+2*(self.spare+self.spare % 2)-(-(ring+seats)//4)*4
        return -(-(4*(2*layers*experts+5*self.most+12+6*experts+272+6*ring+2*seats+layers)+state+2*experts+layers*experts)//64)*64

    def _fit(self, room):
        """The cores that carry have so many bytes for what they know. If that is too little for all places the KV keeps some, those that it would want back first."""
        for least in range(ALWAYS+1):
            some = [[place for place in places if place[2] >= least] for places in (self.spots, self.seats)]
            if self._known(*map(len, some)) <= room:
                break
        self.spots, self.seats = some

    def start(self):
        """The cores that copy begin. They go on until close()."""
        cards, tt, (layers, experts) = self.cards, self.cards.tt, self.units.shape
        self.used, marks, news = (self._room(n) for n in (4*layers*experts, 16*CORES, 32*16))
        self._fit(min(a.left() for a in self.asides)-LOADS*BURST)
        # The places of a kind stand together, and the last ones, those of chunks, are nobody else's
        self.spots.sort(key=lambda spot: (spot[0], spot[2] == ALWAYS)), self.seats.sort(key=lambda seat: seat[0])
        ring, seats, kinds = len(self.spots), len(self.seats), len(self.rooms)
        if self.spare and sum(till == ALWAYS for *_, till in self.spots) < experts:
            raise ValueError(f'{ring} places for the {experts} experts of a layer: a chunk can take all of them')
        if any(kind+1 != kinds or till != ALWAYS for kind, _, till in self.spots[ring-self.spare:]):
            raise ValueError(f'of {ring} places are not {self.spare} as large as any expert')
        begins = [[sum(kind < k for kind, *_ in some) for k in range(kinds)]+[len(some)] for some in (self.spots[:ring-self.spare], self.seats)]
        tills = np.array([place[2] for place in (*self.spots, *self.seats)], np.uint8)
        where = [*(address for _, address, _ in self.spots), *(address for _, address, _, _ in self.seats), *(who for *_, who in self.seats),
                 *(t.buffer_address() for t in self.places), *begins[0], *begins[1], *self.rooms, *self.units.astype(np.uint8).ravel().view('<u4'),
                 *np.pad(tills, (0, -len(tills) % 4)).view('<u4')]
        self.where = cards.put(np.array([where], '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
        known = self._known(ring, seats)
        buffer, memory = self._room(max(LOADS*BURST, 4*len(where))), self._room(known)
        tt.synchronize_device(cards.mesh)               # those cores do not wait for what is under way
        for i, a in zip(self.mine, self.asides):
            common = a.stop, self.box, self.late.buffer_address(), self.used, marks, buffer, memory, *(
                t.buffer_address() for t in (self.table, self.where, self.stage)), news
            reads = self.readers[i] is not None
            a.start([a.kernel('nn_carry', 0, lambda i: [i], common, ring=ring, seats=seats, kinds=kinds, bytes=self.near if reads else self.unit, whole=self.unit, layers=layers, experts=experts,
                              places=4*len(where), spare=self.spare, reads=reads, slow=self.slow(),
                              known=known, all=cards.grid.x*cards.grid.y, post=self.most, aside_x=self.x, aside_y=self.y,
                              simulated='RAPIDTT_SIMULATED' in os.environ)])

    def lend(self, count, pictures=None):
        """A program between two others, and not while somebody computes with the experts of a chunk: from now on the KV has its first `count` pages, and experts can have places
        in the others. If it has more of them than before these are 0."""
        if pictures is None:
            pictures = self.pictures
        if pictures == self.pictures and (not self.kv or count == self.pages_of_kv):
            return
        pages = -(-count//self.grain) | (pictures << 8)
        common = [self.box, pages, self.pages_of_kv, max(0, count-self.pages_of_kv), *(v for part in self.kv for v in part)]

        def build(common):
            p = Launch(self.cards)
            p.buffer(0, p.all, 'uint32', 1, page=BURST)
            p.semaphore()
            p.move('nn_lend', p.all, common=common, all=len(p.all), post=self.most, aside_x=self.x, aside_y=self.y)
            return p
        self.programs.run('lend', [common], build, self.where, self.where)
        self.pages_of_kv, self.pictures = count, pictures

    def _restore(self, first, end):
        p = Launch(self.cards)
        p.buffer(0, range(CORES), 'uint32', 16, page=BURST)
        p.move('nn_vision_restore', range(CORES), common=[self.image_table.buffer_address(), first, end], post=self.most, simulated='RAPIDTT_SIMULATED' in os.environ)
        p.run(self.image_table, self.image_table)

    def image(self, work):
        """Run the encoder. Others can have a step even between pieces of the copy: on a slow slot all of it would take a quarter of a second."""
        if not self.pictures:
            speed = min(50e9, *(.9*MACHINE.from_ram(i) for i in range(self.cards.per_host)))
            ends, first = np.cumsum(self.memory['images'].table[:, 3], dtype=int), 0
            self.lend(self.pages_of_kv, True)
            try:
                while first < len(ends):
                    start = ends[first-1] if first else 0
                    end = max(first+1, int(np.searchsorted(ends, start+.025*speed, 'right')))
                    yield 1e3*(ends[end-1]-start)/speed
                    self._restore(first, end)
                    first = end
            except BaseException:                       # a cancelled request may have left a partial copy
                self.lend(self.pages_of_kv, False)
                raise
        self.keep_images = 0
        try:
            return (yield from work)
        finally:
            self.keep_images = KEEP

    def step(self):
        """Both hosts count the same steps, not seconds. Nobody can take the weights during a copy or a layer of the encoder."""
        if self.keep_images:
            self.keep_images -= 1
            if not self.keep_images:
                self.lend(self.pages_of_kv, False)

    def end_chunk(self):
        """A program behind all others of a chunk: from now on the places of its experts are for whoever comes next."""
        p = Launch(self.cards)
        p.buffer(0, p.all[:1], 'uint32', 1, page=64)
        p.move('nn_carry_over', p.all[:1], common=[self.box], post=self.most, aside_x=self.x, aside_y=self.y)
        p.run(self.where, self.where)

    def _room(self, bytes):
        """The address of so many bytes on the borrowed cores of all cards."""
        address, *others = [a.room(-(-bytes//64)*64) for a in self.asides]
        if any(o != address for o in others) or address % 64:
            raise RuntimeError(f'the borrowed cores of the cards have other addresses: {address}, {others}')
        return address

    def _said(self, word, card=0):
        """What the first core that carries of a card of this host has said behind the posts: nn_carry.hpp"""
        return int(self.asides[card].read(0, self.box+SLOTS*self.post_bytes+4*word)[0])

    def copied(self):
        """How many experts have come from RAM since the cards were opened because somebody needed them, with those that came for the next layer of a
        chunk: guessed()."""
        return self._said(1)+self.beside()

    def beside(self):
        """How many of them the slow card has brought."""
        return self._said(1, 1)-self._said(2, 1) if self.seats else 0

    def volume(self):
        """The bytes of all that has come, with those that were exchanged, as so many experts that have all of their units."""
        return sum(self._said(5, i) for i in range(1+bool(self.seats)))/self.rooms[-1]

    def guessed(self):
        return self._said(4)

    def exchanged(self):
        """How many experts have gone from one card to the other since the cards were opened."""
        return self._said(2)

    def counts(self):
        """How often every expert was chosen, [layers, experts], since the cards were opened: what `used` of homes() wants. The rows of a chunk count
        one by one, those of a step together."""
        layers, experts = self.table.shape[-2], self.table.shape[-1]//2
        return self.asides[0].read(0, self.used, layers*experts).reshape(layers, experts)

    def close(self):
        """Before the cards are closed, and after the last step."""
        if self.asides:
            self.cards.tt.synchronize_device(self.cards.mesh)
        while self.asides:
            self.asides.pop().close()
        while self.memory:
            self.memory.popitem()[1].close()
