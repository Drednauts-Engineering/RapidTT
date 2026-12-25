"""The experts of a chunk that live in host RAM come beside the programs, a layer ahead of their use: on the hub of every host.

A whole chunk uses nearly all experts of a layer. So while the cards compute a layer the borrowed cores (expert_fetch.py) bring all those of the
next one that have no home of their own, and nobody has to guess which ones it will be. The only host computes the experts of a layer in two turns,
a shard in each (chunk_experts_few.py). Of two hosts each has one shard, and one turn (chunk_layer_four.admission). What comes from host RAM for a turn is a
lot. It gets the homes that the same turn of the layer before has read for the last time: behind that turn a program in the queue of the card asks
for the lot (v41_chunk_expert_ask.cpp), and before its own turn another one waits until it is there (v41_chunk_expert_wait.cpp). So one layer needs homes: about 360 of
the only card, and 110 of one of two hosts with two cards each.

These homes are the steps'. borrow() takes all replaceable homes of some layers, and give_back() returns them, empty. Steps of other sequences may
run between two layers of a chunk. Meanwhile they read the experts of these layers from host RAM, as those that never get a home.

A chunk of few rows uses fewer experts, and is through with a layer before all of them could come. So its lots are smaller (Lots.few): they have the
experts that the calibration uses most, as many as can come in the time between the experts of two layers, but none that begins with a replaceable home
of its own, for the programs find those. They read the others from host RAM themselves. The plans of the only host do not have such lots.
"""
from copy import copy

import numpy as np

from ..spec import HUB, LAYOUT, MODEL
from .expert_packets import WIDTHS
from .step_commands import Commands
from .weight_stream import host_u32

EXPERTS, LAYERS = MODEL.moe.experts, range(MODEL.depth-1)       # the last layer has no experts in a chunk: only its windows are needed
RECORD = 16                     # bytes of an aside::Record
ENOUGH = 1700                   # rows of a chunk that uses so many experts that all of them may come (tests/test_v41_chunk_expert_fetch_cards.py)


def turns(rank, layer):
    """The shards of a host in the order in which a layer computes them."""
    home = LAYOUT.first_shard(layer)
    return [shard for shard in (1-home, home) if shard in LAYOUT.shards_of(rank)]


def share(rank, ram, slots):
    """Which homes the experts get. ram: (layer, expert) of all that live in the RAM of this host. slots: {layer: ((expert, gate, up, down), ...)},
    the replaceable homes. Returns the layers whose homes the chunk borrows, and {(layer, turn): {expert: (gate, up, down)}}, the experts by their
    IDs. None if there are not enough homes."""
    lots = {(layer, turn): [eid for eid in range(shard, EXPERTS, LAYOUT.expert_shards) if (layer, eid) in ram]
            for layer in LAYERS for turn, shard in enumerate(turns(rank, layer))}
    sizes = [max(len(lot) for (_, turn), lot in lots.items() if turn == t) for t, _ in enumerate(turns(rank, 0))]
    donors, homes = [], []
    for layer in sorted(slots, key=lambda layer: (-len(slots[layer]), layer)):          # of as few layers as possible
        if len(homes) < sum(sizes):
            donors.append(layer)
            homes += [tuple(map(int, home)) for _, *home in slots[layer]]
    if len(homes) < sum(sizes):
        return None
    return donors, {(layer, turn): dict(zip(lot, homes[turn*sizes[0]:])) for (layer, turn), lot in lots.items()}


class Lots:
    """The lots of all layers, as the programs of a chunk and their tables need them. See above."""
    borrowed = False            # the homes
    asked = None                # those of whose lots somebody has asked for the first layer's, or will do so at the end of the chunk that runs
    now = then = None           # those of the chunk that runs, and of the one behind it: see of_rows()

    def __init__(self, q, donors, lots, enough=ENOUGH, few=None):
        """q: a Graph of the hub, which outlives the chunks. enough: rows of a chunk that takes these lots. few: {rows: experts of a lot}, for the
        plans of so many rows."""
        from .expert_jobs import _panel_cache
        self.dev, self.lots, self.rank, self.enough, dev = q.dev, lots, q.rank, enough, q.dev
        def first(layer, lot, most):
            there = () if layer in donors else {eid for eid, *_ in dev.panel_slots.get(layer, ())}
            return dict(zip(sorted(lot.keys()-there, key=lambda eid: (-int(dev.prior[layer, eid]), eid))[:most], lot.values()))
        self.few = {rows: Lots(q, (), {(layer, turn): first(layer, lot, most) for (layer, turn), lot in lots.items()}, rows)
                    for rows, most in (few or {}).items()}
        self.caches, layer = {}, q.layer
        for q.layer in donors:
            _panel_cache(q, dev.panel_slots[q.layer])
            self.caches[q.layer] = q.weights['panel.cache', q.layer]
        q.layer = layer
        lists = [self.records(*key) for key in sorted(lots)]
        self.at = {key: (i, len(some)) for i, (key, some) in enumerate(zip(sorted(lots), lists))}
        table = np.zeros((len(lists), max(16, -(-4*max(map(len, lists))//16)*16)), 'I')
        for row, some in zip(table, lists):
            row[:4*len(some)] = np.array(some, 'I').reshape(-1)
        self.lists, self.tickets = q.const(table), q.const(np.zeros((2, 16), 'I'))
        self.fault = q.const(np.zeros((1, 16), 'I'))            # not 0 any more: something did not come
        own = copy(q)
        own.ops, own.order = [], []
        for turn, _ in enumerate(turns(self.rank, 0)):
            self.post(own, 0, turn)
        self.first = Commands([own], own.order)

    @classmethod
    def of(cls, q, enough=ENOUGH, few=None):
        """None if nothing comes from host RAM, or if there is no room for it."""
        dev = q.dev
        shared = share(q.rank, dev.ram, dev.panel_slots) if dev.ram and getattr(dev, 'fetch', None) is not None else None
        return shared and cls(q, *shared, enough, few)

    def homes(self, layer, shard):
        """{expert: addresses of Gate, Up and Down} of the lot that has the experts of a shard. None: of the only one of this host."""
        return self.lots[layer, 0 if shard is None else turns(self.rank, layer).index(shard)]

    def records(self, layer, turn):
        """[(segment, counted from 1, offset, home, blocks of K)] of a lot: aside::Record."""
        found = []
        for eid, homes in self.lots[layer, turn].items():
            segment, offset = self.dev.ram[layer, eid]
            for size, home, blocks in zip(self.dev.expert_set.wire_parts(layer, eid), homes, WIDTHS, strict=True):
                found.append((segment+1, offset, home, blocks))
                offset += size
        return found

    # ---- programs for the hub: q is one of its graphs
    def post(self, q, layer, turn):
        """Ask for a lot, when nobody reads its homes any more: behind this turn of the layer before."""
        lot, count = self.at[layer, turn]
        if count:
            self._program(q, 'v41_chunk_expert_ask', [self.lists, self.tickets], [lot, count, turn], count*RECORD, ASIDE_LIST=4*self.lists.shape[1])

    def wait(self, q, layer, turn, fault=None):
        """Nothing behind this program begins before the lot is there. fault: the page for the host that is no longer 0 if something did not come."""
        lot, count = self.at[layer, turn]
        if count:
            self._program(q, 'v41_chunk_expert_wait', [self.tickets, self.fault if fault is None else fault], [turn, lot], 0)

    def _program(self, q, name, tensors, args, room, **defines):
        fetch = self.dev.fetch
        q.op(name, tensors, [*args, fetch.queue, *(x | y << 16 for x, y in fetch.places)], work=1, scratch=192+room,
             defines=dict(defines, ASIDE_CORES=len(fetch.places)))

    # ---- between the programs
    def of_rows(self, rows):
        """The Lots of a chunk with so many rows, None: all. None if it reads host RAM itself."""
        return self if rows is None or rows >= self.enough else next((self.few[n] for n in sorted(self.few) if rows <= n), None)

    def begin(self, rows):
        """A prompt comes whose first chunk has so many rows."""
        lots = self.of_rows(rows)
        if lots and self.asked is not lots:
            self.borrow()
            lots.first.submit()
            self.asked = lots

    def chunk(self, rows, behind):
        """A chunk comes. behind: [(first row, rows)] of those that follow it. Behind its last layer its programs ask for the first one again."""
        self.now, self.then = self.of_rows(rows), self.of_rows(behind[0][1]) if behind else None
        if self.now:
            self.begin(rows)
            self.asked = self.then
        else:
            self.give_back()

    def borrow(self):
        """From here on the homes are the chunks'."""
        if not self.borrowed:
            self._empty(0)
            self.borrowed = True

    def give_back(self):
        """The homes are the steps' again, once all programs of the chunks are over that are in the queue, and the copies that they ask for."""
        if self.borrowed:
            self._empty(1)
            self.borrowed, self.asked = False, None

    def _empty(self, own):
        """The replaceable homes of the layers that lend theirs have nobody. own: whether the steps may use them (PanelCache in
        v41_expert_jobs.cpp takes no home of a cache that has another capacity than there are homes)."""
        tt, card = self.dev.tt, self.dev.cards[HUB]
        tt.synchronize_device(card)
        self.dev.fetch.wait()
        for layer, cache in self.caches.items():
            state = np.array(cache.cpu().to_numpy(), 'I', copy=True)
            state[0, 5] = own*len(self.dev.panel_slots[layer])
            state[0, 16:272].reshape(64, 4)[:, 3] = EXPERTS             # whose homes they are, ...
            state[0, 272:272+EXPERTS] = 0                               # ... and when somebody has asked for an expert last
            state[0, 672:] = 0                                          # and those that v41_expert_guess.cpp has guessed
            tt.copy_host_to_device_tensor(host_u32(tt, state), cache)
        tt.synchronize_device(card)
