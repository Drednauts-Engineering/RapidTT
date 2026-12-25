"""The routed experts of a chunk of the prefill on one or two cards (chunk_layer_few.py).

Of two hosts one computes the experts with even IDs and the other those with odd IDs (chunk_layer_four.admission). The only one computes one
shard after the other, with the programs of such a host. So a row gets the same numbers in the same order:

    ((the results of the first shard, by their IDs) + what the rank with the other shard sends) + the shared expert

On one host the other shard goes first, and what its rank would send waits where the sum of the row will be. On two hosts with a card
each it is sent (Pass.meet). chunk_streams.py adds the shared expert.

A pass over the rows of a chunk has room for 9,216 results on a card (chunk_expert_products.caps). A shard has 12,288 for all rows, on average. So the only
card of a host needs a second pass for some of the experts, and one of two cards seldom does. The dispatch says which they are
(v41_chunk_expert_jobs.cpp). The rows get their sums when the results of both passes are there, so it does not matter who waits.

The host reads how many results a dispatch has left, which a card knows before it computes anything, and queues the second pass while the
first one runs. If there is no room for them either, the layer gets all of its experts again, for a quarter of the chunk at a time: these
always fit.

In a large chunk the experts of host RAM have come to homes on the hub while the layer before was at work (chunk_expert_fetch.py). A turn waits for
its own, and behind it a program asks for those that the next layer needs in the same turn. A quarter may still use a turn's homes until this
request: the turn that ran out of room, and any that has not begun. For an earlier turn it reads host RAM itself.
"""
from copy import copy
from itertools import zip_longest
import time
from types import SimpleNamespace

import numpy as np

from . import chunk_expert_jobs
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .chunk_agree import total
from .chunk_expert_fetch import LAYERS
from .chunk_expert_products import LEFT, TOP_K, caps
from .chunk_experts import SIG, _decode, _host, fuse_rotate, split_order
from .chunk_layer_four import M, N
from .chunk_views import Panel, View, check_programs
from .expert_store import h_tile
from .index import program
from .step_commands import Commands

CARDS, HIDDEN = range(LAYOUT.cards), MODEL.hidden
FRAME = 256                     # rows whose results travel between the cards of a host at once
PACKET = FRAME//32*(1+320*TOP_K)        # pages of them (chunk_exchange.sparse_program)
SUMS = 4*M*HIDDEN                       # bytes of the sums of a part, which travel between two hosts
NO_ROOM = 1 << 20                       # more results than any pass has
TABLES = 'scratch.index', 'scratch.jobs', 'jobs.slots', 'jobs.addr', 'jobs.work'


class Shared:
    """What the layers of a chunk use in turn: the tables of every pass, on each card."""
    def __init__(self, chunk):
        for q in chunk.base:
            h_tile(q)                   # one for all layers, which copy these weights
        self.tables = [{} for _ in CARDS]
        self.lots = chunk.lots           # the homes to plan for, even if the first text to need quarters reads host RAM itself
        self.compiled = False           # the programs for a quarter of a chunk: see Experts.admit


def fold(q, route, index, y, sums, shard, owner, packet=None):
    """What a rank does with the results for these rows. The one without the layer (owner: no) adds them to a reply. The other one adds its
    own and the reply, which it finds in the place of the sums. packet: the results of the other card, None if there is none."""
    config = dict(RAPIDTT_COMBINE_OWNER=int(owner), RAPIDTT_COMBINE_LANES=512, RAPIDTT_COMBINE_TILES=4)
    if packet is None:
        config['EP_SOLO'], packet = 1, y
    program(q, 'v41_chunk_expert_partial', [route, index, packet, y, *([sums] if owner else []), sums], work=route.shape[0]*HIDDEN//512, args=(shard,),
            unpack=(0,), config=config, buffers={0: (q.tt.float32, 4096, 8), 16: (q.tt.float32, 4096, 2)})


class Pass:
    """The experts of a shard for the rows [first, first+n) of a chunk, and their part of the sums. If these are all rows, there is a second
    pass over them for the experts that do not fit into the first one. rotate: no other pass has made the rotated input of these rows."""
    def __init__(self, rows, turn, first, n, shard, owner, rotate):
        self.first, self.n, self.shard, self.steps, self.cut = first, n, shard, [], {}
        y, room = [q.locals['scratch.y'] for q in rows.ep], caps(n)[1]
        tables = [t.setdefault((n, turn), ({}, {})) for t in rows.chunk.experts.tables]     # those of both passes

        def experts(card, again, order, **given):
            """What a card computes at once. The results of the second pass (again) go behind those of the first one."""
            q = copy(rows.ep[card])
            q.ops, q.order, q.batch, q.panel_shared, q.experts_later = [], order, n, {}, False
            q.locals = {**tables[card][again], **given, 'scratch.mid': q.locals['scratch.mid'],
                        'scratch.y': View(y[card], room, HIDDEN, q.tt.uint32, 4*HIDDEN, again*room*4*HIDDEN),
                        'scratch.rotated': View(q.locals['scratch.rotated'], n, HIDDEN, q.tt.bfloat16, 2*HIDDEN, 0)}
            return chunk_expert_jobs.Expert(q, *(Panel(t[card], first//n, N//n) for t in (rows.packet, rows.route)), shard)
        order, sums = [], []
        own = [experts(card, 0, order) for card in CARDS]
        second = [experts(x.q.card, 1, [], **{'scratch.index': x.index}) for x in own if n == N]
        for x, more in zip_longest(own, second):
            x.assign(False, more)
        for x in own:
            x.stream(rotate=rotate)
        for x in second:
            x.stream(rotate=False)
        for again, some in enumerate((own, second)):
            for x in some:
                tables[x.q.card][again].update({key: x.q.locals[key] for key in TABLES})

        def begin(order):
            """The programs up to the tables, and those behind them."""
            return split_order(fuse_rotate(order) if n == N and not owner else order)       # on the cores that the dispatch leaves idle
        self.queues, self.brought = [x.q for x in own], None
        self.table, self.results = (Commands(self.queues, ops) for ops in begin(order))
        if lots := rows.chunk.experts.lots:
            self.brought = self.ahead(lots, rows.layer, turn, own[HUB], second[HUB] if second else None, order, begin)
        self.second = [(x.q, Commands([x.q], x.q.order)) for x in second]
        # Then every row goes to its sum. A step is for the rows from its first one on: a short chunk needs only the first steps.
        for q in self.queues:
            q.order = sums

        def add(x, size, i, packet=None):
            at = first+i*size
            fold(x.q, Panel(x.route, i, n//size), Panel(x.index, i, n//size), y[x.q.card], Panel(rows.sums[at//M], at % M//size, M//size),
                 shard, owner, packet)
        if not rows.edges:
            for i in range(n//M):
                start = len(sums)
                add(own[HUB], M, i)
                self.steps.append((first+M*i, sums[start:]))
        elif LAYOUT.ranks > 1:
            for i in range(n//M):
                start = len(sums)
                self.meet(rows, own[HUB], y[HUB], range(first//M, first//M+i+1), shard, owner)
                self.steps.append((first+M*i, ()))
                self.cut[i+1] = Commands(self.queues, sums[start:])     # a short chunk has an order of its own
        else:
            frames = [[i for i in range(n//FRAME) if (first+FRAME*i)//M in LAYOUT.parts_of(0, card)] for card in CARDS]
            for wanted in zip_longest(*frames):
                start, packets = len(sums), [View(x.mid, PACKET, 512, x.q.tt.uint32, 2048, 0) for x in own]
                some = min(i for i in wanted if i is not None)
                for x, packet in zip(own, packets):
                    # Both send at once. If only one card has rows in this quarter, the other one gets some that it does not read.
                    there = wanted[1-x.q.card]
                    rows.edges.duplex_sparse(x.q, y[x.q.card], Panel(x.index, some if there is None else there, n//FRAME), packet)
                for x, packet, i in zip(own, packets, wanted):
                    if i is not None:
                        add(x, FRAME, i, packet)
                self.steps.append((first+FRAME*some, sums[start:]))
        ahead = [c.order for c in vars(self.brought).values()] if self.brought else []
        for programs in order, sums, *(x.q.order for x in second), *ahead:
            check_programs(programs)
        for x in own+second:
            x.q.order = []              # no cycles

    def ahead(self, lots, layer, turn, x, second, order, begin):
        """The programs of the hub if its experts from host RAM come ahead: the table with their homes, and what else is before the first pass and
        behind the second one. order: the programs of the first pass without them."""
        q = x.q
        q.order = []
        x.assign(False, second, lots)
        if order[0] != (q, 0) or len(q.order) != 1:
            raise ValueError('the first program is not the dispatch of the hub')
        table, _ = begin(q.order+order[1:])
        ahead = SimpleNamespace(table=Commands(self.queues, table))
        if second:                       # the wait and the request are for all rows, never for a quarter
            q.locals['aside.fault'] = lots.fault
            q.order = []
            lots.wait(q, layer, turn)
            ahead.wait = Commands([q], q.order)
            q.order = []
            lots.post(q, (layer+1) % len(LAYERS), turn)
            ahead.ask = Commands([q], q.order)
        return ahead

    def meet(self, rows, x, y, parts, shard, owner):
        """The sums of some parts, which two hosts make together. The one without the layer (owner: no) adds its results to replies. The other
        one adds them to its own, and sends the sums of the rows back that are not its own ones. These parts go first: so their sums travel
        beside the next replies."""
        q, room, sent = x.q, rows.ep[HUB].locals['scratch.rotated'], None           # nobody reads the rotated input any more
        away = LAYOUT.parts_of(1-LAYOUT.layer_rank(rows.layer), HUB)

        def link(reply, total):
            out, into = (total, reply) if owner else (reply, total)
            pages = [0 if t is None else t.shape[0] for t in (out, into)]
            rows.edges.swap(q, into if out is None else out, out if into is None else into, pages)
        for i, k in enumerate(sorted(parts, key=lambda k: k not in away)):
            at = rows.sums[k] if k in rows.sums else View(room, SUMS//2048, 512, q.tt.uint32, 2048, i % 2*SUMS)
            own = [Panel(t, k-self.first//M, self.n//M) for t in (x.route, x.index)]
            if not owner:
                fold(q, *own, y, at, shard, False)
            link(at, sent)
            if owner:
                fold(q, *own, y, at, shard, True)
            sent = at if k in away else None
        if sent is not None:
            link(None, sent)

    def sums(self, live):
        """The programs behind the results, for a chunk with so many rows."""
        steps = sum(first < live for first, _ in self.steps)
        if steps not in self.cut:
            self.cut[steps] = Commands(self.queues, [op for _, ops in self.steps[:steps] for op in ops])
        return self.cut[steps]

    def close(self):
        for commands in (self.table, self.results, *self.cut.values(), *(commands for _, commands in self.second),
                         *(vars(self.brought).values() if self.brought else ())):
            commands.order.clear()
        for q in (*self.queues, *(q for q, _ in self.second)):
            q.close()
        for held in self.cut, self.steps, self.second:
            held.clear()


def _later(q, key):
    """The words of a table as they are when the queue gets here."""
    tt, table = q.tt, q.locals[key]
    host = _host(tt, tuple(table.shape))
    tt.copy_device_to_host_tensor(table, host[0], blocking=False)
    return tt, host, tt.record_event(q.device)


def _words(later):
    tt, (host, _), event = later
    tt.event_synchronize(event)
    return np.array(host.to_numpy(), dtype=np.uint32, copy=True)


class Experts:
    """The routed experts of a layer for the rows of a chunk, on the cards of this host."""
    def __init__(self, rows):
        self.rows, self.passes = rows, {}
        self.held = {}                  # shard -> Pass.brought, until its homes go to the next layer
        self.hub = self.build(N)[0].queues[HUB]

    def build(self, n):
        """The passes over so many rows each: for every part of the chunk the other shard, then that of the layer's owner. Of two hosts each
        has one of them."""
        if n not in self.passes:
            home, here = LAYOUT.first_shard(self.rows.layer), LAYOUT.shards_of(self.rows.ep[HUB].rank)
            shards = [shard for shard in (1-home, home) if shard in here]
            turns = [(first, shard) for first in range(0, N, n) for shard in shards]
            self.passes[n] = [Pass(self.rows, turn, first, n, shard, shard == home, shard == shards[0]) for turn, (first, shard) in enumerate(turns)]
        return self.passes[n]

    def run(self, e, n):
        """Queue the passes. Returns the intervals, what the cards say of each pass, what they will say of the second ones, and the words that
        tell later whether all reads from host RAM went well. There are no intervals if a card has no room for all results."""
        live, pairs, lots = N if e.chunk_fill is None else e.chunk_fill, {}, self.rows.chunk.lots
        tables, later, faults, passes = [], [], [], [p for p in self.build(n) if p.first < live]
        if n == N:
            self.held = {p.shard: p.brought for p in passes} if lots and lots.now else {}
        for p in passes:
            brought = p.shard in self.held
            (p.brought if brought else p).table.submit()
            words = [_later(q, 'jobs.work') for q in p.queues]
            if brought and n == N:
                p.brought.wait.submit()
                faults.append((self.hub, _later(self.hub, 'aside.fault')))
            p.results.submit()
            faults += [(q, _later(q, 'jobs.fault')) for q in p.queues]
            count = 0
            for q, said, second in zip_longest(p.queues, words, p.second):
                table = self.table(q, said)
                left = table.left if second else 0
                if table.bad or left > caps(n)[1]:
                    count = NO_ROOM
                    break
                tables.append((q.card, table))
                count += table.live+left
                if left:
                    q, commands = second
                    commands.submit()
                    later.append((q, _later(q, 'jobs.work'), left))
                    faults.append((q, _later(q, 'jobs.fault')))
            # Both hosts make the sums, or neither one: a card waits for what the other one sends.
            count = total(e.link, count)
            if count >= NO_ROOM:
                return None, tables, later, faults
            pairs[p.first] = pairs.get(p.first, 0)+count
            p.sums(live).submit()
            if brought and n == N:
                self.hand_on(p.shard)
        for first, count in pairs.items():
            # Rows behind the last one of the chunk may route nowhere. Every real one has all of its experts.
            if not min(live-first, n)*TOP_K <= count <= n*TOP_K:
                raise ValueError(('dropped pairs', self.rows.layer, first, n, count))
        return [[first, n] for first in pairs], tables, later, faults

    def hand_on(self, shard):
        """A turn is over: its homes are for the experts of the next layer, if there is one, or of the next chunk's first one."""
        brought = self.held.pop(shard)
        if self.rows.layer < LAYERS[-1] or self.rows.chunk.lots.then:
            brought.ask.submit()

    def table(self, q, said):
        """What a card says of a pass, as soon as it has the jobs."""
        words = _words(said)
        table = _decode(words)
        if table.sig != SIG:
            raise RuntimeError(('EP schedule signature', self.rows.layer, q.card, table.sig))
        if q.card == LEAF and table.cold:
            raise RuntimeError('cold expert DMA on c1')
        table.left = int(words[0, LEFT])
        return table

    def again(self, e):
        """All experts of the layer once more, a quarter of the chunk at a time."""
        # The turn that ran out of room has waited, but the one behind it may not even have begun.
        faults = []
        for brought in list(self.held.values())[1:]:
            brought.wait.submit()
            faults.append((self.hub, _later(self.hub, 'aside.fault')))
        done = self.run(e, M)
        if done[0] is None:
            raise RuntimeError(('impossible overflow', self.rows.layer))
        done[-1].extend(faults)
        for shard in list(self.held):
            self.hand_on(shard)
        return done

    def admit(self, e):
        """Queue the experts of the layer, and return as soon as it is sure that they are the right ones. For chunk_run.apply: (None, a
        function that waits for the end and says what the cards did, the time)."""
        shared = self.rows.chunk.experts
        batches, tables, later, faults = self.run(e, N)
        if batches is None or not shared.compiled:      # the first layer of the first chunk, when the server starts, does both
            for q in self.rows.ep:
                q.tt.synchronize_device(q.device)
            self.check(faults)
            batches, tables, later, faults = self.again(e)
            shared.compiled = True

        def pending():
            self.check(faults)
            for q, said, left in later:
                table = self.table(q, said)
                if table.bad or table.live != left:
                    raise RuntimeError(('second pass', self.rows.layer, q.card, left, table.live, table.bad))
                tables.append((q.card, table))
            return batches, [{k: sum(getattr(t, v) for at, t in tables if at == card)
                              for k, v in dict(pairs='live', jobs='jobs', cold='cold', panels='panels').items()} for card in CARDS]
        return None, pending, time.perf_counter_ns()

    def check(self, faults):
        for q, said in faults:
            if _words(said).any():
                raise RuntimeError(('capacity / DMA failure', self.rows.layer, q.card, q.batch))

    def close(self):
        for p in (p for passes in self.passes.values() for p in passes):
            p.close()
        self.passes.clear()
        self.rows = None
