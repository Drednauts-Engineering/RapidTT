"""The chunked prefill on one card or on two, of one host or of two.

chunk_layer_four.py and chunk_attention.py are for two hosts with two cards each: there the wires between the cards share the launches of the
work. Here one or two cards compute the same four parts of a chunk (spec/layout.py), one after the other: 1,024 of the 4,096 rows
in the residual streams, 16 of the 64 heads, a quarter of the outputs of the matrices around them, and the experts of one shard at a
time (chunk_experts_few.py). So the programs are the same, and the results too, to the last bit. What the parts of a card would send each
other stays where it is.

Two cards have two divisions, which are not the same on two hosts:
  * the shard (LAYOUT.shard) says which parts a card computes: OWN. Its rows stay on it for the whole chunk;
  * in every layer one is the hub, which makes the queries, keys and values of all rows and has the records, and the other one is the
    leaf (Rows.cards). On one host the hub is always card 0. Of two hosts it is the card of the one with the layer.
Each host makes the programs of its own cards. A pair [hub, leaf] has None for the card of the other host.

Nothing is captured. A layer has four times as many programs as on one of four cards, which take more traces than there is room
for, and each of them runs longer than the host needs to send it.
"""
from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace as NS

import numpy as np

from . import (draft_fold, compressor, attention_inputs, engram_gates, chunk_streams, chunk_router, chunk_matrix, chunk_attention, chunk_matrix_shapes,
               chunk_hyper_gates, parallel, chunk_exchange, chunk_heads_window, chunk_extras, chunk_index_four, chunk_index_products, chunk_index,
               chunk_records)
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .bfp import page_bytes
from .chunk_agree import status
from .chunk_edges import Edges
from .chunk_hyper_streams import collapse
from .chunk_index_keys import HEAD_WEIGHTS, QUERY
from .chunk_layer_four import DEPTH, LAST, M, N, QUERY_PAGES, TAIL_NORM, bind_shared, card as shard, keep, register, row_graph, run_shared
from .chunk_views import Device, Panel, Scratch, View, check_programs
from .chunk_weight_feed import lot
from .graph import Graph
from .index import program
from .kv_plan import plan, plane_rows
from .step_commands import Commands
from .weight_stream import LINEAR, OA_SLICE, QKV

ATTN, HIDDEN, STREAMS = MODEL.attention, MODEL.hidden, MODEL.streams_dim
PARTS, CARDS = LAYOUT.parts, range(LAYOUT.cards)         # of this host
OWN = [LAYOUT.parts_of(*divmod(i, LAYOUT.cards)) for i in range(LAYOUT.shards)]         # the parts of each shard, a row and a column of a chunk among them
QUARTERS = PARTS//LAYOUT.shards                         # of the 512 queries of a block that a card ranks: the first ones on the hub
BLOCK = 512                                             # rows that the attention takes at once: 16 panels of 32
PANELS = BLOCK//32
HEADS, QB_SLICE, OB_SLICE = chunk_matrix_shapes.HEADS, chunk_matrix_shapes.QB_SLICE, chunk_matrix_shapes.OB_SLICE
OB_WIDTH = 4*OB_SLICE[0]                                # bytes of a part of an FP32 row
OB_PAGES = OB_SLICE[0]//32*(OB_SLICE[1]//256 | 1)       # of the matrix of a part


def panels(t, n=PANELS):
    return [Panel(t, i, n) for i in range(n)]


class Links(Edges):
    """What the two cards send each other: along their host, or from host to host. Both hosts append their ends in the same order."""
    def __init__(self, e, chunk):
        super().__init__(e)
        self.link, self.cards, self.chunk = e.link, e.device.cards, chunk

    def between(self, a, b, x, y, key):
        """x on the card of graph a to y on that of b. None stands for what is on the other host."""
        if LAYOUT.ranks == 1:
            super().between(a, b, x, y, key)
        elif a:
            self.across(a, a.rank, x, key)
        else:
            self.across(b, 1-b.rank, y, key)

    def swap(self, q, out, into, pages=None):
        """The end of one card, of both directions at once. pages: so many of them, if not all."""
        if LAYOUT.ranks == 1:
            self.duplex_local(q, out, into)
        else:
            q.append(self.launch, *self.duplex(q, out, into, pages=pages, defer=True))

    def launch(self, io, desc):
        """Such a program waits 20 s for the other host (chunk_exchange.py). To compile what comes before it may take longer, so at first the hosts meet."""
        if not self.chunk.compiled:
            for card in self.cards:
                self.tt.synchronize_device(card)
            status(self.link, 52, True)
        self.tt.generic_op(io, desc)


class Chunk:
    """What outlives a layer: the streams of all rows, the routes, the selected records, and the room that the layers share."""
    embedding_ahead = next_input = table = None
    compiled = False                # TT-NN has not had all programs yet (prime)

    def __init__(self, e):
        self._e = e
        self.base = qs = [Graph(e.storage, card, N, []) for card in CARDS]
        self.ctrl = [q.ctrl if q.card == HUB else q.empty(N, 256) for q in qs]
        self.graph = row_graph(self.ctrl)
        if LAYOUT.shards > 1:
            for q in qs:
                chunk_exchange.board(q)  # before the graphs of the layers get their copies of the weights: one board for all transfers of a card
        self.cache, self.short, self.rx = {}, {}, tuple(e.storage.fixed[HUB]['links.rx'])
        self.banks = [[{} for _ in CARDS] for _ in range(2)]            # for the images of the even layers and of the odd ones (chunk_weight_feed.py)
        self.arena = [Scratch(q, passes=2) for q in qs]
        self.packet = [q.bf16(N*HIDDEN//1024, 1024) for q in qs]        # the input of attention, then of the experts, of all rows
        self.route = [q.empty(N, 32) for q in qs]
        self.selection = [q.empty(N, MODEL.index.keep) for q in qs]
        self.index_weights = [q.empty(N, MODEL.index.heads) for q in qs]
        self.records = [(q.empty(64, 16), q.empty(512, 1024)) for q in qs]              # chunk_records: what is in the slab, and where
        self.identity = [q.const(np.tile(np.arange(256, dtype='I'), (8, 1))) for q in qs]
        # Of the rows that a card ranks: the blocks that a nominating layer found for the later ones.
        self.blocks = [q.empty(M*QUARTERS, MODEL.candidates.blocks) for q in qs]
        hub = qs[HUB]
        nobody = np.zeros((M, 32), 'I')
        nobody[:, 2*MODEL.moe.top_k+1] = 1                              # v41_expert_router_io.cpp: a row that does not exist
        self.nobody = [q.const(nobody) for q in qs]
        if hub.rank == LAYOUT.ngram_rank:
            self.table = hub.empty(N, MODEL.ngram.width//2)
        self.draft_means = {tap: hub.bf16(N, HIDDEN) for tap in MODEL.draft.taps} if hub.rank == LAYOUT.draft_rank else {}
        if LAYOUT.shards > 1:
            # The leaf's copy of a lookup's packed query matrix is in the last 20 MiB of the experts' output, which they write later.
            # Of two hosts each has a card that is the leaf of some layers.
            a = self.arena[-1]
            y = a.buffers[0]
            row, first = 4*HIDDEN, y.shape[0]*y.buffer_page_size()-QUERY_PAGES*4096
            if first % row:
                raise MemoryError('the output of the experts has no room for a query matrix')
            a.buffers[0] = View(y, first//row, HIDDEN, y.dtype, row, 0)
            self.query_matrix = View(y, QUERY_PAGES, 1024, y.dtype, 4096, first)
        self.t = []
        for q in qs:
            middle, y = q.locals['scratch.mid'], q.locals['scratch.y']
            for part in OWN[shard(q)]:
                x = q.empty(M, HIDDEN)      # embeddings, the normalized input of attention, that of the experts, the shared expert's result
                ob = q.empty(N*OB_SLICE[0]//512, 512)           # the part's columns of O_b for all rows, then the experts' sums for its rows
                self.t.append(NS(
                    part=part, card=q.card, h=q.empty(M, STREAMS), gates_in=q.empty(M, 32), gates_out=q.empty(M, 32), sumsq=q.empty(M, 64),
                    x=x, emb=x, common=x, ob=ob, reply=ob, req=Panel(self.packet[q.card], part, PARTS), route=Panel(self.route[q.card], part, PARTS),
                    # Scratch that lives no longer than a program or two.
                    y=View(y, M, HIDDEN, q.tt.uint32, 4*HIDDEN, 0), act=View(middle, M, HIDDEN, q.tt.bfloat16, 2*HIDDEN, 0),
                    partials=View(middle, 16*chunk_streams.SPLITS, 1024, q.tt.uint32, 4096, 0)))
        from .chunk_expert_fetch import Lots
        from .chunk_experts_few import Shared
        # None: the programs read what is in host RAM themselves. On two hosts with a card each nobody has tried yet to bring it ahead.
        self.lots = Lots.of(hub) if LAYOUT.ranks == 1 else None
        self.experts = Shared(self)

    def place(self, group, row):
        """One of the rows of the chunk that has just run, as a step has it before the last layer (chunk_last_row.py): the streams and the input of attention on
        the hub of this layer, and the records that a layer before it has selected on every card."""
        from .chunk_last_row import pick
        last, (part, i) = self.cache[LAST], divmod(row, M)
        hub, leaf = last.both(self.base.__getitem__)            # these graphs have no programs of their own
        for q in parallel.cards(group):
            chunk_records.pick(self.base[q.card], self.selection[q.card], *self.records[q.card], row, q.temp('attn.selected', 1, MODEL.index.keep))
        if hub:                                                 # it has had the inputs of all rows for Q_a
            pick(hub, Panel(self.packet[hub.card], part, PARTS), 2*HIDDEN//2048*i, group.activation)
        there, streams = last.part(part), hub and group.h
        if part in OWN[last.hub]:
            if hub:
                pick(hub, there.h, i, streams)
        else:
            packet = leaf and leaf.temp('last.streams', 4*STREAMS//2048, 512)
            if leaf:
                pick(leaf, there.h, i, packet)
            last.edges.between(leaf, hub, packet, streams, 'last.streams')
        for q in self.base:
            Commands([q], q.order).submit()
            q.order.clear()
            q.ops.clear()

    def close(self):
        self._e = None
        for p in self.cache.values():
            p.close()
        self.cache.clear()
        for q in self.base:
            q.close()
        self.graph = None


class Rows:
    """The programs of a layer. front(rows, ctrl) and then tail are those that have something to do in a chunk of so many rows: a part
    whose rows do not exist costs nothing, and neither does a block of 512 of them in the attention. Of the two ways to its records a
    block has only the one that it takes (chunk_records.ways).

    The last layer leaves its windows, the seed of the draft, and on the hub the inputs of all rows. The logits are those of a step
    behind the chunk (chunk_last_row.py), so nobody reads its attention, and it has none."""
    short = skew = False
    front_traces = seed_cmds = None

    def __init__(self, e, images, layer, chunk):
        owner = LAYOUT.layer_rank(layer)
        self.hub, self.leaf = LAYOUT.shard(owner, HUB), 1-LAYOUT.shard(owner, HUB)      # the shards of the two
        # The numbers of their cards on this host. None: that one is on the other host, or a single card has no leaf.
        self.cards = [card if rank == e.storage.rank else None for rank, card in (divmod(i, LAYOUT.cards) for i in (self.hub, self.leaf))]
        self.chunk, self.layer, self.spec, self.rows = chunk, layer, plan(layer, 32), N
        self.order, self.queues, self.hold, self.upload, self.ep_cmd, self.sections, self.cut = [], [], [], [[] for _ in CARDS], {}, [], {}
        self.attends = []           # (block, places in the order: of the first program of chunk_records.attend, and of the others)
        self.t, self.mine, self.arena = chunk.t, [M]*len(chunk.t), chunk.arena
        self.packet, self.route, self.sums = chunk.packet, chunk.route, {t.part: t.reply for t in chunk.t}
        self.edges = Links(e, chunk) if LAYOUT.shards > 1 else None
        self.table, self.owner, self.prefix, self.storage = chunk.table, e.storage.rank == owner, f'blk.{layer}.', e.storage
        self.ep = [self.make(card, N) for card in CARDS]
        self.after = self.tail = None
        self.stage(images)
        layer_ = MODEL.layers[layer]
        if layer_.ngram:
            self.ngram()
        if layer in MODEL.draft.taps:
            self.tap(e)
        self.begin()
        self.attention()
        if layer < LAST:
            self.collect()
            self.between()
            from .chunk_experts_few import Experts
            self.experts = Experts(self)
            self.after = len(self.order)
            self.finish(e.device.chunk_images[layer+1])
        else:
            self.experts = None
            self.after = len(self.order)
        check_programs(self.order)
        self.commands = Commands(self.ep, self.order)
        self.lots = [lot(some) for some in self.upload]

    def both(self, of):
        """of(card) for the hub and for the leaf. None for a card that is not here."""
        return [None if card is None else of(card) for card in self.cards]

    def part(self, k):
        """The rows and columns of a part. None if the other host has them."""
        return next((t for t in self.t if t.part == k), None)

    def swap(self, q, t):
        """Each card has made the half of t that belongs to its shard, and gets the other one."""
        self.edges.swap(q, *(Panel(t, i, 2) for i in (shard(q), 1-shard(q))))

    # ---- the order of the programs

    def make(self, card, rows, arena=None):
        q = self.chunk.graph(self.storage, card, rows, self.order)
        q.layer, q.chunk_paged, q.panel_views, q.panel_shared, q.tt = self.layer, True, True, {}, Device(q.tt)
        if arena:
            arena[card].bind(q)
        self.queues.append(q)
        return q

    @contextmanager
    def section(self, first, missing=False):
        """The programs that a chunk needs if it has the row `first`, or if it does not have it (missing)."""
        start = len(self.order)
        yield
        self.sections.append((first, missing, start, len(self.order)))

    def front(self, rows, ctrl):
        """ctrl: the controls of the chunk (chunk_run.controls)."""
        blocks, ways = -(-rows//BLOCK), ()
        if not 1 <= blocks <= N//BLOCK:
            raise ValueError('a chunk of no row, or of too many')
        if self.attends:            # the first chunk has all programs, so that TT-NN compiles them
            # They have no programs of their own for the first rows of a text (few), which take the way of those without a slab.
            ways = tuple((slab, others or few) for slab, others, few in chunk_records.ways(ctrl[:BLOCK*blocks], MODEL.layers[self.layer].mixer.lookup.ratio)
                         ) if self.chunk.compiled else ((True, True),)*blocks
        if (blocks, ways) not in self.cut:
            wanted = [(a, b) for first, missing, a, b in self.sections if (first < blocks*BLOCK) != missing]
            if sum(b-a for _, _, a, b in self.sections) != len(self.order):
                raise ValueError('a program outside of the sections')
            idle = {i for b, both in self.attends if b < blocks for places, need in zip(both, ways[b]) if not need for i in places}
            self.cut[blocks, ways] = [Commands(self.ep, [self.order[i] for a, b in wanted if (a >= self.after) == tail for i in range(a, b) if i not in idle])
                                      for tail in (False, True)]
        front, self.tail = self.cut[blocks, ways]
        return front

    def close(self):
        for commands in (*(c for pair in self.cut.values() for c in pair), *(self.seed_cmds or ())):
            commands.close()
        if self.experts:
            self.experts.close()
        for q in self.queues:
            q.close()
            vars(q).pop('buffer', None)
        self.order.clear()
        self.hold.clear()

    # ---- weights

    def bind(self, q, key, image, late=False):
        """Where an image goes, before the layer. late: it is one of the next layer's, for what this one does last."""
        slot = late, 'ranking.proj' if isinstance(key, tuple) and key[0] == 'ranking.proj' else str(key).replace(f'blk.{self.layer+late}.', 'blk.')
        bank = self.chunk.banks[self.layer % 2][q.card]
        if slot not in bank:
            bank[slot] = q.empty(*image.shape)
        q.weights[key] = bank[slot]
        self.upload[q.card].append((image, bank[slot]))

    def stage(self, images):
        if self.layer == LAST:
            images = {}             # Q_a and its norm are those of the steps
        for q, parent in zip(self.ep, self.chunk.base):
            q.locals.update(parent.locals)
            register(q, {k: v for k, v in images.items() if k != 'layer.shared'}, self.bind)
            if images:
                bind_shared(q, images, self.bind)

    def pointer(self, name, card, piece=0):
        return self.ep[card].dev.pinned[parallel.entry(self.prefix+name, card, piece)][-1]

    # ---- before attention

    def ngram(self):
        """The n-gram rows of the chunk, projected and added to the streams. The columns come in two halves, each from the card that has
        them: _engram_leaves of chunk_extras.py for any division of the matrix."""
        name, k, columns = self.prefix+'engram_kv.weight', MODEL.ngram.width, chunk_extras.ENGRAM_KV//2
        stripes, per, size = parallel.partition(name), k//256 | 1, (BLOCK*4*columns//2048, 512)
        halves = []
        for first in (0, columns//32):
            i = next(i for i in range(LAYOUT.shards) if sum(stripes[:i]) <= first < sum(stripes[:i+1]))
            at = (first-sum(stripes[:i]))*per
            if at % 8 or first+columns//32 > sum(stripes[:i+1]):
                raise ValueError(('no two halves of the n-gram projection', stripes))
            halves.append((int(i != self.hub), at//8))
        for part in range(PARTS):
            to, t = int(part not in OWN[self.hub]), self.part(part)
            for half in range(M//BLOCK):
                b = M//BLOCK*part+half
                with self.section(BLOCK*b):
                    for a in self.arena:
                        a.rewind()
                    made = [self.make(card, BLOCK, self.arena) for card in CARDS]
                    qs = self.both(lambda c: made[c])
                    x = self.both(lambda c: made[c].buffer('ngram.x', BLOCK*k//1024, 1024, made[c].tt.bfloat16))
                    if qs[HUB]:
                        for i in range(2):
                            chunk_extras._tilize_256(self.table, qs[HUB], 2*b+i, Panel(x[HUB], i, 2))
                    if any(side == LEAF for side, _ in halves):
                        self.edges.between(*qs, *x, 'ngram.x')
                    kv = [None, None]
                    for i, (side, at) in enumerate(halves):
                        if q := qs[side]:
                            ptr, kv[i] = self.pointer('engram_kv.weight', q.card), q.temp(('ngram.kv', i), *size)
                            bits = q.weight_width(ptr)
                            chunk_matrix.dense(q, (columns, k, 1, LINEAR), panels(x[side]), panels(kv[i]), ptr+at*page_bytes(bits), bits=bits)
                    q = qs[to]
                    for i, (side, _) in enumerate(halves):
                        if side != to:
                            y = q and q.temp(('ngram.other', i), *size)
                            self.edges.between(qs[side], q, kv[i], y, 'ngram.kv')
                            kv[i] = y
                    if t:
                        q.weights = self.ep[t.card].weights
                        engram_gates.engram(q, Panel(t.h, half, M//BLOCK), kv[0], kv_b=kv[1])
        for a in self.arena:
            a.rewind()

    def tap(self, e):
        """The means of the streams for the draft model, and behind the last of them the rows of its windows."""
        hub, leaf = self.both(self.ep.__getitem__)
        for part in range(PARTS):
            with self.section(M*part):
                t, dst = self.part(part), hub and Panel(self.chunk.draft_means[self.layer], part, PARTS)
                if t:
                    draft_fold.fold(self.make(t.card, M), 'Mean', [t.h, t.act])
                if part not in OWN[self.hub]:
                    self.edges.between(leaf, hub, t and t.act, dst, 'mean')
                elif t:
                    hub.copy(t.act, dst)
        if hub and self.layer == MODEL.draft.taps[-1]:
            chunk_extras.seeds(self, e)

    def begin(self):
        """The first layer has the streams made of the embeddings. Behind n-gram rows, too, nobody has made the input yet."""
        for t in self.t:
            q = self.ep[t.card]
            with self.section(M*t.part):
                if not self.layer:
                    q.op('v41_hyper_begin', [t.emb, t.h, t.gates_in], work=M*STREAMS//256, scratch=256)
                if self.layer and self.layer-1 not in TAIL_NORM:
                    continue
                for j in range(M//256):
                    a = self.make(t.card, 256)
                    a.weights = q.weights
                    c = NS(g=a, **{k: Panel(getattr(t, v), j, M//256) for k, v in dict(h='h', gates='gates_in', x='x', activation='act').items()})
                    collapse(c, self.prefix+'attn_norm.weight')
                    chunk_hyper_gates.mixes(a, c.h, self.prefix+'hc_attn_', c.gates)
                parallel.copy(q, t.act, t.req, width=2*HIDDEN, count=M*2*HIDDEN)

    # ---- attention

    def attention(self):
        spec, chunk = self.spec, self.chunk
        if spec.lookup:
            self.head_weights()
        if self.edges:
            with self.section(M*OWN[self.leaf][0]):     # the hub projects the rows of the leaf, too
                a, b = self.both(self.ep.__getitem__)
                self.edges.between(b, a, *reversed(self.both(lambda c: Panel(self.packet[c], self.leaf, 2))), 'x')
        self.arena = arena = [copy(a) for a in chunk.arena]
        for a in arena:
            a.buffers = list(a.buffers)
            a.rewind()
        self.keys, leaf = [None, None], self.cards[LEAF]
        if spec.lookup and leaf is not None:
            # The leaf ranks its queries on a copy of the keys. In return it has the room of the rows, which only the hub reads.
            self.keys[LEAF] = keep(arena[leaf], spec.capacity*136//2048, 512, self.ep[leaf].tt.uint32)
        if spec.capacity:
            self.slab = [keep(a, 65536, 512, q.tt.bfloat16, pitch=1024) for a, q in zip(arena, self.ep)]
        # The queries of the part that is at work. Q_a leaves its own output and the keys and values in the same rows on the hub.
        self.raw = [keep(a, BLOCK, chunk_matrix_shapes.RAW_ROW if q.card == leaf else chunk_matrix_shapes.QKV_ROW, q.tt.uint32) for a, q in zip(arena, self.ep)]
        self.oa = [keep(a, PARTS*BLOCK*OA_SLICE[0]//1024, 1024, q.tt.bfloat16, pitch=2048) for a, q in zip(arena, self.ep)]
        if self.keys[LEAF]:
            arena[leaf].buffers.append(self.packet[leaf])
            arena[leaf].used.append(40 << 20)       # until block() is through with the scores, which have their place there
        base = [list(a.used) for a in arena]
        for b in range(N//BLOCK):
            with self.section(BLOCK*b):
                for a, used in zip(arena, base):
                    a.used = list(used)
                self.block(b)
        for a, own in zip(chunk.arena, arena):
            a.peak = max(a.peak, own.peak)
        self.arena = chunk.arena

    def head_weights(self):
        """How much each head of the index counts for a row (chunk_index_products.weights), on all cards."""
        both, start = self.chunk.index_weights, MODEL.layers[self.layer].mixer.lookup.ranked_from
        for t in self.t:
            with self.section(M*t.part):
                out = Panel(both[t.card], t.part, PARTS)
                chunk_index_products.project(self.make(t.card, M), panels(t.x, M//32), panels(out, M//32), *HEAD_WEIGHTS, first=start,
                                 ctrl=Panel(self.chunk.ctrl[t.card], M//32*(t.part+1)-1, N//32), weight=self.ep[t.card].weights['ranking.proj', self.layer])
        if not self.edges:
            return
        pages = N*HEAD_WEIGHTS[0]//512
        packets = [q.temp('index.weights', pages, 512) for q in self.ep]
        with self.section(0):
            for q, x, packet in zip(self.ep, both, packets):
                chunk_index_products._repage_128_2k(q, Panel(x, shard(q), 2), Panel(packet, shard(q), 2), pages=pages//2, unpack=False)
            for q, packet in zip(self.ep, packets):
                self.swap(q, packet)
            for q, x, packet in zip(self.ep, both, packets):
                chunk_index_products._repage_128_2k(q, Panel(packet, 1-shard(q), 2), Panel(x, 1-shard(q), 2), pages=pages//2, unpack=True)

    def block(self, b):
        """512 rows. The hub projects them and commits their keys and values, for all cards. Then every card computes the heads of its
        parts, and from the results of all heads its columns."""
        chunk, spec, arena = self.chunk, self.spec, self.arena
        cards = [self.make(card, BLOCK, arena) for card in CARDS]
        for q in cards:
            q.ctrl = Panel(chunk.ctrl[q.card], b, N//BLOCK)
        g, p = self.both(cards.__getitem__)
        kind, pages = parallel.delta_layout(spec)
        ctrl, blocks, selection, weights, identity = (self.both(ts.__getitem__) for ts in (
            chunk.ctrl, chunk.blocks, chunk.selection, chunk.index_weights, chunk.identity))
        # Its lists are pairs of the hub and the leaf, but for `cards`.
        now = NS(g=g, peer=p, edges=self.edges, block=b, cards=cards, kind=kind, panel_pages=(pages+7)//8*8,
                 make=lambda side, rows: self.make(self.cards[side], rows, arena), control=self.both(lambda c: cards[c].ctrl),
                 record_keys=self.keys, record_pages=identity, record_blocks=blocks, chunk_ctrl=ctrl, chunk_selected=selection, chunk_head_weights=weights[HUB], chunk_leaf_weights=weights[LEAF])
        if self.keys[LEAF]:
            room = self.packet[p.card]
            p.locals.update({'attn.scores': View(room, 4096, 2048, p.tt.uint32, 8192, 0),
                             ('wire', 'query.matrix'): View(room, 2*QUERY_PAGES, 512, p.tt.uint32, 2048, 0)})
        now.qa = self.both(lambda c: cards[c].buffer('panels.qa', ATTN.q_rank//32*PANELS, 1024, cards[c].tt.bfloat16))
        now.delta = self.both(lambda c: cards[c].temp('chunk.delta', PANELS*now.panel_pages, 512))
        self.project(now)
        if self.edges:
            self.edges.between(g, p, *now.delta, 'chunk.delta')
        # What only the lookup needed is free again.
        for a, high in zip(arena, now.high):
            a.used = high[:3]+[0]*(len(high)-3)
        for q in cards:
            self.heads(now, q)
        if self.layer == LAST:
            return
        if self.edges:
            for q in cards:
                self.swap(q, self.oa[q.card])
        # The FP32 sums run along this list: the parts in ascending order, on every card.
        for t in self.t:
            q, oa = cards[t.card], self.oa[t.card]
            ptr = self.pointer('attn_output_b.weight', t.card)
            if q.weight_width(ptr) != 4:
                raise ValueError('the prefill reads O_b in BFP4')
            ptr += (t.part-OWN[shard(q)][0])*OB_PAGES//8*page_bytes(4)
            chunk_matrix.dense(q, OB_SLICE, [Panel(Panel(oa, k, PARTS), i, 4) for k in range(PARTS) for i in range(4)],
                            panels(Panel(t.ob, b, N//BLOCK)), ptr, bits=4)

    def project(self, now):
        """The hub: Q_a, the keys and values, and what the windows and the KV plane get of them (now.delta). Both: the lookup."""
        g, p, b, spec = now.g, now.peer, now.block, self.spec
        rows, x, qr = [], None, None
        if g:
            for j in range(PANELS):
                u = now.make(HUB, 32)
                u.ctrl, u.in_panels, u.panel_shared = Panel(now.control[HUB], j, PANELS), True, g.locals
                rows.append(NS(g=u, peer=None, chunk_panel_number=j, chunk_qr=None))
            activation = g.buffer('bf', BLOCK, HIDDEN, g.tt.bfloat16)
            parallel.copy(g, Panel(self.packet[g.card], b, N//BLOCK), activation, width=2*HIDDEN)
            x = chunk_matrix_shapes.tiled(g, panels(activation), 'attn', HIDDEN)
            chunk_matrix.dense(g, QKV[0], x, panels(now.qa[HUB]), self.pointer('attn_q_a.weight', g.card), joined=panels(self.raw[g.card]))
        if self.edges and self.layer < LAST:
            self.edges.between(g, p, *now.qa, 'chunk.qa')
        if g:
            qr = g.temp('ranking.qr.block', BLOCK, QUERY[1]) if spec.lookup else None
            coeffs = attention_inputs.prepare_batch(g, self.raw[g.card], qr, g.temp('panels.unpublished', 160, 512), spec.config, fan=now.delta[HUB],
                                               panel_pages=now.panel_pages)
        now.high = [list(a.used) for a in self.arena]
        if not spec.lookup:
            return
        for a, one in zip(rows, panels(qr) if g else ()):
            a.chunk_qr = one
        self.search(now, rows, x, qr, MODEL.layers[self.layer].mixer.lookup)
        if g and self.edges:
            self.records(now, rows, coeffs)

    def search(self, now, rows, x, qr, look):
        """The records that a lookup layer selects for each row, and before them its own records if it writes some."""
        g, p, b, spec, chunk, packed = now.g, now.peer, now.block, self.spec, self.chunk, None
        at, own = PANELS*b, PANELS//LAYOUT.shards
        if g:
            u32, selection, weights, blocks = g.tt.uint32, now.chunk_selected[HUB], now.chunk_head_weights, now.record_blocks[HUB]
            now.chunk_shares = NS(qr=qr, query=g.buffer('ranking.q.block', BLOCK, QUERY[0], u32))
            now.chunk_ranking = NS(panels=own, rotated=g.buffer('ranking.rot.block', BLOCK*look.heads, look.dim, u32), weights=weights,
                               selection=selection, ctrl=now.chunk_ctrl[HUB])
            for j, a in enumerate(rows):
                a.g.locals.update({'attn.qr': a.chunk_qr, 'attn.query': Panel(now.chunk_shares.query, j, PANELS), 'dsa.rotated': Panel(now.chunk_ranking.rotated, j, PANELS),
                                   'attn.weights': Panel(weights, at+j, N//32), 'attn.selected': Panel(selection, at+j, N//32)})
                if j < own and (self.layer in MODEL.nominators or look.candidates):
                    a.l20_blocks = Panel(blocks, own*b+j, own*N//BLOCK)
            packed = chunk_index_products.packed(g, self.prefix+'indexer.attn_q_b.weight')
        if self.edges and not b:
            self.edges.between(g, p, packed, p and chunk.query_matrix, 'query.matrix')
        # Four panels at a time are what a card of four projects: chunk_index_products.queries.
        leaf = []
        for k in range(PARTS):
            some = rows[4*k:4*k+4]
            if k < QUARTERS:
                if g:
                    chunk_index_products.project(now.make(HUB, 128), [a.chunk_qr for a in some], [a.g.locals['attn.query'] for a in some], *QUERY,
                                     first=look.ranked_from, ctrl=some[-1].g.ctrl, weight=packed)
                continue
            pages = 128*QUERY[1]//512
            wire, there = [q and q.temp(('chunk.qr', k), pages, 512) for q in (g, p)]
            if g:
                chunk_index_products._repage_1k(g, Panel(qr, k, PARTS), wire, total_bytes=2048*pages)
            self.edges.between(g, p, wire, there, 'chunk.qr')
            if p:
                q = now.make(LEAF, 128)
                q.in_panels, q.panel_shared, q.ctrl = True, p.locals, Panel(now.control[LEAF], k, PARTS)
                y, rotated = q.buffer('chunk.query', 128, QUERY[0], q.tt.uint32), q.buffer('chunk.rotated', 128*look.heads, look.dim, q.tt.uint32)
                chunk_index_products.project(q, [there], panels(y, 4), *QUERY, first=look.ranked_from, ctrl=Panel(now.control[LEAF], 4*k+3, PANELS),
                                 weight=chunk.query_matrix, x_page2k=True)
                compressor.query(q, y, rotated, spec.config, index_start=look.ranked_from)
                leaf.append((k, rotated))
        if g:
            chunk_attention.records(rows, now, spec, x)
            chunk_index.prefix_block(rows, now, spec)
        if self.edges:
            chunk_index_four.refresh(now, spec)
        if g:
            chunk_index.rank(rows[:own], now, spec, now.chunk_ranking)
        for k, rotated in leaf:
            chunk_index_four.score(now, spec, LEAF, k, rotated)
        if self.edges:
            self.edges.between(p, g, *reversed(self.both(lambda c: Panel(chunk.selection[c], 2*b+1, 2*N//BLOCK))), 'chunk.selection')

    def records(self, now, rows, coeffs):
        """The numbers of the selected records, and the new ones, behind the rows of the window in the packet for the leaf."""
        g, kind = now.g, now.kind
        values, selected = rows[0].chunk_hist[0], Panel(now.chunk_selected[HUB], now.block, N//BLOCK)
        carry, stride = None, 24
        if kind == 3:
            carries = [a.g.locals['panels.carry'] for a in rows]
            carry, stride = chunk_attention._contiguous(carries), carries[0].shape[0]
            if carry is None:
                raise ValueError('the carries of a block have to be neighbours')
        parallel.delta_tx_batch(g, now.control[HUB], now.delta[HUB], g.cache(f'attn.window.{self.layer}', g.slots*160, 512), coeffs, selected, values,
                          carry, kind=kind, panel_pages=now.panel_pages, carry_stride=stride)

    def heads(self, now, q):
        """The parts of a card, 16 heads each: Q_b, the attention, O_a. All of them read the same windows and records, so the attention is one program."""
        spec, layer, card, b, side = self.spec, self.layer, q.card, now.block, self.cards.index(q.card)
        kind = 0 if side == HUB else now.kind           # what the hub has written of its window and records already
        fp, bf16, chunk, ctrl = q.tt.float32, q.tt.bfloat16, self.chunk, now.control[side]
        window = q.cache(f'attn.window.{layer}', q.slots*160, 512)
        values = q.cache(f'attn.global.{spec.source}', plane_rows(spec.capacity), spec.value_words) if spec.capacity else None
        partial = q.cache(f'attn.partial.{layer}', q.slots*17, 1024) if kind == 3 else None
        chosen = Panel(chunk.selection[card], b, N//BLOCK)
        # The window goes on behind every panel, so the older ones are kept. The last panel reads the ring itself.
        holds, coeffs = q.temp('chunk.holds', (PANELS-1)*160, 512), q.temp('chunk.coeffs', BLOCK, 128)
        parallel.delta_hold_batch(q, ctrl, now.delta[side], window, holds, coeffs, selected=chosen, values=values, partial=partial, kind=kind,
                            panels=PANELS, panel_pages=now.panel_pages)
        if layer == LAST:
            return
        if spec.capacity:
            meta, inverse = (Panel(t, b, N//BLOCK) for t in chunk.records[card])
            chunk_records.prepare(q, spec, ctrl, chosen, values, self.slab[card], meta, inverse, b, spec.lookup)
        rows, parts, outputs, raws = [], [], [], []
        for j in range(PANELS):
            u = self.make(card, 32, self.arena)
            u.ctrl, u.in_panels, u.panel_shared = Panel(ctrl, j, PANELS), True, q.locals
            rows.append(u)

        def turned(i):
            """The program that turns the queries of a part. Those with a KV plane do it one after the other, behind the attention that reads the queries of Q_b
            (chunk_records.attend), and so into the same place."""
            queries = q.temp(('chunk.queries', 0 if spec.capacity else i), BLOCK*HEADS, ATTN.head_dim)
            program(q, 'v41_chunk_rope_32' if spec.capacity else 'v41_chunk_rope_128', [coeffs, raws[i], queries], work=BLOCK*(4 if spec.capacity else 2),
                    unpack=(0,), config={**spec.config, 'CHUNK_RAW_COLS': raws[i].shape[1]},
                    buffers={0: (fp, 4096, 6), 16: (fp, 4096, 6), 17: (fp, 4096, 4 if spec.capacity else 8)})
            return panels(queries)
        for i, part in enumerate(OWN[shard(q)]):
            raws.append(q.temp(('chunk.raw', i), BLOCK, chunk_matrix_shapes.RAW_ROW) if spec.capacity else self.raw[card])
            outputs.append([q.buffer(('chunk.heads', i, j), QB_SLICE[0]//32, 1024, bf16) for j in range(PANELS)])
            chunk_matrix.dense(q, QB_SLICE, panels(now.qa[side]), panels(raws[i]), self.pointer('attn_q_b.weight', card, i))
            queries, terms = panels(raws[i]) if spec.capacity else turned(i), []
            for j, (u, out) in enumerate(zip(rows, outputs[-1])):
                u = copy(u)
                u.part = part
                terms.append((u, queries[j], Panel(holds, j, PANELS-1) if j < PANELS-1 else window, values,
                              Panel(chosen, j, PANELS), Panel(coeffs, j, PANELS), out))
            parts.append(terms)
        if spec.capacity:
            start = len(self.order)
            chunk_records.attend(parts, self.slab[card], meta, turned)
            self.attends.append((b, (range(start, start+1), range(start+1, len(self.order)))))
        else:
            for terms in parts:
                for j in range(0, PANELS, 4):
                    chunk_heads_window.append([(u, y, w, c, out) for u, y, w, _, _, c, out in terms[j:j+4]])
        for i, part in enumerate(OWN[shard(q)]):
            chunk_matrix.dense(q, OA_SLICE, outputs[i], panels(Panel(self.oa[card], part, PARTS)), self.pointer('attn_output_a.weight', card, i))

    # ---- between attention and the experts

    def collect(self):
        """The columns of O_b that a card has for the rows of the other one: a part of them in each of four transfers. They go where
        the experts' input of these rows will be."""
        self.away = {}              # (part of the columns, part of the rows) -> where they are
        if not self.edges:
            return
        for r in range(PARTS//2):
            with self.section(M*r):
                for i in range(PARTS//2):
                    for q in self.ep:
                        own, other = OWN[shard(q)], OWN[1-shard(q)]
                        into = Panel(self.packet[q.card], 2*other[r]+i, 2*PARTS)
                        self.away[other[i], own[r]] = into
                        self.edges.swap(q, Panel(self.part(own[i]).ob, other[r], PARTS), into)

    def between(self):
        """What a card does for its own rows: attention into the streams, the experts of every row, the shared expert."""
        columns = {t.part: t.ob for t in self.t}
        for t in self.t:
            q = self.ep[t.card]
            with self.section(M*t.part):
                for k in range(PARTS):
                    src = self.away.get((k, t.part)) or Panel(columns[k], t.part, PARTS)
                    parallel.copy(q, src, t.y, dst_rows=OB_WIDTH*k, width=OB_WIDTH, count=M*OB_WIDTH)
                for j in range(M//BLOCK):
                    chunk_streams.postattn(q, t, j*BLOCK, self.prefix, t.h)
                own, q.part = q.part, t.part
                chunk_router.route(q, t.x, t.route, View(q.locals['scratch.mid'], M, MODEL.moe.experts, q.tt.uint32, 4*MODEL.moe.experts, 8 << 20), t.req)
                q.part = own
                run_shared(q, t)
                for io, desc in q.wf_shared:
                    q.append(q.tt.generic_op, io, desc)
                q.wf_shared = []
            with self.section(M*t.part, missing=True):
                q.copy(self.chunk.nobody[t.card], t.route)
        if self.edges:
            meta = [q.temp('route.meta', N//16, 512) for q in self.ep]
            with self.section(0):
                for q, route, wire in zip(self.ep, self.route, meta):
                    q.copy(Panel(route, shard(q), 2), Panel(wire, shard(q), 2))
                for ts in (self.packet, meta):
                    for q, t in zip(self.ep, ts):
                        self.swap(q, t)
                for q, route, wire in zip(self.ep, self.route, meta):
                    q.copy(Panel(wire, 1-shard(q), 2), Panel(route, 1-shard(q), 2))
        for t in self.t:
            t.gates_in, t.gates_out = t.gates_out, t.gates_in

    # ---- behind the experts

    def finish(self, images):
        """The sums of the experts into the streams, and if nothing comes in between, the input of the next layer."""
        nxt = f'blk.{self.layer+1}.'
        if self.layer not in TAIL_NORM:
            for q in self.ep:
                for key in nxt+'attn_norm.weight', nxt+'hc_attn_scale.weight', nxt+'hc_attn_base.weight', ('vec_mfpu', nxt+'hc_attn_fn.weight'):
                    if key not in q.weights:
                        self.bind(q, key, images[key], True)
        for t in self.t:
            q, sums = self.ep[t.card], dict(y=t.common, reply=t.reply)
            with self.section(M*t.part):
                for j in range(M//BLOCK):
                    if self.layer in TAIL_NORM:
                        chunk_streams._rows(q, t, j*BLOCK, q.input(self.prefix+'attn_norm.weight'), ep=sums)
                    else:
                        chunk_streams.postffn(q, NS(**{**vars(t), 'act': t.req}), sums, j*BLOCK, nxt)
            if self.layer not in TAIL_NORM:
                t.gates_in, t.gates_out = t.gates_out, t.gates_in


def prime(e, ids, chunk, slot, words):
    """Build the programs of all layers and run them once, over a chunk of a made-up prompt. So TT-NN has compiled all of them. words: chunk_agree.Words."""
    from ..engine import complete
    from .chunk_run import EmbeddingAhead, apply
    for layer in range(DEPTH):
        chunk.cache[layer] = Rows(e, e.device.chunk_images[layer], layer, chunk)
    chunk.embedding_ahead = ahead = EmbeddingAhead(e.embedding_rows, e.link.rank)
    try:
        if chunk.lots:
            chunk.lots.chunk(None, ())
        complete(apply(e, ids, 0, chunk, words, fill=None, slot=slot))
        if chunk.lots:
            chunk.lots.give_back()
    finally:
        ahead.close()
        chunk.embedding_ahead = None
    chunk.compiled = True
