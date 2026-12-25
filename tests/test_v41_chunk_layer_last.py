"""The last layer of a chunk on two hosts with two cards each (chunk_layer_four.Rows): what its programs leave on every card, and what they leave alone.

No card and no kernel: every program is replaced by what it does to the memory of its card, where a number says which bytes these are. The queues
of the four cards run side by side, and a transfer waits for its other end."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import (draft_features, draft_fold, kv_plan, attention_inputs, graph, chunk_matrix, chunk_edges, chunk_matrix_shapes, chunk_draft_seed,
                         chunk_send, chunk_exchange, chunk_extras, chunk_front)
from rapidtt.v41.chunk_layer_four import CARDS, LAST, M, N, SHORTS, Chunk, Rows
from rapidtt.v41.chunk_send import LOCAL, WIDE
from rapidtt.v41.chunk_weight_feed import Image
from rapidtt.v41.graph import Graph, Storage

HIDDEN, TAPS = MODEL.hidden, MODEL.draft.taps
STREAMS, ROW, CONTROL, IDS = 4*MODEL.streams_dim, 2*HIDDEN, 1024, 4*MODEL.index.keep         # bytes of a row: residual streams, BF16, controls, records
QA, RAW, DELTA = 2*MODEL.attention.q_rank, 4*chunk_matrix_shapes.QKV_ROW, 40*2048//32                  # of the packed queries, of all that Q_a gives, of a window
WEIGHTS, GAMMA = 'blk.%d.attn_q_a.weight' % LAST, chunk_front.gamma_image(LAST)


class Bytes(tuple):
    """Runs (what, first byte, bytes) of bytes that lie one behind the other."""
    def __new__(cls, *runs):
        out = []
        for what, first, size in runs:
            if out and out[-1][0] == what and out[-1][1]+out[-1][2] == first:
                out[-1] = what, out[-1][1], out[-1][2]+size
            elif size:
                out.append((what, first, size))
        return super().__new__(cls, out)

    def cut(self, start, stop):
        out, at = [], 0
        for what, first, size in self:
            a, b = max(start-at, 0), min(stop-at, size)
            if a < b:
                out.append((what, first+a, b-a))
            at += size
        return Bytes(*out)


class Buffer:
    """Pages on the eight banks of a card. Addresses count the bytes of one bank."""
    def __init__(self, card, rows, width, dtype):
        self.shape, self.dtype, self.page, self.address = (rows, width), dtype, width*(2 if dtype == 'bf16' else 4), card.free
        card.free += -(-rows//8)*self.page+64

    def buffer_address(self):
        return self.address

    def buffer_page_size(self):
        return self.page


class Card:
    """The memory of a card, the programs that it still has to run, and the blocks that its window has got."""
    def __init__(self):
        self.free, self.extents, self.todo, self.window, self.seeds = 1 << 20, [], [], [], []

    def write(self, t, value):
        page, start = t.buffer_page_size(), t.buffer_address()
        end, left = start+-(-t.shape[0]//8)*page, []
        if sum(size for *_, size in value) > t.shape[0]*page:
            raise AssertionError(('more than there is room for', value, t.shape, page))
        for a, b, p, old in self.extents:               # what stays of an older one, in whole rows of banks
            if b <= start or end <= a:
                left.append((a, b, p, old))
                continue
            before, behind = max(start-a, 0)//p, -(-(min(end, b)-a)//p)
            if before:
                left.append((a, a+before*p, p, old.cut(0, 8*before*p)))
            if a+behind*p < b:
                left.append((a+behind*p, b, p, old.cut(8*behind*p, 8*(b-a))))
        self.extents = [*left, (start, end, page, value)]

    def read(self, t):
        page, start = t.buffer_page_size(), t.buffer_address()
        end, runs = start+-(-t.shape[0]//8)*page, []
        for a, b, p, value in sorted(self.extents, key=lambda e: e[0]):
            if a < end and start < b:
                if p != page or (a-start) % p:
                    raise AssertionError('pages of another size')
                runs += value.cut(8*max(start-a, 0), 8*(min(end, b)-a))
        return Bytes(*runs).cut(0, t.shape[0]*page)


class Machine:
    """Both hosts, each with its Chunk. e, chunk: by the rank."""
    def __init__(self, test):
        self.test, self.cards = test, [[Card() for _ in CARDS] for _ in range(LAYOUT.ranks)]
        self.tt = NS(uint32='u32', bfloat16='bf16', float32='f32', ROW_MAJOR_LAYOUT=None, generic_op=None,
                     empty=lambda shape, dtype, layout, device: Buffer(device, *shape, dtype))
        for target, name, value in (
                (graph, 'place', lambda tt, device, data: Buffer(device, *data.shape, 'u32')), (Graph, 'op', lambda q, *a, **kw: self.op(q, *a, **kw)),
                (draft_fold, 'program', self.program), (attention_inputs, 'program', self.program), (chunk_matrix, 'dense', self.dense),
                (chunk_edges, 'program', self.one_way), (chunk_send, 'program', self.one_way), (chunk_exchange, 'program', self.both_ways),
                (chunk_draft_seed, 'project', self.seed), (chunk_draft_seed, 'finish', lambda groups: None)):
            test.enterContext(patch.object(target, name, value))
        paged = kv_plan.PAGED_KV, kv_plan.SLOTS
        test.addCleanup(lambda: kv_plan.configure(1) if not paged[0] else None)
        kv_plan.configure_paged(8)
        self.e = [self.engine(rank) for rank in range(LAYOUT.ranks)]
        self.chunk = [Chunk(e) for e in self.e]
        for rank, chunk in enumerate(self.chunk):
            for card, t in zip(CARDS, chunk.t):
                first = M*LAYOUT.shard(rank, card)
                memory = self.cards[rank][card]
                memory.write(t.h, Bytes(('streams', first*STREAMS, M*STREAMS)))
                memory.write(t.req, Bytes(('inputs', first*ROW, M*ROW)))
                memory.write(t.selection, Bytes(('records', 0, N*IDS)))
                memory.write(chunk.ctrl[card], Bytes(('controls', 0, N*CONTROL)))
            if rank == LAYOUT.draft_rank:
                for tap in TAPS[:-1]:
                    t = chunk.draft_means.setdefault(tap, chunk.base[HUB].bf16(N, HIDDEN))
                    self.cards[rank][HUB].write(t, Bytes(((tap, 'means'), 0, N*ROW)))

    def engine(self, rank):
        cards = self.cards[rank]
        weights = Buffer(cards[HUB], chunk_front.W_PAGES, 512, 'u32')
        dev = NS(tt=self.tt, cards=cards, ram={}, panel_cache=False, pinned={}, weights=[weights])
        if rank == LAYOUT.layer_rank(LAST):
            dev.pinned[WEIGHTS] = None, None, None, weights.buffer_address()
            cards[HUB].write(weights, Bytes(('weights', 0, chunk_front.W_PAGES*2048)))
        storage = Storage(dev, rank, kv_plan.SLOTS)
        for card, fixed in zip(cards, storage.fixed):
            fixed.update({'links.rx': (1, 2, 3, 4), 'links.cast': Buffer(card, 110, 320, 'u32')})
        return NS(device=dev, storage=storage, link=NS(rank=rank), edges=NS(tt=self.tt, rank=rank),
                  chunk_sockets={(card, sender): None for card in CARDS for sender in range(LAYOUT.ranks)}, chunk_duplex=dict.fromkeys(CARDS),
                  chunk_local={(card, 2048): (None, None) for card in CARDS}, chunk_duplex_local=(None, None),
                  draft=NS(bind=lambda g: Graph(storage, HUB, g.batch, g.order)))

    # ---- the programs, as they are made
    def op(self, q, name, tensors, args=(), **_):
        q.append(name, tuple(tensors), args)

    def program(self, q, name, tensors, **_):
        q.append(name, tuple(tensors), q.batch)

    def dense(self, q, dims, inputs, outputs, ptr, *, joined, bits, raw_x):
        q.append('projection', (*inputs, *outputs, *joined), ptr)

    def one_way(self, q, socket, packet, sender, receiver, pipe=None, defer=False, co=None):
        same = sender//LAYOUT.cards == receiver//LAYOUT.cards
        return self.wire(q, [(sender, receiver, LOCAL[sender % LAYOUT.cards] if same else WIDE[sender//LAYOUT.cards], packet)], pipe, defer)

    def both_ways(self, q, out_socket, in_socket, out, into, lanes, peer, *, defer=False, pages=None, pipe=None, co=None):
        me = LAYOUT.shard(q.rank, q.card)
        return self.wire(q, [(me, peer, lanes, out), (peer, me, lanes, into)], pipe, defer)

    def wire(self, q, legs, pipe, defer):
        legs = [*(pipe or ()), *legs]
        if defer:
            return legs
        q.append('wire', tuple(legs), None)

    def seed(self, groups, tap):
        groups[0].g.append('seed', tuple(a.features.locals[draft_features.mean_key(tap)] for a in groups), tap)

    # ---- and what they do when they run
    def run(self, *commands):
        """The lists of programs of each host, one behind the other, until all cards are through."""
        for rank, lists in enumerate(commands):
            for q, i in (x for some in lists for x in some.order):
                name, tensors, args = q.ops[i]
                self.cards[rank][q.card].todo.append((name, list(tensors), args))
        cards = [card for host in self.cards for card in host]
        while any(card.todo for card in cards):
            moved = False
            for card in cards:
                while card.todo and card.todo[0][0] != 'wire':
                    name, tensors, args = card.todo.pop(0)
                    getattr(self, 'do_'+name)(card, tensors, args)
                    moved = True
            running = {(me, *leg[:3]): leg for me, card in enumerate(cards) if card.todo for leg in card.todo[0][1]}
            for (me, a, b, lanes), leg in list(running.items()):
                other = running.get((b, a, b, lanes))
                if me != a or not other:
                    continue
                self.test.assertEqual(leg[3].shape[0], other[3].shape[0])
                cards[b].write(other[3], cards[a].read(leg[3]))
                for end, x in (a, leg), (b, other):
                    cards[end].todo[0][1].remove(x)
                moved = True
            for card in cards:
                if card.todo and not card.todo[0][1]:
                    card.todo.pop(0)
            self.test.assertTrue(moved, ('nobody can go on', [card.todo[:1] for card in cards]))

    def rows(self, card, tensors, what, size):
        """The rows that these tensors have, if they are such ones and nothing else."""
        (found, first, there), = Bytes(*(run for t in tensors for run in card.read(t)))
        self.test.assertEqual((found, first % size, there % size), (what, 0, 0))
        return first//size, there//size

    def do_v41_copy(self, card, tensors, args):
        src, dst = tensors
        card.write(dst, card.read(src))

    def do_v41_draft_fold(self, card, tensors, rows):
        streams, means = tensors
        first, there = self.rows(card, [streams], 'streams', STREAMS)
        self.test.assertGreaterEqual(there, rows)
        card.write(means, Bytes(((LAST, 'means'), first*ROW, rows*ROW)))

    def do_projection(self, card, tensors, weights):
        x, queries, raw = tensors[0], tensors[1:17], tensors[17:]
        first, there = self.rows(card, [x], 'inputs', ROW)
        self.test.assertEqual(there, 512)
        place = NS(shape=(chunk_front.W_PAGES, 512), buffer_address=lambda: weights, buffer_page_size=lambda: 2048)
        self.test.assertEqual(card.read(place), Bytes(('weights', 0, chunk_front.W_PAGES*2048)))
        for ts, what, size in (queries, 'queries', QA), (raw, 'raw', RAW):
            for i, t in enumerate(ts):
                card.write(t, Bytes((what, (first+32*i)*size, 32*size)))

    def do_v41_attention_inputs(self, card, tensors, rows):
        controls, raw, _, _, _, delta, _ = tensors
        self.test.assertEqual(self.rows(card, [controls], 'controls', CONTROL), self.rows(card, [raw], 'raw', RAW))
        first, there = self.rows(card, [raw], 'raw', RAW)
        self.test.assertEqual(there, rows)
        card.write(delta, Bytes(('delta', first*DELTA, rows*DELTA)))

    def do_v41_kv_delta(self, card, tensors, args):
        controls, delta, window, coeffs, holds, _ = tensors
        self.test.assertEqual(args, [0, 40, 16])
        self.test.assertEqual(self.rows(card, [controls], 'controls', CONTROL), self.rows(card, [delta], 'delta', DELTA))
        for t in window, coeffs, holds:
            card.write(t, Bytes(('others', 0, 0)))
        card.window.append((window, self.rows(card, [delta], 'delta', DELTA)))

    def do_seed(self, card, tensors, tap):
        card.seeds.append((tap, self.rows(card, tensors, (tap, 'means'), ROW)))


@unittest.skipUnless(LAYOUT.shards == 4, 'another layout: chunk_layer_few.py')
class LastLayer(unittest.TestCase):
    def setUp(self):
        self.machine = m = Machine(self)
        # Every image of the layer. Only one of them is of any use.
        shapes = (10048, 512), (1, 512), (1, HIDDEN), (1, HIDDEN)
        shared, *others = (Image(shape, 0, 64*i) for i, shape in enumerate(shapes))
        images = dict(zip((GAMMA, f'blk.{LAST}.ffn_norm.weight', f'blk.{LAST}.attn_norm.weight'), others))
        images['layer.shared'] = shared, {k: (8, 0) for k in ('layer.gate', 'layer.up', 'layer.down')}
        self.plans = {rows: [Rows(e, images, LAST, chunk, rows) for e, chunk in zip(m.e, m.chunk)] for rows in (N, *SHORTS)}
        self.images = images

    def chunk(self, plan, fill):
        """Run it for so many rows. Returns the blocks of the seed."""
        blocks = chunk_extras.seed_blocks(fill)
        self.machine.run(*([p.front(fill, None), *(p.seed_cmds[b] for b in blocks if p.seed_cmds)] for p in self.plans[plan]))
        return blocks

    def test_windows_and_seed(self):
        """Every card gets the rows of its windows, block for block, and the hub of the draft model the means of all rows."""
        m = self.machine
        for plan, fill in (N, N), (N, 1500), (N, 3585), (512, 512), (512, 130), (1024, 1024), (1024, 600):
            with self.subTest(plan=plan, fill=fill):
                for card in (card for host in m.cards for card in host):
                    card.window.clear(), card.seeds.clear()
                blocks = self.chunk(plan, fill)
                for rank, host in enumerate(m.cards):
                    for c, card in enumerate(host):
                        window = m.e[rank].storage.pages[c][f'attn.window.{LAST}']
                        self.assertEqual(card.window, [(window, (512*b, 512)) for b in range(-(-fill//512))])
                draft = m.cards[LAYOUT.draft_rank][HUB]
                self.assertEqual(draft.read(m.chunk[LAYOUT.draft_rank].draft_means[LAST]).cut(0, plan*ROW), Bytes(((LAST, 'means'), 0, plan*ROW)))
                self.assertEqual(draft.seeds, [(tap, (256*b, 256)) for b in blocks for tap in TAPS])
                self.assertFalse(any(card.seeds for host in m.cards for card in host if card is not draft))

    def test_nothing_else(self):
        """No program that is not for the windows or the seed, no weights but those of the norm of the keys and values, and no experts."""
        for rows, plans in self.plans.items():
            for rank, p in enumerate(plans):
                with self.subTest(rows=rows, rank=rank):
                    self.assertEqual([[image is self.images[GAMMA] for image, _ in some] for some in p.upload], [[True], [True]])
                    self.assertEqual((p.tail.order, p.ep_cmd, p.attends, p.ob_tail), ([], {}, [], {}))
                    self.assertEqual({q.ops[i][0] for q, i in p.order} - {'v41_copy', 'v41_draft_fold', 'projection', 'v41_attention_inputs', 'wire'}, {'v41_kv_delta'})
                    self.assertEqual(p.seed_cmds and len(p.seed_cmds), rows//256 if rank == LAYOUT.draft_rank else None)

    def test_routes(self):
        """The experts of a chunk read the routes of 4,096 rows, and a plan writes those of its own rows. So plans of other sizes have others: what one
        leaves behind the rows of a smaller one would be rows of that."""
        for rank in range(LAYOUT.ranks):
            for card in CARDS:
                routes = {plans[rank].t[card].route.buffer_address() for plans in self.plans.values()}
                self.assertEqual(len(routes), len(self.plans))

    def test_what_stays(self):
        """The streams before the layer, the input of its attention and the records that a layer before it has selected: a step can still take its row."""
        m = self.machine
        for plan, fill in (N, N), (N, 1500), (512, 300), (1024, 1000):
            with self.subTest(plan=plan, fill=fill):
                self.chunk(plan, fill)
                for rank, chunk in enumerate(m.chunk):
                    for c, t in enumerate(chunk.t):
                        first, card = M*LAYOUT.shard(rank, c), m.cards[rank][c]
                        self.assertEqual(card.read(t.h), Bytes(('streams', first*STREAMS, M*STREAMS)))
                        if plan == N or (rank, c) == (0, HUB):
                            self.assertEqual(card.read(t.req), Bytes(('inputs', first*ROW, M*ROW)))
                        self.assertEqual(card.read(t.selection), Bytes(('records', 0, N*IDS)))


if __name__ == '__main__':
    unittest.main()
