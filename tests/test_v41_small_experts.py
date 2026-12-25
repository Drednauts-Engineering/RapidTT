"""The sum of a layer's experts has the same words however many ranks and cards share them (see tests/v41_small.py)."""
import os
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF
from rapidtt.v41 import hyper_streams
from rapidtt.v41.expert_fold import combine_local
from rapidtt.v41.graph import Graph, Storage
from tests.test_v41_expert_fold import packed
from tests.v41_small import open_card, read, record, write

NORM = 'blk.0.attn_norm.weight'
LAYERS = 0, 20                      # the sum begins with the even IDs, then with the odd ones
FAULTS = 'missing', 'twice', 'range', 'id', 'error'
NONE = 0xffffffff


# ---- the sum of two hosts with two cards, which every other layout has to repeat -----------------------------------------
def fold(terms):
    total = np.zeros(5120, 'f')
    for x in terms:
        total = total+x
    return total


def finite(x):
    return np.where(np.isfinite(x), x, np.float32(np.nan))


def reply(terms):
    """What the rank without the layer sends: its first term and the sum of the others, or the only one as it is."""
    return finite(fold(terms[1:])+terms[0]) if len(terms) > 1 else finite(terms[0]) if terms else fold([])


def total(first, others, shared):
    return finite(fold([*first, reply(others)] if others else first)+shared)


# ---- rows of a step --------------------------------------------------------------------------------------------------------
def patterns(rng, share=False):
    """(shard of each expert, 0 being the first, card of each, fault, slot with the fault) for a row."""
    for n in range(7):
        for cards in np.zeros(6, int), np.ones(6, int), rng.integers(2, size=6), rng.integers(2, size=6):
            yield rng.permutation(np.arange(6) >= n).astype(int), cards, None, 0
    for fault in FAULTS:
        for shard in 0, 1:
            if fault != 'twice' or LAYOUT.cards > 1 or share:
                shards = rng.integers(2, size=6)
                shards[2] = shard
                yield shards, rng.integers(2, size=6), fault, 2


def values(rng, rows, wild):
    """Numbers whose sum depends on the order. wild: some that cancel or have a sign only, and some that leave no finite norm."""
    x = rng.standard_normal((rows, 5120), 'f')
    size = 40 if wild else 12
    x[:, 1024:2048] *= np.ldexp(np.float32(1), rng.integers(-size, size, (rows, 1024)))
    if wild:
        odd = np.array([0, -0., 1, -1, 1+2**-23, 2**-24, 2**26, -2**26, 3e38, -3e38, np.inf, np.nan], 'f')
        x[:, 2048:4096] = odd[rng.integers(10, size=(rows, 2048))]
        x[:, 4096:4608] = odd[np.minimum(rng.integers(40, size=(rows, 512)), 11)]
    return x


class Rows:
    """Routes and results for a step, where the ranks and cards of this layout have them, and the sums."""
    def __init__(self, rng, layer, rows, share=False):
        b, first = len(rows), LAYOUT.first_shard(layer)
        self.route = np.zeros((b, 32), 'I')
        places = [(rank, card) for rank in range(LAYOUT.ranks) for card in range(LAYOUT.cards)]
        self.maps = {at: np.full((b, 16), NONE, 'I') for at in places}
        self.y = {at: np.full((6*b, 5120), np.nan, 'f') for at in places}
        free = {at: list(rng.permutation(6*b)) for at in places}
        self.shared, self.reply, self.total, self.in_order = [np.empty((b, 5120), 'f') for _ in range(4)]
        for r, (shards, cards, fault, slot) in enumerate(rows):
            ids = 2*np.sort(rng.choice(192, 6, replace=False)) + (shards ^ first)
            *terms, self.shared[r] = values(rng, 7, rng.integers(2))
            self.route[r, :6] = ids
            bad = set()                                 # ranks that notice the fault
            for s, (eid, card) in enumerate(zip(ids, cards)):
                rank, card = (card, HUB) if share else (LAYOUT.expert_rank(eid), card % LAYOUT.cards)
                page = free[rank, card].pop()
                self.y[rank, card][page] = terms[s]
                self.maps[rank, card][r, s] = page
                if fault and s == slot:
                    bad = {rank} if fault in ('missing', 'twice', 'range') else {0, 1}
                    if fault == 'twice':
                        self.maps[(1-rank, HUB) if share else (rank, 1-card)][r, s] = 0
                    elif fault != 'id':
                        self.maps[rank, card][r, s] = {'missing': NONE, 'range': 6*b, 'error': page}[fault]
            if fault == 'id':
                self.route[r, slot] = 384+ids[slot] % 2
            self.route[r, 12] = fault == 'error'
            split = [[x for x, shard in zip(terms, shards) if shard == i] for i in (0, 1)]
            owner = LAYOUT.layer_rank(layer)
            self.reply[r] = np.nan if 1-owner in bad else reply(split[1])
            self.total[r] = np.nan if bad else total(*split, self.shared[r])
            self.in_order[r] = finite(fold(terms)+self.shared[r])


class Sum:
    """The programs of the hubs behind the experts of a layer. All ranks are on the same card here."""
    def __init__(self, dev, layer, batch, share=False):
        b, self.owner, order = batch, LAYOUT.layer_rank(layer), []
        self.graphs = [Graph(Storage(dev, rank, 1), HUB, b, order) for rank in range(LAYOUT.ranks)]
        g = self.graphs[self.owner]
        self.reply = g.empty(10*b, 512) if LAYOUT.ranks > 1 and not share else None
        self.inputs = []                                # of every rank: routes, map and rows of the hub, packet of the leaf
        for q in self.graphs:
            q.target, q.layer = True, layer
            mine = q.rank == self.owner
            packet = q.empty(1+10*b*(6+mine), 512) if LAYOUT.cards > 1 else None
            self.inputs.append((q.empty(b, 32), q.empty(b, 16), q.empty(6*b, 5120), packet))
        reply_map, terms = None, self.reply
        for q, args in zip(self.graphs, self.inputs):
            if q is not g:
                if share:
                    _, reply_map, terms, _ = args
                else:
                    combine_local(q, *args, self.reply)
        route, index, rows, packet = self.inputs[self.owner]
        self.shared = g.empty(b, 5120)
        shared = self.shared if packet is None else None
        self.y = g.empty(b, 5120)
        combine_local(g, route, index, rows, packet, self.y, terms, shared=shared, owner=True, reply_map=reply_map)
        # The same and the update of the residual streams, as two programs and as one.
        self.gates, self.h = g.empty(b, 32), [g.empty(b, 20480) for _ in range(2)]
        self.x, self.activation = [g.empty(b, 5120) for _ in range(2)], [g.bf16(b, 5120) for _ in range(2)]
        hyper_streams.residual_collapse(g, self.h[0], self.gates, self.y, NORM, self.x[0], self.activation[0])
        hyper_streams.combine_collapse(g, self.h[1], self.gates, route, index, packet, rows, terms, NORM, self.x[1],
                                  self.activation[1], shared=shared, reply_map=reply_map)
        self.words = [g.empty(b, 2560) for _ in range(2)]
        for x, words in zip(self.activation, self.words):
            g.copy(x, words)
        self.order, self.replay = order, None

    def run(self, rows, h, gates):
        for q, (route, index, y, packet) in zip(self.graphs, self.inputs):
            write(route, rows.route)
            write(index, rows.maps[q.rank, HUB])
            write(y, rows.y[q.rank, HUB])
            if packet is not None:
                write(packet, packed(rows.maps[q.rank, LEAF], rows.y[q.rank, LEAF].view('I'),
                                     rows.shared.view('I') if q.rank == self.owner else None))
        write(self.shared, rows.shared if LAYOUT.cards == 1 else np.full_like(rows.shared, np.nan))
        write(self.gates, gates)
        if self.replay is None:
            self.replay = record(self.graphs, self.order)
        for t in self.h:                                # after the first run, which has updated them
            write(t, h)
        self.replay()

    def close(self):
        for g in self.graphs:
            g.close()


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class ExpertSumTests(unittest.TestCase):
    def test_every_split_and_every_fault(self):
        self.check((1, 2, 6, 8, 16, 32), False)

    @unittest.skipUnless(LAYOUT.name == '2x1', 'sharing experts between hubs')
    def test_individual_terms(self):
        self.check((1, 6, 8), True)

    @np.errstate(over='ignore', invalid='ignore')
    def check(self, batches, share):
        rng = np.random.default_rng(1217)
        dev = open_card(self, weight={NORM: rng.standard_normal(5120, 'f')}.__getitem__)
        rows = list(patterns(rng, share))
        for b in batches:
            for layer in LAYERS:
                job, norms, orders = Sum(dev, layer, b, share), 0, 0
                self.addCleanup(job.close)
                for i in range(0, max(2*b, len(rows)), b):
                    with self.subTest(rows=b, layer=layer, at=i):
                        step = Rows(rng, layer, [rows[(i+r) % len(rows)] for r in range(b)], share)
                        job.run(step, rng.standard_normal((b, 20480), 'f'), rng.standard_normal((b, 32), 'f'))
                        np.testing.assert_array_equal(read(job.y), step.total.view('I'))
                        if job.reply is not None:
                            np.testing.assert_array_equal(read(job.reply).reshape(b, -1), step.reply.view('I'))
                        for two, one in job.h, job.x, job.words:
                            np.testing.assert_array_equal(read(one), read(two))
                        norms += np.isfinite(read(job.x[1], 'f')).all(1).sum()
                        orders += (step.in_order.view('I') != step.total.view('I')).any(1).sum()
                # The rows are such that these comparisons can fail.
                self.assertGreater(norms, len(rows)//4)
                self.assertGreater(orders, len(rows)//4)
