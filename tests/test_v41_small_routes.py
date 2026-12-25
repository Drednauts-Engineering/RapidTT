"""What every card has to have before it computes its experts, and what goes back: the rows of the experts' input and their routes on all cards, and
which experts each of them computes, the sum of the other rank's experts on the owner of a layer, the residual streams on the rank with the next layers
(see tests/v41_small.py)."""
from contextlib import closing
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import parallel
from rapidtt.v41.expert_packets import CODE
from tests import v41_small
from tests.kv_formats import bf16

LAYERS = 0, 20
MIRRORS = LAYERS[1:] if LAYOUT.cards > 1 else ()        # layers in which both cards of a host have every third expert
TOP_K, NOBODY = MODEL.moe.top_k, 0xffffffff


def address(layer, expert, card):
    """Where the matrices of an expert would be. Nothing computes them here."""
    first = 64*(1+3*(card+2*(expert+MODEL.moe.experts*layer)))
    return first, first+64, first+128


def home(expert):
    return expert//LAYOUT.expert_shards % LAYOUT.cards


def give_homes(dev):
    """The experts of a rank for dispatch()."""
    bits, bank = CODE[2]*0x50, np.zeros((MODEL.depth, MODEL.moe.experts, 4), np.uintp)
    for layer in LAYERS:
        for e in LAYOUT.experts(dev.rank):
            bank[layer, e] = home(e)+1 | bits, *address(layer, e, home(e))
    dev.expert_set = SimpleNamespace(bits=lambda *_: bits, warm_packet=1920)
    dev.plan, dev.kinds, dev.ram, dev.panel_cache = SimpleNamespace(bank=bank), [(16, 16, 29)]*MODEL.depth, {}, False
    dev.mirror_layers = MIRRORS
    dev.mirror_bank = {(layer, e): address(layer, e, 1-home(e)) for layer in MIRRORS for e in LAYOUT.experts(dev.rank) if e % 3 == 0}


class Routes(v41_small.Programs):
    """Group.begin_layer() from the update of the streams behind the attention on, distribute(), the transfer of finish_layer(), and handoff().
    What computes experts is left out."""
    def append(self, group):
        g, p = group.g, group.peer
        for layer in LAYERS:
            for c in parallel.cards(group):
                c.layer = layer
            group.info, owner = group.routes[layer], LAYOUT.layer_rank(layer)
            prefix = f'blk.{layer}.'
            with patch('rapidtt.v41.expert_shared.append'), patch('rapidtt.v41.weight_prefetch.shared', return_value=None), patch('rapidtt.v41.hyper_order.begin_ffn'):
                if g.rank == owner:
                    from rapidtt.v41 import hyper_streams
                    g.emit_request = True
                    hyper_streams.residual_collapse(g, group.h, group.gates, group.y, prefix+'ffn_norm.weight', group.x, group.activation)
                    g.emit_request = False
                    group._start_ffn(prefix)
                else:
                    group.edges.move(parallel.cards(group), group._inputs())      # as begin_layer() does
                group.distribute(owner)
            for c, x, routes, jobs in zip(parallel.cards(group), (group.activation, group.peer_x), (group.info, group.peer_route), group.jobs):
                for what, tensor in ('x', x), ('routes', routes), ('jobs', jobs), ('map', group.maps[c.card]):
                    self.keep(c, (layer, what, g.rank, c.card), tensor)
            if LAYOUT.ranks > 1:
                if g.rank != owner:                             # rows that both ranks know, in the pages of the wire
                    parallel.copy(g, group.x, group.reply, width=4*MODEL.hidden)
                group.edges.across(g, 1-owner, group.reply, 'reply')
                if g.rank == owner:
                    self.keep(g, (layer, 'reply'), group.reply)
        if LAYOUT.ranks > 1:
            group.handoff()
            self.keep(g, ('h', g.rank), group.h)
            self.keep(g, ('gates', g.rank), group.gates)

    def step(self, rng):
        h, y, x, gates = [rng.standard_normal((self.rows, n), 'f') for n in (MODEL.streams_dim, MODEL.hidden, MODEL.hidden, 32)]
        self.x = bf16(x)
        for group in self.groups:
            for tensor, rows in (group.h, h), (group.y, y), (group.x, self.x), (group.gates, gates):
                v41_small.write(tensor, rows)
        self.run()


@v41_small.all_cards
class RouteTests(unittest.TestCase):
    def check_jobs(self, got, layer, routes):
        """Every expert of a row belongs to a job of one card, which has a home for it."""
        shards = [divmod(s, LAYOUT.cards) for s in range(LAYOUT.shards)]
        maps, jobs = (np.stack([got[layer, what, *card] for card in shards]) for what in ('map', 'jobs'))
        done = maps[:, :, :TOP_K] != NOBODY
        np.testing.assert_array_equal(done.sum(0), 1)
        for shard, (rank, card) in enumerate(shards):
            table = jobs[shard][:jobs[shard][0, 77]]
            self.assertEqual(table[:, 4].sum(), done[shard].sum())
            for row, slot in np.argwhere(done[shard]).tolist():
                e, at = int(routes[row, slot]), maps[shard, row, slot]
                job, = table[(table[:, 3] <= at) & (at < table[:, 3]+table[:, 4])]
                self.assertEqual(LAYOUT.expert_rank(e), rank)
                self.assertEqual(job[37+at-job[3]], row)
                self.assertEqual(tuple(job[:3]), address(layer, e, card))
                if layer not in MIRRORS or e % 3:
                    self.assertEqual(home(e), card)

    def test_all_cards_have_the_same(self):
        shapes = {'ffn_norm': (MODEL.hidden,), 'ffn_gate_inp': (MODEL.moe.experts, MODEL.hidden), 'exp_probs_b.bias': (MODEL.moe.experts,)}
        self.enterContext(patch.dict(v41_small.SHAPES, shapes))
        rng = np.random.default_rng(1217)
        with v41_small.ranks(LAYERS) as engines:
            for e in engines:
                give_homes(e.storage.dev)
            for rows in 6, 1, 4, 8, 12:
                with closing(Routes(engines, rows)) as routes:
                    for time in range(3):
                        routes.step(rng)
                        got = {key: v41_small.read(t) for key, t in routes.kept.items()}
                        with self.subTest(rows=rows, time=time):
                            for layer in LAYERS:
                                owner = LAYOUT.layer_rank(layer)
                                for what in 'x', 'routes':
                                    want = got[layer, what, owner, HUB]
                                    self.assertTrue(want.any())
                                    for key, value in got.items():
                                        if key[:2] == (layer, what):
                                            np.testing.assert_array_equal(value, want, str(key))
                                self.assertGreater(len(np.unique(got[layer, 'routes', owner, HUB][:, :TOP_K])), 5)
                                self.check_jobs(got, layer, got[layer, 'routes', owner, HUB])
                                if LAYOUT.ranks > 1:
                                    # x of the other rank: written by the test, or by its own layer before
                                    self.assertTrue(got[layer, 'reply'].any())
                            if LAYOUT.ranks > 1:
                                for what in 'h', 'gates':
                                    np.testing.assert_array_equal(got[what, 1-LAYOUT.embed_rank], got[what, LAYOUT.embed_rank])


if __name__ == '__main__':
    unittest.main()
