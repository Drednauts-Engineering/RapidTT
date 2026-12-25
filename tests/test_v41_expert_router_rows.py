"""The router chooses the same experts for a row whatever other rows a step has: with seven and eight of them on two cores more (rapidtt/v41/fpu_products.py).

    tools/sim 1 -m unittest tests.test_v41_expert_router_rows
"""
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import kv_plan, expert_router, hyper_streams, parallel, l1_slab
from rapidtt.v41.graph import Graph, Storage
from tests import on_cards, v41_small

ROUTER, BIAS, NORM = 'blk.0.ffn_gate_inp.weight', 'blk.0.exp_probs_b.bias', 'blk.0.ffn_norm.weight'


class Rows(unittest.TestCase):
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        rng = np.random.default_rng(25)
        numbers = lambda *shape: rng.standard_normal(shape, 'f')                                   # noqa: E731
        weights = {ROUTER: numbers(MODEL.moe.experts, MODEL.hidden)*.05, BIAS: numbers(1, MODEL.moe.experts)*.1, NORM: numbers(MODEL.hidden)*.1+1}
        dev = NS(tt=self.cards.tt, cards=[self.cards.mesh]*2, weight=weights.__getitem__)
        self.storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)
        l1_slab.slab(Graph(self.storage, HUB, 6, []))
        on_cards.soil(self.cards)

    def test_all(self):
        """The residual, the input of the experts and the router, as the owner's hub has them: five to eight rows against four at a time."""
        rng, want = np.random.default_rng(1), {}
        streams, gates, branch = rng.standard_normal((8, MODEL.streams_dim), 'f'), rng.standard_normal((8, 32), 'f')*.5, rng.standard_normal((8, MODEL.hidden), 'f')
        for first, rows in (0, 4), (4, 4), (0, 5), (0, 6), (0, 7), (0, 8):
            g = Graph(self.storage, HUB, rows, [])
            self.addCleanup(g.close)
            g.layer, g.router_sends, g.emit_request, g.target = 0, True, True, True
            h, c, y, x, info = (g.empty(rows, n) for n in (MODEL.streams_dim, 32, MODEL.hidden, MODEL.hidden, 32))
            g.micro_request = g.empty(parallel.wire_pages(rows, 2*MODEL.hidden), 512)
            hyper_streams.residual_collapse(g, h, c, y, NORM, x, g.bf16(rows, MODEL.hidden))
            expert_router.route(g, x, info, 'sends')
            self.assertEqual(dict(g.ops[2][2].kernels[0].defines).get('VEC_TAILS'), '8' if rows > 6 else None)
            for tensor, data in (h, streams), (c, gates), (y, branch):
                v41_small.write(tensor, data[first:first+rows])
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            routes = v41_small.read(info)
            self.assertTrue((routes[:, 12] == 0).all() and (np.diff(routes[:, :6].astype(int)) > 0).all() and (routes[:, :6] < MODEL.moe.experts).all())
            for i, row in enumerate(routes):
                with self.subTest(rows=rows, row=first+i):
                    np.testing.assert_array_equal(row, want.setdefault(first+i, row.copy()))

    @unittest.skipUnless(LAYOUT.shards == 4, 'the packets of two ranks and two cards')
    def test_retained(self):
        """The two norms with a second task on some cores: the same words as with DRAM inputs."""
        from rapidtt.v41 import l1_gammas
        from tests.test_v41_expert_fold import example, packed
        from tools.measure.programs import Listener

        rng, tt = np.random.default_rng(34), self.cards.tt
        for b in (7, 8):
            g = Graph(self.storage, HUB, b, [])
            self.addCleanup(g.close)
            # As on the owner, each 320-word slice of gamma comes from one worker.
            bank = np.zeros((110, 320), 'f')
            bank[:16] = g.dev.weight(NORM).reshape(16, 320)
            g.weights['gammas.bank'] = l1_gammas.upload(g, bank.view('I'))
            g.weights['gammas.codes'] = {NORM: g.weights['gammas.bank'].buffer_address()}
            h, gates, y = (g.const(rng.standard_normal((b, n), 'f')) for n in (20480, 32, 5120))
            g.micro_request = g.empty(5*b, 512)
            (routes, a, c, *_), _ = example(b, 0, 0)
            local, leaf, shared, reply = (rng.standard_normal((n, 5120), 'f') for n in (6*b, 6*b, b, b))
            inputs = [g.const(x) for x in (routes, a, packed(c, leaf.view('I'), shared.view('I')), local, reply.reshape(-1, 512))]
            for ffn in (False, True):
                streams = rng.standard_normal((b, 20480), 'f')
                for retained in (False, True):
                    g.target, g.router_sends, g.emit_request = retained, ffn, ffn
                    x, act = g.empty(b, 5120), g.bf16(b, 5120)
                    if ffn:
                        hyper_streams.residual_collapse(g, h, gates, y, NORM, x, act)
                    else:
                        hyper_streams.combine_collapse(g, h, gates, *inputs, NORM, x, act)
                    for _, _, desc in g.ops:
                        self.assertEqual(dict(desc.kernels[0].defines).get('TURBO_STATE'), '2' if retained else None)
                    replay = v41_small.record([g], g.order)
                    v41_small.write(h, streams)
                    if retained and b == 8 and 'RAPIDTT_SIMULATED' not in os.environ:
                        with Listener(self.cards) as heard:
                            replay()
                        (steps,), _ = heard.rows()
                        print('FFN' if ffn else 'Attention', 'mix and norm, cycles and us:',
                              [(int(t-s), round((t-s)/1350, 3)) for _, s, t in steps], flush=True)
                    else:
                        replay()
                    got = [v41_small.read(h), v41_small.read(g.micro_request if ffn else x), tt.to_dtype(act.cpu(), tt.float32).to_numpy().view('I'),
                           v41_small.read(g.weights['slab.l1'])[:20, :l1_slab.INPUT//4]]
                    if not retained:
                        want = [v.copy() for v in got]
                    else:
                        for new, old in zip(got, want, strict=True):
                            np.testing.assert_array_equal(new, old)
                    g.close()
                    g.order.clear()


if __name__ == '__main__':
    unittest.main()
