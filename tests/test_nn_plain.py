"""The stand-ins for the parts of rapidtt/nn (nn_plain.py), each by itself: tools/sim 1 -m unittest tests.test_nn_plain

Mistral 5: what the reference gave the same part of the small models, which tests/reference/mistral5_toy.py makes with PyTorch. Qwen4: random
matrices and tests/qwen4_reference.py."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn import delta, lookup, moe
from rapidtt.nn.rows import Rows
from rapidtt.nn.weights import Weights, Writer
from tests import nn_plain as plain, qwen4_reference as qwen4
from tests.mistral5_toy import Toy, off, steps
from tests.on_cards import cards


def check_choice(test, toy, block, z, chosen, near=.02):
    """The experts that a router chose for the rows z, which it has read, have the best scores, or nearly: rounding decides between two that are
    closer than `near`. Their weights are right for them."""
    part, name = toy.model.layers[block].ffn, f'layers.{block}.mlp'
    logits = z @ toy.weights.values(name+'.router')
    score = qwen4.sigmoid(logits)
    key = (score if part.bias == 'score' else logits)+toy.weights.values(name+'.bias')
    ids = np.sort(chosen.ids, 1)
    weights = np.take_along_axis(chosen.weights, np.argsort(chosen.ids, 1), 1)
    test.assertTrue((np.diff(ids) > 0).all(), 'an expert is chosen twice')
    test.assertTrue((np.take_along_axis(key, ids, 1).min(1) > np.sort(key, 1)[:, -part.top_k]-near).all())
    want = np.take_along_axis(score, ids, 1)
    np.testing.assert_allclose(weights, want/want.sum(1, keepdims=True)*part.scale, atol=near*part.scale/part.top_k)


class Parts(unittest.TestCase):
    def setUp(self):
        self.mesh = plain.whole(cards())
        self.addCleanup(self.mesh.close)
        self.rows, self.rng = {most: Rows(self.mesh, most) for most in (1, 8, 16, 32)}, np.random.default_rng(0)

    def lines(self, rows, at, *inputs):
        """Rows `at` of the inputs [rows of all texts, columns] as lines. Those that will be taken back are noise, like the ones that are not there."""
        for a in inputs:
            x = self.rng.standard_normal((rows.tile, a.shape[1]), 'f')
            x[:len(at)][at >= 0] = a[at[at >= 0]]
            yield plain.line_of(self.mesh, np.repeat(x[None], self.mesh.per_host, 0))

    def follow(self, f, ends, want, *inputs, limit=.006, summed=True):
        """What f(*lines, rows, at) gives in the steps of mistral5_toy.py is `want` [rows of all texts, columns]. at: which its rows are."""
        for i, (most, runs, at) in enumerate(steps(ends)):
            rows = self.rows[most]
            rows.send(runs)
            y = f(*self.lines(rows, at, *inputs), rows, at)
            y = plain.read(self.mesh, self.mesh.sum(y, rows) if summed else y)[0, 0, :len(at)]
            error, worst = off(y[at >= 0], want[at[at >= 0]])
            with self.subTest(step=i, rows=most):
                self.assertLess(error, limit)

    def check(self, name):
        toy, mesh, graph = Toy(name), self.mesh, plain.graph(self)
        a, m, ends = toy.answers, toy.model, toy.answers['ends'].tolist()
        for i, layer in enumerate(m.layers):
            part = graph.mixer(mesh, toy.weights, f'layers.{i}.mixer', layer.mixer, m.hidden, m.norm_eps, None, graph.Mistral5.between, False)
            sparse = isinstance(part, plain.Lookup)

            def step(x, rows, at):
                y = part.step(x, rows)
                for row, see in part.seen.items() if sparse else ():        # rounding can decide which position is the last one
                    if at[row] >= 0:
                        self.assertLess(len(set(see)-set(np.flatnonzero(a[f'{i}.picked'][at[row]]))), 3)
                return y
            with self.subTest(name, block=i, part=type(part).__name__):
                self.follow(step, ends, a[f'{i}.mixer'], a[f'{i}.x'], limit=.05 if sparse else .006)
        # The experts of the last block, and what goes into them
        chosen = graph.Chosen(mesh, toy.weights, f'layers.{i}.mlp', layer.ffn, m.hidden, m.norm_eps, graph.Mistral5.between)
        chosen.load()
        for most, runs, at in toy.steps():
            self.rows[most].send(runs)
            z, = self.lines(self.rows[most], at, a[f'{i}.z'])
            got = chosen.router.step(z, self.rows[most], chosen.experts)
            check_choice(self, toy, i, toy.answers[f'{i}.z'][at[at >= 0]], plain.Chosen(*(t[at >= 0] for t in got[:2])))

        def experts(z, rows, at):
            return chosen.experts.step(z, plain.Chosen(a[f'{i}.route_ids'][at], a[f'{i}.route_share'][at]), rows)
        with self.subTest(name, part='Experts'):
            self.follow(experts, ends, a[f'{i}.experts'], a[f'{i}.latent'])
        with self.subTest(name, part='into'):
            self.follow(lambda z, *_: chosen.into.step(z), ends, a[f'{i}.latent'], a[f'{i}.z'], summed=False)

    def test_mistral5_nano(self):
        self.check('nano')

    def test_mistral5_flash(self):
        self.check('flash')

    def test_qwen4(self):
        hidden, ends, mesh = 512, [100, 170, 215], self.mesh
        x, folder = self.rng.standard_normal((ends[-1], hidden), 'f'), Path(self.enterContext(tempfile.TemporaryDirectory()))
        texts = np.split(np.arange(ends[-1]), ends[:-1])
        writer = Writer(folder/'set', {})

        def matrix(name, inputs, outputs, gain=1., format='bfp8'):
            writer.add(name, gain/inputs**.5*self.rng.standard_normal((inputs, outputs), 'f'), format)

        def scale(name, *shape, middle=1.):
            writer.add(name, middle+.1*self.rng.standard_normal(shape, 'f'), 'bf16')
        s = delta.Shape(hidden, heads=4, fans=2, key=64, value=64)
        for name, n in dict(q=s.q, k=s.k, v=s.v, z=s.out).items():
            matrix('d.'+name, hidden, n, 2)
        matrix('d.a', hidden, s.values, format='bf16'), matrix('d.b', hidden, s.values, format='bf16'), matrix('d.out', s.out, hidden)
        writer.add('d.taps', .5*self.rng.standard_normal((4, s.channels), 'f'), 'bf16')
        writer.add('d.decay', np.stack([self.rng.standard_normal(s.values, 'f'), self.rng.standard_normal(s.values, 'f')-3]), 'fp32')
        scale('d.norm', 1, s.out)
        p = lookup.Shape(hidden, heads=8, kv=2, dim=64, index_heads=4, index_dim=32, every=4, budget=64, gate=True, norm=True, rope=16)
        matrix('l.q', hidden, 2*p.heads*p.dim), matrix('l.kv', hidden, 2*p.kv*p.dim), matrix('l.out', p.heads*p.dim, hidden)
        matrix('l.iq', hidden, p.index_heads*p.index_dim, format='bf16'), matrix('l.ik', hidden, p.index_dim, format='bf16')
        for name, n in dict(q_norm=p.dim, k_norm=p.dim, iq_norm=p.index_dim, ik_norm=p.index_dim).items():
            scale('l.'+name, 1, n)
        m = moe.Shape(hidden, experts=32, chosen=8, inner=128)
        matrix('m.router', hidden, m.experts+1, 2, 'bf16'), matrix('m.up', m.experts*hidden, 2*m.inner, 60), matrix('m.down', m.experts*m.inner, hidden, 6)
        matrix('m.shared.up', hidden, 2*m.inner, 2), matrix('m.shared.down', m.inner, hidden)
        writer.close()
        weights = Weights(folder/'set')
        w = {name: weights.values(name) for name in weights.tensors}

        def each(f):
            return np.concatenate([f(x[text]) for text in texts]).astype('f')
        mine = {k[2:]: v for k, v in w.items() if k.startswith('d.')}
        mine['in'], mine['norm'] = np.concatenate([mine[k] for k in 'qkvzab'], 1), mine['norm'][0]
        with self.subTest('Qwen4', part='Delta'):
            part = plain.Delta(mesh, weights, 'd', s, None)
            self.follow(lambda x, rows, at: part.step(x, rows), ends, each(lambda x: qwen4.delta(s, x, mine, qwen4.fresh_delta(s, 'f'))), x)
        mine = {k[2:]: v[0] if k.endswith('norm') else v for k, v in w.items() if k.startswith('l.')}
        with self.subTest('Qwen4', part='Lookup'):
            if not hasattr(qwen4, 'layer_norm'):
                self.skipTest('this reference has the keys and values of the heads in another order')
            part = plain.Lookup(mesh, weights, 'l', p, None)
            self.follow(lambda x, rows, at: part.step(x, rows), ends, each(lambda x: qwen4.lookup(p, x, mine, qwen4.fresh_lookup(p, 'f'))[0]), x, limit=.05)
        router, experts = plain.Router(mesh, weights, 'm', m), plain.Experts(mesh, weights, 'm', m, shared='m.shared')
        mine = dict(router=w['m.router'][:, :-1], shared_gate=w['m.router'][:, -1:], shared_up=w['m.shared.up'], shared_down=w['m.shared.down'],
                    up=w['m.up'].reshape(m.experts, hidden, -1), down=w['m.down'].reshape(m.experts, m.inner, hidden))
        with self.subTest('Qwen4', part='Router, Experts'):
            self.follow(lambda x, rows, at: experts.step(x, router.step(x, rows, experts), rows), ends, each(lambda x: qwen4.mixture(m, x, mine)), x, limit=.05)


if __name__ == '__main__':
    unittest.main()
