"""Whether what somebody gets depends on who else is there: every part gives the rows of a sequence to the last bit alike, alone and beside others,
in steps of any width: tools/sim 1 -m unittest tests.test_nn_same

A difference in the last bits goes on into the logits, and where two words are nearly as likely as each other the answer becomes another one.
Parts that are not alike yet only say so: they are in LATER, with the reason."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn.rows import NONE, Rows, Run, everywhere
from tests import test_nn_delta, test_nn_gated, test_nn_lookup, test_nn_moe
from tests.on_cards import cards, soil

LATER = {'glimmer attention': 'the positions are divided among as many cores as the number of sequences leaves for each',
         'rows of the linear attention': 'those of a step are solved for each other before the state is there. How many drafts somebody has in a step '
                                         'depends on who else is there'}
CARDS = bool(os.environ.get('RAPIDTT_TTNN'))


def compare(test, part, name, got):
    """got: {who is there: the same rows}. All are compared with the first one."""
    base, *others = got
    for case in others:
        a, b = got[base], got[case]
        off, size = a != b, np.sqrt(np.mean(np.square(a, dtype=float)))
        print(f'{name}, {case} against {base}: {off.sum()} of {off.size} numbers differ, by {np.abs(a-b).max()/size:.1e} of their size at most, in '
              f'{off.reshape(len(a), -1).any(1).sum()} of {len(a)} rows', flush=True)
        if part not in LATER:
            test.assertFalse(off.any(), name)


@unittest.skipUnless(CARDS, 'cards')
class Experts(test_nn_moe.Cards):
    def test_experts(self):
        from rapidtt.nn.moe import Experts
        for s, seeds in (test_nn_moe.MANY, 4), (test_nn_moe.MISTRAL, 6):
            weights, _ = self.weights(s)
            experts, got = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None), {}
            for _ in range(seeds):
                z = test_nn_moe.bf16(self.rng.standard_normal((32, s.io), 'f'))
                ids = np.stack([self.rng.permutation(s.experts)[:s.chosen] for _ in range(32)])
                weight, shared, eights = self.rng.random((32, s.chosen), 'f')+.1, self.rng.random(32, 'f'), np.arange(32).reshape(4, 8)
                for case, most, orders in (('8 together', 8, eights), ('8 in another order', 8, eights[:, ::-1]), ('32 together', 32, [np.arange(32)]),
                                           ('32 in another order', 32, [self.rng.permutation(32)])):
                    out = np.zeros((32, s.io), 'f')
                    for order in orders:
                        rows = Rows(self.cards, most)
                        rows.send([Run(i % 8, 100*i+7, [1]) for i in range(len(order))])
                        y = experts.step(self.put(z[order]), self.table(s, experts, most, ids[order], weight[order], shared[order]), rows)
                        out[order] = sum(self.read(y))
                    got.setdefault(case, []).append(out)
            compare(self, 'experts', f'experts, {s.activation}', {case: np.concatenate(a) for case, a in got.items()})

    def test_router(self):
        from rapidtt.nn.moe import Experts, Router
        for s in test_nn_moe.QWEN, test_nn_moe.replace(test_nn_moe.MISTRAL, experts=64):
            weights, _ = self.weights(s)
            router, got = Router(self.cards, weights, 'layers.0.moe', s), {}
            experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None)
            x, eights = test_nn_moe.bf16(self.rng.standard_normal((32, s.hidden), 'f')), np.arange(32).reshape(4, 8)
            for case, most, orders in (('8 together', 8, eights), ('alone', 1, np.arange(32)[:, None]), ('32 in another order', 32, [self.rng.permutation(32)])):
                out = np.zeros((32, s.experts+1), 'f')
                for order in orders:
                    rows = Rows(self.cards, most)
                    rows.send([Run(i % 8, 100*i+7, [1]) for i in range(len(order))])
                    line = np.zeros((rows.tile, s.hidden), 'f')
                    line[:len(order)] = x[order]
                    table = self.read(router.step(self.put(line), rows, experts))[0][0]
                    entries = table[4:4+int(table[0])*(4+most)].reshape(-1, 4+most)
                    for r, row in enumerate(order):
                        out[row, entries[:, 1]] = entries[:, 4+r].copy().view('<f4')
                got[case] = out
            compare(self, 'router', f'router, {s.score}', got)


@unittest.skipUnless(CARDS, 'cards')
class Linear(test_nn_delta.OnCards):
    def test_recurrence(self):
        for name, s in self.shapes().items():
            rng, got = np.random.default_rng(3), {}
            net, bf16 = self.net(s, test_nn_delta.matrices(s, rng)), test_nn_delta.bf16
            programs, width = {n: test_nn_delta.Program(self, net, n) for n in (8, 32)}, s.channels+s.out+s.values*(1+s.updates)
            for slot in range(8):
                programs[32].run([Run(slot, 0, [0]*30)], bf16(rng.standard_normal((30, width), 'f')))
            for _ in range(2):
                p, pairs = bf16(rng.standard_normal((8, 4, width), 'f')), [(i, i+1) for i in range(0, 8, 2)]
                for case, most, steps in (('two sequences', 8, pairs), ('one alone', 8, [(i,) for i in range(8)]), ('two in the other order', 8, [i[::-1] for i in pairs]),
                                          ('eight', 32, [tuple(rng.permutation(8).tolist())])):
                    out = np.zeros((8, 4, s.out), 'f')
                    for some in steps:
                        out[list(some)] = programs[most].run([Run(i, 30, [0]*4) for i in some], np.concatenate([p[i] for i in some])).reshape(len(some), 4, -1)[..., :s.out]
                    got.setdefault(case, []).append(out.reshape(32, -1))
            compare(self, 'linear attention', f'linear attention, {name}', {case: np.concatenate(a) for case, a in got.items()})
            rows, got = bf16(rng.standard_normal((40, width), 'f')), {}
            for case, parts in ('one by one', (1,)*10), ('five at once', (5, 5)), ('ten at once', (10,)):
                out = [programs[32].run([Run(0, 0, [0]*30)], rows[:30])]
                for at, n in zip(30+np.cumsum((0, *parts)), parts):
                    out.append(programs[8 if n <= 8 else 32].run([Run(0, int(at), [0]*n)], rows[at:at+n]))
                got[case] = np.concatenate(out[1:])[:, :s.out]
            compare(self, 'rows of the linear attention', f'rows of the linear attention, {name}', got)
            for p in programs.values():
                p.close()


@unittest.skipUnless(CARDS, 'cards')
class Sparse(unittest.TestCase):
    def test_attention(self):
        from tests.qwen4_plain import read
        c = cards()
        self.addCleanup(c.close)
        soil(c)
        lengths = [1500, 900, 2044, 100, 700, 1996, 1024, 52]
        for name, shape, apart in (('qwen4', test_nn_lookup.QWEN4, False), ('qwen4 apart', test_nn_lookup.QWEN4, True),
                                   ('mistral5', test_nn_lookup.NANO, False)):
            net, got = test_nn_lookup.Sparse(c, shape, [[i] for i in range(8)], apart=apart), {}
            net.fill(lengths)
            for _ in range(2):
                x = test_nn_moe.bf16(net.rng.standard_normal((8, net.hidden)).astype('f'))
                for case, most, steps in (('alone', 8, [(i,) for i in range(8)]), ('two sequences', 8, [(i, i+1) for i in range(0, 8, 2)]),
                                          ('eight', 8, [tuple(range(8))]), ('eight in a step of 32', 32, [tuple(net.rng.permutation(8).tolist())])):
                    out = np.zeros((8, shape.heads*shape.dim), 'f')
                    for some in steps:
                        inputs = net.of(most)
                        net.give(inputs, [(i, lengths[i], 1) for i in some], x[list(some)])
                        y, _ = net.compute(inputs)
                        out[list(some)] = np.concatenate(read(c, y), -1)[:len(some), :shape.heads*shape.dim]
                    got.setdefault(case, []).append(out)
            compare(self, f'{name} attention', f'attention, {name}', {case: np.concatenate(a) for case, a in got.items()})

    def test_rows(self):
        """Five rows of somebody at once, as with a draft, and one by one, around the places where the parts of a list get longer or the index begins to
        choose."""
        from tests.qwen4_plain import read
        c = cards()
        self.addCleanup(c.close)
        soil(c)
        starts = [3, 61, 510, 1021, 1500, 2044, 2600, 4090]
        for name, shape in ('qwen4', test_nn_lookup.QWEN4), ('mistral5', test_nn_lookup.NANO):
            net, got = test_nn_lookup.Sparse(c, shape, [[2*i, 2*i+1] for i in range(8)]), {}
            x = test_nn_moe.bf16(net.rng.standard_normal((40, net.hidden)).astype('f')).reshape(8, 5, -1)
            net.fill(starts)
            for case, most, steps in (('one by one', 8, [[(i, start+k, 1, k)] for i, start in enumerate(starts) for k in range(5)]),
                                      ('five at once', 8, [[(i, start, 5, 0)] for i, start in enumerate(starts)]),
                                      ('five and others', 32, [[(i, starts[i], 5, 0) for i in some] for some in ((6, 0, 3, 1, 5, 2), (4, 7, 0, 6))])):
                out = np.zeros((8, 5, shape.heads*shape.dim), 'f')
                for some in steps:
                    inputs = net.of(most)
                    net.give(inputs, [run[:3] for run in some], np.concatenate([x[i, k:k+n] for i, _, n, k in some]))
                    y, at = np.concatenate(read(c, net.compute(inputs)[0]), -1), 0
                    for i, _, n, k in some:
                        out[i, k:k+n], at = y[at:at+n, :shape.heads*shape.dim], at+n
                got[case] = out.reshape(40, -1)
            compare(self, f'{name} attention', f'attention of five rows, {name}', got)


@unittest.skipUnless(CARDS, 'cards')
class Gated(test_nn_gated.Step):
    test_small = test_qwen4 = test_ring = test_times = test_marks = None

    def test_streams(self):
        """Three reads of the residual streams of Qwen4, and what these have at the end."""
        from rapidtt.nn.gated import GatedStreams
        from rapidtt.nn.weights import Weights, Writer
        rng, form, hidden, rank = np.random.default_rng(0), dict(norm='fp32', inject='bf16'), 2048, 256
        with tempfile.TemporaryDirectory() as folder:
            out = Writer(Path(folder)/'set', {})
            for i in range(3):
                for name, a in test_nn_gated.matrices(rng, hidden, rank, i < 2).items():
                    out.add(f'{i}.{name}', a, form.get(name, 'bfp8'))
            out.close()
            weights, net = Weights(Path(folder)/'set'), GatedStreams(self.cards, hidden, rank)
            reads = [net.read(weights, str(i)) for i in range(3)]
        ys = test_nn_gated.bf16(rng.standard_normal((3, 32, hidden), 'f')*np.exp(rng.standard_normal((3, 32, 1), 'f')))
        eights, got = np.arange(32).reshape(4, 8), {}
        for case, orders in (('8 together', eights), ('8 with others', rng.permutation(32).reshape(4, 8)), ('32 together', [np.arange(32)]),
                             ('32 in another order', [rng.permutation(32)])):
            made = np.zeros((32, 7, hidden), 'f')
            for order in orders:
                s, x = net.begin(self.put(ys[0][order]), reads[0])
                made[order, 0] = self.get(x)
                for i in 1, 2:
                    made[order, i] = self.get(net.pass_on(s, self.put(ys[i][order]), reads[i]))
                made[order, 3:] = self.get(s).reshape(5, len(order), hidden)[:4].swapaxes(0, 1)
            got[case] = made
        compare(self, 'gated', 'what the parts read', {case: a[:, :3] for case, a in got.items()})
        compare(self, 'gated', 'the streams', {case: a[:, 3:] for case, a in got.items()})


class Lines:
    """The parts of a net, one after the other. In the first step it keeps what each has given for some rows. In the others it compares that, and
    then puts the first ones there: so every part gets the same inputs, and a difference is its own."""
    def __init__(self, cards):
        self.cards, self.first, self.seen, self.rows, self.at = cards, {}, {}, None, 0

    def step(self, case, rows):
        """rows: where the rows are in this step."""
        self.case, self.rows, self.at = case, rows, 0

    def part(self, name, f):
        def watched(*args, **options):
            y = f(*args, **options)
            for line in y if isinstance(y, (tuple, list)) else (y,):
                self.look(name, line)
            return y
        return watched

    def look(self, name, line):
        key, self.at = (name, self.at), self.at+1
        c, tt = self.cards, self.cards.tt

        def now():                                              # a line is in BF16 or in BFP8: both fit FP32. The host converts them
            host = tt.to_dtype(line.cpu(), tt.float32).to(tt.ROW_MAJOR_LAYOUT).host_buffer()
            return [np.asarray(host.get_shard(tt.MeshCoordinate(*divmod(i, c.shape[1]))).__array__()).view('<f4').reshape(line.shape[-2], line.shape[-1]).copy()
                    for i in range(c.first, c.first+c.per_host)]
        parts = now()
        mine = np.stack([a[self.rows] for a in parts], 1)
        if key not in self.first:
            self.first[key] = mine
        self.seen.setdefault(name, {}).setdefault(self.case, []).append(mine.reshape(len(mine), -1))
        for i, a in enumerate(parts):
            a[self.rows] = self.first[key][:, i]
        tile = tt.Tile((parts[0].shape[0], 32))
        given = [tt.Tensor(np.ascontiguousarray(a)[None, None], line.dtype, layout=tt.TILE_LAYOUT, tile=tile) for a in parts]
        c.tt.copy_host_to_device_tensor(tt.from_host_shards([given[(i-c.first) % c.per_host] for i in range(c.n)], tt.MeshShape(*c.shape)), line)
        np.testing.assert_array_equal(now(), parts, f'{name}: what the next part gets')


@unittest.skipUnless(CARDS, 'cards')
class Glimmer(unittest.TestCase):
    def test_parts(self):
        from rapidtt.nets.glimmer import Glimmer
        from rapidtt.nn.engine import State
        from rapidtt.nn.weights import Weights
        from tests import nn_glimmer as ours
        m, c, slots = ours.small(), cards(), 8
        self.addCleanup(c.close)
        soil(c)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        ours.write(folder, ours.weights(m))
        state = State(c, slots, slots, 4096)
        pages = np.full((slots, state.table.shape[-1]//slots), NONE, '<u4')
        pages[:, 0] = np.arange(slots)
        everywhere(c, pages.ravel(), state.table)
        net = type('Small', (Glimmer,), dict(model=m, vocab=m.vocab, context=m.context))(c, Weights(folder), state)
        rows, rng = {n: Rows(c, n) for n in (8, 32)}, np.random.default_rng(1)
        lengths = 2045, 900, 40, 1500, 3000, 64, 1023, 350
        for plane in state.planes.values():                         # any keys and values: a step of 2,000 rows takes too long here
            c.tt.copy(c.put(rng.standard_normal(tuple(plane.shape), 'f'), c.tt.bfloat8_b), plane.tensor)

        def step(most, runs):
            runs = [Run(slot, start, tokens) for slot, start, tokens in runs]
            net.send(rows[most], runs)
            return net.head.step(net.step(rows[most]))
        watch, line = Lines(c), net.residual
        net.embed.step, line.begin, line.add = watch.part('embedding', net.embed.step), watch.part('residual', line.begin), watch.part('residual', line.add)
        net.head.step = watch.part('head', net.head.step)
        for layer in net.layers:
            layer.mixer.step = watch.part('glimmer attention', layer.mixer.step)
            for matrix in layer.project, layer.out, layer.up, layer.down:
                matrix.step = watch.part('matrix', matrix.step)
        mine, *others = [(slot, n, rng.integers(0, m.vocab, 3).tolist()) for slot, n in enumerate(lengths)]
        for case, most, before, behind in (('alone', 8, [], []), ('two sequences', 8, others[:1], []), ('alone in a step of 32', 32, [], []),
                                           ('eight', 32, others[:3], others[3:])):
            watch.step(case, slice(3*len(before), 3*len(before)+3))
            step(most, [*before, mine, *behind])
        for name, got in watch.seen.items():
            compare(self, name, name, {case: np.concatenate(a, 1) for case, a in got.items()})


if __name__ == '__main__':
    unittest.main()
