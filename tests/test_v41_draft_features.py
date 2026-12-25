"""What the steps of the target do for the draft model: the features of the tapped layers, and new rows for its windows."""
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import parallel
from rapidtt.v41.bfp import compress
from rapidtt.v41.draft_attention import SEED, seed
from rapidtt.v41.draft_features import capture, finish, project
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.reference_attention import rms, rotary
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.weight_stream import host_u32, pack, place
from tests import v41_draft, v41_small

TAPS, LAYERS, HIDDEN = MODEL.draft.taps, len(MODEL.draft.layers), MODEL.hidden


def _bf16(x):
    u = x.view('I')
    return ((u+0x7fff+((u >> 16) & 1)) & 0xffff0000).view('f')


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.d = v41_draft.build(self)

    def step(self, rows):
        """The draft's graph beside a step of the target."""
        g = self.d.bind(NS(batch=rows, order=[], ctrl=self.d.graphs[HUB].empty(rows, 256)))
        return g, g.empty(rows, MODEL.streams_dim)

    def test_a_step(self):
        d = self.d
        for rows in (1, 5, 8):
            with self.subTest(rows=rows):
                g, h = self.step(rows)
                for layer in TAPS:
                    d.observe(g, layer, h)
                d.project(g)
                d.seed_tail(g)
                names = [name for name, _, _ in v41_draft.programs(g)]
                self.assertEqual(names, ['v41_draft_fold_io']*len(TAPS) + ['v41_weight_stream_io']*len(TAPS) + ['v41_draft_features_io', 'v41_weight_stream_io', 'v41_draft_inputs_io'])
                tensors = [t for _, t, _ in g.ops]
                matrix = [desc.kernels[0].common_runtime_args[0] if name == 'v41_weight_stream_io' else None for name, _, desc in v41_draft.programs(g)]
                parts = []
                for layer, (src, mean), (x, part), address in zip(TAPS, tensors[:3], tensors[3:6], matrix[3:6]):
                    self.assertIs(src, h)
                    self.assertIs(x, mean)
                    self.assertEqual((mean.shape, mean.dtype), ((rows, HIDDEN), g.tt.bfloat16))
                    self.assertEqual(address, d.dev.addresses[f'main.{layer}'])
                    parts.append(part)
                *summed, norm, main = tensors[6]
                self.assertEqual([*map(id, summed)], [*map(id, parts)])
                self.assertIs(norm, d.graphs[HUB].weights['mtp.0.main_norm.weight'])
                x, kv = tensors[7]
                self.assertIs(x, main)
                self.assertEqual((matrix[7], kv.shape), (d.dev.addresses['seed'], (rows, SEED[0])))
                ctrl, source, *rest = tensors[8]
                self.assertIs(ctrl, g.ctrl)
                self.assertIs(source, kv)
                self.assertEqual([*map(id, rest[LAYERS:])], [id(d.graphs[HUB].pages[f'draft.kv.{i}']) for i in range(LAYERS)])
                cores = v41_draft.cores(v41_draft.programs(g)[-1][2].kernels[0])
                self.assertGreaterEqual(len(cores), LAYERS*rows)
                with self.assertRaisesRegex(RuntimeError, 'twice'):
                    d.seed_tail(g)

    def test_more_rows_than_a_tile_of_the_product_has(self):
        g, h = self.step(12)
        for layer in TAPS:
            self.d.observe(g, layer, h)
        self.d.project(g)
        self.d.seed_tail(g)
        names = [name for name, _, _ in v41_draft.programs(g)]
        slices = len([*parallel.slices(12)])
        self.assertEqual(names.count('v41_weight_stream_io'), slices*(len(TAPS)+1))
        self.assertEqual(names.count('v41_draft_features_io'), 1)

    def test_wrong_layers_and_shapes(self):
        a, h = self.step(1)
        b, _ = self.step(1)
        for bad in (lambda: capture(a, TAPS[0]-1, h), lambda: capture(a, TAPS[0], a.bf16(1, MODEL.streams_dim)),
                    lambda: project(a, TAPS[0]), lambda: project(a, TAPS[0]-1), lambda: seed(a, a.empty(1, HIDDEN))):
            with self.assertRaises(ValueError):
                bad()
        self.assertFalse(a.ops)
        for layer in TAPS:
            capture(a, layer, h)
            project(a, layer)
        capture(b, TAPS[0], h)
        project(b, TAPS[0])
        with self.assertRaises(KeyError):       # the parts of another step do not count
            finish(b)


@v41_small.all_cards
@unittest.skipUnless(LAYOUT.shards == 4, 'the leaf projects only on four cards')
class Leaf(unittest.TestCase):
    def test_same_three_parts_and_normalized_sum(self):
        """The three means in the packets of the expert inputs; all bits before and after the transfer back."""
        from rapidtt.v41.draft import Draft

        class Taps(v41_small.Programs):
            def append(self, group):
                g, p, edges = group.g, group.peer, group.edges
                owner = g.rank == LAYOUT.draft_rank
                if owner:
                    group.features, group.tap_leaf, group.draft = g, p, Draft
                for layer in TAPS:
                    g.layer = p.layer = layer
                    if owner:
                        state = rng.standard_normal((g.batch, MODEL.streams_dim), 'f')
                        capture(g, layer, g.const(state))
                    edges.move(parallel.cards(group), group._inputs())
                    if owner:
                        project(p, layer)
                if owner:
                    Draft.project(g)
                    self.keep(g, 'original', finish(g))
                    self.keep(g, 'returned', Draft.return_sum(edges, p, g))

        rng = np.random.default_rng(11)
        with v41_small.ranks([]) as engines:
            dev = engines[LAYOUT.draft_rank].storage.dev
            gamma = rng.standard_normal(HIDDEN, 'f')
            dev.weight = lambda name: gamma
            pins = {}
            for layer in TAPS:
                name = f'main.{layer}'
                pages = v41_small.pages(name, HIDDEN, HIDDEN, 8)
                pins[name], pins[LEAF, name] = dev.pin(HUB, pages), dev.pin(LEAF, pages)
            dev.ptr = pins.__getitem__
            for rows in range(5, 9):
                graph = Taps(engines, rows)
                try:
                    for _ in range(2):   # by program, then from the traces
                        graph.run()
                        g, p = parallel.cards(graph.groups[LAYOUT.draft_rank])
                        for layer in TAPS:
                            key = f'draft.features.part.{layer}'
                            want = v41_small.read(g.locals[key])
                            self.assertTrue(want.any() and np.isfinite(want.view('f')).all())
                            np.testing.assert_array_equal(v41_small.read(p.locals[key]), want)
                        np.testing.assert_array_equal(v41_small.read(graph.kept['returned']), v41_small.read(graph.kept['original']))
                finally:
                    graph.close()


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class DeviceTests(unittest.TestCase):
    def setUp(self):
        import ttnn as tt
        self.tt, self.rng = tt, np.random.default_rng(1017)
        self.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, self.card)

    def pin(self, columns, gains):
        """A matrix with one number in each row, so that the product only picks inputs: BFP8 has these exactly."""
        w = np.zeros((len(columns), HIDDEN), np.uint16)
        w[np.arange(len(columns)), columns] = np.asarray(gains, np.float32).view('u4') >> 16
        return place(self.tt, self.card, compress(pack(Tensor('w', w.shape, 30), w), 8))

    def test_features_and_windows(self):
        """Numbers of the host for every program: the mean in BF16, the sum of three products, two norms and the phases."""
        from rapidtt.v41.executor import controls
        tt, card, rng = self.tt, self.card, self.rng
        shifts, gains, n = (0, 31, 257), (1., -2., .5), MODEL.draft.layers[0].mixer.kv_dim
        pinned = {f'main.{layer}': self.pin((np.arange(HIDDEN)+shift) % HIDDEN, np.full(HIDDEN, gain))
                  for layer, shift, gain in zip(TAPS, shifts, gains)}
        pinned['seed'] = self.pin(1280+np.arange(LAYERS*n), np.ones(LAYERS*n))
        scale = rng.uniform(.25, 1.75, HIDDEN).astype('f')
        gammas = [np.linspace(.5, 1.5+i, n, dtype='f') for i in range(LAYERS)]
        weights = {'mtp.0.main_norm.weight': scale, **{f'mtp.{i}.attn.kv_norm.weight': x for i, x in enumerate(gammas)}}
        dev = NS(tt=tt, cards=[card], ptr=lambda name: pinned[name].buffer_address(), weight=weights.__getitem__,
                 expert_mailboxes=[self.mailbox()])
        storage = Storage(dev, 1, 1)
        self.addCleanup(storage.close)
        for rows in (1, 5, 8, 16):
            with self.subTest(rows=rows):
                g = Graph(storage, HUB, rows, [])
                self.addCleanup(g.close)
                positions = range(144, 144+rows)            # past the end of a window with 160 rows
                g.ctrl = g.const(controls(positions, [0]*rows, LONG_CONTEXT))
                total = np.zeros((rows, HIDDEN), 'f')
                parts = []
                for layer, shift, gain in zip(TAPS, shifts, gains):
                    h = rng.standard_normal((rows, 4, HIDDEN), dtype='f')
                    # Exact BF16 ties and near ties that would change if rounded before the mean.
                    h[0, :, :4] = 1
                    h[0, 0, :4] = [1+2**-6, 1+3*2**-6, 1+2**-6+2**-11, 1+3*2**-6-2**-11]
                    h[0, :, 4:8] = -h[0, :, :4]
                    capture(g, layer, g.const(h.reshape(rows, -1)))
                    project(g, layer)
                    part = _bf16(h.mean(axis=1))[:, (np.arange(HIDDEN)+shift) % HIDDEN]*np.float32(gain)
                    parts.append((g.locals[f'draft.features.part.{layer}'], part))
                    total += part
                main = finish(g)
                seed(g, main)
                history = rng.standard_normal((LAYERS, 160, n), dtype='f')
                windows = [g.pages[f'draft.kv.{i}'] for i in range(LAYERS)]
                for window, old in zip(windows, history):
                    tt.copy_host_to_device_tensor(host_u32(tt, old.view('I')), window)
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                for actual, part in parts:
                    np.testing.assert_array_equal(actual.cpu().to_numpy().view('f'), part)
                x = tt.to_dtype(main.cpu(), tt.float32).to_numpy()
                np.testing.assert_allclose(x, rms(total.astype('d'), scale), rtol=5e-3, atol=2e-5)
                for i, (window, want) in enumerate(zip(windows, history)):
                    for pos, key in zip(positions, rms(x[:, 1280+i*n:1280+(i+1)*n], gammas[i])):
                        want[pos % 160] = rotary(key, pos, False)
                    np.testing.assert_allclose(window.cpu().to_numpy().view('f'), want, atol=1e-6, rtol=1e-5)

    def mailbox(self):
        from rapidtt.v41.weight_stream import allocate_expert_mailbox
        return allocate_expert_mailbox(self.tt, self.card)


if __name__ == '__main__':
    unittest.main()
