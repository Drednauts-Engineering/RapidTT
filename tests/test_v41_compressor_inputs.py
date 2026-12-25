import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.spec import HUB, MODEL
from rapidtt.v41 import hyper_streams, kv_plan, l1_slab
from rapidtt.v41.compressor_inputs import linear, linear2
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import LINEAR, tile_rows
from tests import on_cards, test_v41_weight_stream, v41_small


KV, GATE = NAMES = tuple(f'blk.2.attn_compressor_{s}.weight' for s in ('kv', 'gate'))


class Plan(Graph):
    def alloc(self, rows, width, dtype):
        t = SimpleNamespace(shape=(rows, width), dtype=dtype)
        t.buffer_address = lambda: id(t) & 0xffffffff
        t.buffer_page_size = lambda: width*(2 if dtype == self.tt.bfloat16 else 4)
        return t

    def const(self, data):
        t = self.empty(*data.shape)
        t.words = data
        return t


def device(tt, card, kind=0):
    """Matrices that pick one input for each output: 0..511 for the value, 512..1023 for the gate."""
    tensors = {name: SimpleNamespace(kind=kind, shape=(512, 5120)) for name in NAMES}
    return SimpleNamespace(tt=tt, cards=[card], store=SimpleNamespace(tensors=tensors),
                           weight=lambda name: np.eye(512, 5120, 512*(name == GATE), dtype='f'))


class LinearPlanTests(unittest.TestCase):
    def setUp(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        self.dev = device(tt, card)
        self.storage = Storage(self.dev, 0, 1)

    def graph(self, batch, packed=True):
        g = Plan(self.storage, 0, batch, [])
        g.layer = 2
        if packed:                  # as after the first graph of a card
            for name in NAMES:
                g.weights.setdefault(('dsa_linear', name), g.empty(16*21, 4096))
        return g

    def check_stream(self, g, x, dst, pointers, stripes):
        _, (activation, meta, out), desc = g.ops[-1]
        self.assertIs(activation, x)
        self.assertIs(out, dst)
        reader, _, compute = desc.kernels
        defines = dict(reader.defines)
        self.assertEqual(reader.compile_time_args[:4], [0, 20, LINEAR, 1])
        self.assertEqual((defines['RAPIDTT_WEIGHT_PAGE'], defines['RAPIDTT_STRIPES']), ('16384', str(stripes)))
        self.assertEqual(defines['RAPIDTT_COMPRESS_STREAM'], '1')
        self.assertTrue(compute.config.fp32_dest_acc_en)
        self.assertEqual(compute.config.math_fidelity, g.tt.MathFidelity.HiFi4)
        job, = meta.words       # one job has all rows
        self.assertEqual((list(job[:len(pointers)]), list(job[3:5])), (pointers, [0, g.batch]))
        self.assertEqual(list(job[37:37+g.batch]), list(range(g.batch)))
        # L1 for eight rows; it was the same while this stream was one of two (the slower one took 299,648).
        self.assertLessEqual(sum(size for size, _ in desc.cbs), 430848)
        return reader, defines

    def test_streams_of_the_packed_activation(self):
        for batch in (1, 3, 6, 8):
            g = self.graph(batch)
            x, one, two = g.bf16(batch, 5120), g.empty(batch, 512), g.empty(2*batch, 512)
            ptrs = [g.weights['dsa_linear', name].buffer_address() for name in NAMES]
            linear(g, x, KV, one)
            self.assertEqual(len(g.ops), 1)
            _, defines = self.check_stream(g, x, one, ptrs[:1], 16)
            self.assertEqual(defines['RAPIDTT_LINEAR2'], '0')
            linear2(g, x, KV, GATE, two)
            self.assertEqual(len(g.ops), 2)
            reader, defines = self.check_stream(g, x, two, ptrs, 32)
            self.assertEqual(defines['RAPIDTT_LINEAR2'], '1')
            self.assertEqual(reader.runtime_args[0][0][-1], batch)      # row of the first gate
            g.tt.generic_op.assert_not_called()

    def test_invalid_edges(self):
        g = self.graph(2)
        x, y, joined = g.bf16(2, 5120), g.empty(2, 512), g.empty(4, 512)
        for args in ((g.empty(2, 5120), KV, y), (g.bf16(1, 5120), KV, y), (x, KV, g.empty(2, 128)),
                     (x, 'blk.8.attn_compressor_kv.weight', y), (x, 'blk.2.indexer.proj.weight', y)):
            with self.assertRaises(ValueError):
                linear(g, *args)
        for args in ((x, KV, KV, joined), (x, KV, GATE, y), (g.empty(2, 5120), KV, GATE, joined)):
            with self.assertRaises(ValueError):
                linear2(g, *args)
        self.dev.store.tensors[GATE].kind = 8
        with self.assertRaises(ValueError):
            linear2(g, x, KV, GATE, joined)
        self.assertFalse(g.ops)

    @unittest.skipUnless(os.getenv('RAPIDTT_LIB'), 'requires native weight packing')
    def test_pages_outlive_graphs(self):
        self.dev.store.tensors[GATE].kind = 30
        raw = {KV: self.dev.weight(KV), GATE: np.zeros((512, 5120), 'H')}
        raw[KV][511, -1] = 1.007
        raw[GATE][511, -1] = 0xbf80
        expected = {KV: (raw[KV].view('I') >> 16).astype('H'), GATE: raw[GATE]}
        expected[KV][511, -1] = 0x3f81
        self.dev.store.read = lambda name, *, transient: raw.pop(name)
        for batch in (1, 8):
            g = self.graph(batch, packed=False)
            linear2(g, g.bf16(batch, 5120), KV, GATE, g.empty(2*batch, 512))
            for name, weight in expected.items():
                stripes = g.weights['dsa_linear', name].words.view('H').reshape(16, -1)
                self.assertTrue((stripes[:, 32*5120:] == 0).all())
                got = np.vstack([tile_rows(s[:32*5120], 32, 32) for s in stripes])
                np.testing.assert_array_equal(got, weight)
            g.close()
        self.assertEqual(len(self.storage.fixed[0]), 2)
        self.assertFalse(raw)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class LinearDeviceTests(unittest.TestCase):
    def test_replay_products(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        dev = device(tt, card, kind=30)
        rng = np.random.default_rng(1017)
        weights = {name: rng.standard_normal((512, 5120), dtype='f') for name in NAMES}
        for w in weights.values():
            w.view('I')[:] &= 0xffff0000
        dev.store.read = lambda name, *, transient: (weights[name].view('I') >> 16).astype('H')
        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        for batch in (1, 7):
            g = Graph(storage, 0, batch, [])
            self.addCleanup(g.close)
            g.layer = 2
            shared = g.bf16(batch, 5120)
            one, two = g.empty(batch, 512), g.empty(2*batch, 512)
            linear(g, shared, KV, one)
            linear2(g, shared, KV, GATE, two)
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            g.capture()
            x = rng.standard_normal((batch, 5120), dtype='f')
            host = tt.Tensor(x, tt.bfloat16)
            tt.copy_host_to_device_tensor(host, shared)
            tt.execute_trace(card, g.trace, blocking=True)
            np.testing.assert_allclose(tt.to_dtype(shared.cpu(), tt.float32).to_numpy(), x, rtol=0.008)
            one, two = (t.cpu().to_numpy().view('f') for t in (one, two))
            np.testing.assert_array_equal(one, two[:batch])
            for got, w in zip((two[:batch], two[batch:]), weights.values(), strict=True):
                expected = x @ w.T
                self.assertLess(np.linalg.norm(got-expected)/np.linalg.norm(expected), 0.02)


class Tiles(unittest.TestCase):
    """tools/sim 1 -m unittest tests.test_v41_compressor_inputs.Tiles"""
    def test_all(self):
        """The compressor with the tiles that the norm has left in L1 for Q_a, against the rows in the GDDR: the same words, on all cores and on those that Q_b leaves."""
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        tt, rng = cards.tt, np.random.default_rng(35)
        weights = {name: rng.standard_normal((512, 5120), 'f') for name in NAMES}
        dev = device(tt, cards.mesh, kind=30)
        dev.cards, dev.store.read = [cards.mesh]*2, lambda name, *, transient: (weights[name].view('I') >> 16).astype('H')
        dev.weight = {'blk.2.attn_norm.weight': rng.standard_normal(5120, 'f')*.1+1}.__getitem__
        storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(storage.close)
        l1_slab.slab(Graph(storage, HUB, 6, []))
        on_cards.soil(cards)
        for rows in 5, 6, 7, 8:
            g = Graph(storage, HUB, rows, [])
            self.addCleanup(g.close)
            g.layer = 2
            h, gates, x, activation = g.empty(rows, MODEL.streams_dim), g.empty(rows, 32), g.empty(rows, 5120), g.bf16(rows, 5120)
            hyper_streams.collapse(g, h, gates, 'blk.2.attn_norm.weight', x, activation=activation, attention=True)
            self.assertTrue(g.next_a)
            found = {}
            for at in g.next_a, 0:
                for beside in False, True:
                    for two in False, True:
                        y = found[at, beside, two] = g.empty(rows*(1+two), 512)
                        g.last_a = at
                        if beside:
                            g.qb_compress = [], tt.ProgramDescriptor(kernels=[], cbs=[])
                        linear2(g, activation, KV, GATE, y) if two else linear(g, activation, KV, y)
                        self.assertEqual('RAPIDTT_TILES_L1' in dict(g.ops[-1][2].kernels[0].defines), bool(at))
            v41_small.write(h, rng.standard_normal((rows, MODEL.streams_dim), 'f'))
            v41_small.write(gates, rng.standard_normal((rows, 32), 'f')*.5)
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            found = {k: v41_small.read(y) for k, y in found.items()}
            for (at, beside, two), got in found.items():
                with self.subTest(rows=rows, tiles=bool(at), beside=beside, two=two):
                    want = found[0, False, True]
                    self.assertTrue(np.isfinite(want.view('f')).all() and want.any(-1).all())
                    np.testing.assert_array_equal(got, want[:len(got)])


if __name__ == '__main__':
    unittest.main()
