import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rapidtt.v41.reference_weights import CPU
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.row_products import linear


class RouterShapeTests(unittest.TestCase):
    def test_projection_edges(self):
        grid = SimpleNamespace(x=12, y=10)
        device = SimpleNamespace(compute_with_storage_grid_size=lambda: grid)
        store = SimpleNamespace(tensors={})
        for batch in (1, 2, 3, 5, 10, 17, 32):
            for m, k in ((24, 20480), (384, 5120), (512, 5120),
                         (128, 512), (4096, 1280), (32, 5120)):
                with self.subTest(batch=batch, shape=(m, k)):
                    store.tensors['proj'] = Tensor('proj', (m, k), 0)
                    g = SimpleNamespace(dev=SimpleNamespace(store=store), device=device, batch=batch)
                    src = SimpleNamespace(shape=(batch, k))
                    dst = SimpleNamespace(shape=(batch, 32 if m == 24 else m))
                    with patch('rapidtt.v41.row_products.vector') as product:
                        linear(g, src, 'proj', dst)
                    product.assert_called_once_with(g, src, 'proj', dst, m, k, index_start=None)

    def test_projection_uses_only_input_weight_and_output(self):
        from rapidtt.v41.sfpu_products import vector
        grid = SimpleNamespace(x=12, y=10)
        device = SimpleNamespace(compute_with_storage_grid_size=lambda: grid)
        for batch, m, k in ((1, 24, 20480), (7, 384, 5120)):
            with self.subTest(batch=batch, shape=(m, k)):
                src, weight, dst = Mock(), Mock(), Mock(shape=(batch, 32 if m == 24 else m))
                raw = np.arange(m*k, dtype=np.float32).reshape(m, k)
                dev = SimpleNamespace(weight=lambda name: raw)
                g = SimpleNamespace(batch=batch, tt=MagicMock(), device=device, dev=dev,
                                    const=Mock(return_value=weight), weights={}, append=Mock())
                vector(g, src, 'proj', dst, m, k)
                g.append.assert_called_once_with(g.tt.generic_op, [src, weight, dst],
                                                 g.tt.ProgramDescriptor.return_value)
                # Packing must be a permutation, even for a partial batch panel.
                packed, = g.const.call_args.args
                np.testing.assert_array_equal(np.sort(packed.ravel()), raw.ravel())

    def test_invalid_edges(self):
        tensor = Tensor('proj', (24, 20480), 0)
        store = SimpleNamespace(tensors={'proj': tensor})
        g = SimpleNamespace(dev=SimpleNamespace(store=store), batch=2)
        src = SimpleNamespace(shape=(2, 20480))
        dst = SimpleNamespace(shape=(2, 32))
        with self.assertRaises(ValueError):
            linear(g, src, 'proj', SimpleNamespace(shape=(2, 24)))
        store.tensors['proj'] = Tensor('proj', tensor.shape, 8)
        with self.assertRaises(ValueError):
            linear(g, src, 'proj', dst)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class DeviceRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        cls.tt = tt
        cls.device = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        cls.addClassCleanup(tt.close_mesh_device, cls.device)

    def graph(self, batch, data):
        from rapidtt.v41.graph import Graph, Storage
        tensors = {n: Tensor(n, a.shape, 30 if a.dtype == np.uint16 else 0)
                   for n, a in data.items()}
        dev = CPU(SimpleNamespace(tensors=tensors, read=lambda name, index=None: data[name]))
        dev.tt, dev.cards = self.tt, [self.device]
        storage = Storage(dev, 0, batch)
        self.addCleanup(storage.close)
        g = Graph(storage, 0, batch, [])
        self.addCleanup(g.close)
        g.layer = 7
        return g

    def result(self, g, dst):
        for fn, tensors, descriptor in g.ops:
            fn(tensors, descriptor)
        return dst.cpu().to_numpy()

    def test_exact_rows_and_padding(self):
        rng = np.random.default_rng(1017)
        for batch, name, shape, bf16 in [(1, 'hc_attn_fn', (24, 20480), False),
                                        (2, 'hc_ffn_fn', (24, 20480), False),
                                        (10, 'hc_ffn_fn', (24, 20480), False),
                                        (32, 'hc_attn_fn', (24, 20480), False),
                                        (3, 'ffn_gate_inp', (384, 5120), True),
                                        (4, 'attn_compressor_kv', (512, 5120), True),
                                        (5, 'indexer.attn_k', (128, 512), True),
                                        (1, 'indexer.attn_q_b', (4096, 1280), True),
                                        (1, 'indexer.proj', (32, 5120), False)]:
            with self.subTest(name=name, batch=batch):
                weight = f'blk.7.{name}.weight'
                raw = rng.standard_normal(shape, dtype=np.float32)
                if bf16:
                    raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
                g = self.graph(batch, {weight: raw})
                x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
                expected = g.dev.linear(weight, x)
                dst = g.empty(batch, 32 if shape[0] == 24 else shape[0])
                g.linear(g.const(x), weight, dst)
                words = self.result(g, dst)
                np.testing.assert_array_equal(words[:, :shape[0]], expected.view(np.uint32))
                np.testing.assert_array_equal(words[:, shape[0]:], 0)

    def test_shared_router_inputs(self):
        # Independent FP32 reference for a full and a short batch panel.
        rng = np.random.default_rng(1909)
        name = 'blk.7.ffn_gate_inp.weight'
        w = rng.standard_normal((384, 5120), dtype=np.float32)
        x = rng.standard_normal((7, 5120), dtype=np.float32)
        lanes = np.zeros((len(x), len(w), 8), np.float32)
        for k in range(0, x.shape[1], 8):
            product = np.multiply(x[:, None, k:k+8], w[None, :, k:k+8])
            np.add(lanes, product, out=lanes)
        expected = np.zeros(lanes.shape[:2], np.float32)
        for j in range(8):
            np.add(expected, lanes[:, :, j], out=expected)
        g = self.graph(len(x), {name: w})
        dst = g.empty(len(x), len(w))
        g.linear(g.const(x), name, dst)
        np.testing.assert_array_equal(self.result(g, dst), expected.view(np.uint32))

    def test_hc_product_rounding_and_lane_order(self):
        name = 'blk.7.hc_attn_fn.weight'
        raw = np.zeros((24, 20480), np.float32)
        x = np.ones((1, 20480), np.float32)
        # Rounded product cancels -1 exactly; contracting would leave -2**-46.
        x[0, 256] = 1 + 2**-23
        raw[0, [0, 256]] = [-1, 1 - 2**-23]
        # Accumulate each lane in K order, then reduce lanes left-to-right.
        raw[1, [0, 1, 8]] = [2**24, -2**24, 1]
        raw[2, :4] = [2**24, 1, -2**24, 1]
        raw[3, [0, 96, 192, 20472]] = [2**24, 1, -2**24, 1]
        raw[23, -1] = 3
        g = self.graph(1, {name: raw})
        dst = g.empty(1, 32)
        g.linear(g.const(x), name, dst)
        expected = np.zeros((1, 32), np.float32)
        expected[0, [2, 3, 23]] = [1, 1, 3]
        np.testing.assert_array_equal(self.result(g, dst), expected.view(np.uint32))
