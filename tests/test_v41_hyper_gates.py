from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rapidtt.v41.hyper_gates import mixes
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests import native_ops
from tests.v41_graph import Plan


class HCPlanTests(unittest.TestCase):
    def test_native_gate_rows_on_peer(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        storage = Storage(SimpleNamespace(tt=tt, cards=[None, card]), 0, 32)
        for batch in (1, 6, 9, 32):
            g = Plan(storage, 1, batch, [])
            h, gates = g.empty(batch, 20480), g.empty(batch, 32)
            scale, base = g.empty(1, 16), g.empty(1, 32)
            prefix = 'blk.0.hc_attn_'
            g.input = {prefix+'scale.weight': scale, prefix+'base.weight': base}.__getitem__
            with patch('rapidtt.v41.fpu_products.project') as whole, patch('rapidtt.v41.fpu_products.sliced') as product:
                mixes(g, h, prefix, gates)
            if batch <= 8:                              # one program does it all
                whole.assert_called_once_with(g, h, prefix+'fn.weight', gates, 24, 20480, tail=(scale, base))
                self.assertEqual((product.mock_calls, g.ops), ([], []))
                continue
            product.assert_called_once_with(g, h, prefix+'fn.weight', gates, 24, 20480)
            (_, tensors, desc), = g.ops
            self.assertEqual(tensors, [h, scale, base, gates])
            reader, writer, compute = desc.kernels
            self.assertTrue(compute.config.fp32_dest_acc_en)
            self.assertFalse(compute.config.math_approx_mode)
            self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
            self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
            rows = []
            for x, column in reader.runtime_args.items():
                for y, args in column.items():
                    self.assertEqual(args, writer.runtime_args[x][y])
                    first, stride, count, *addresses = args
                    self.assertEqual(addresses, [t.buffer_address() for t in tensors])
                    assigned = range(first, count, stride)
                    self.assertEqual(compute.runtime_args[x][y], [len(assigned)])
                    rows.extend(assigned)
            self.assertEqual(sorted(rows), list(range(batch)))
        tt.generic_op.assert_not_called()

    def test_refuse_unpadded_edges(self):
        def buf(n):
            return SimpleNamespace(shape=(1, n))

        for h, scale, base, gates in ((5120, 16, 32, 32), (20480, 3, 32, 32),
                                      (20480, 16, 24, 32), (20480, 16, 32, 24)):
            g = SimpleNamespace(batch=1,
                                input={'scale.weight': buf(scale), 'base.weight': buf(base)}.__getitem__)
            with self.assertRaises(ValueError):
                mixes(g, buf(h), '', buf(gates))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class HCDeviceTests(unittest.TestCase):
    def test_trace_replay_against_rapid_hyper(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        # One-hot projections isolate RMS, affine gates and Sinkhorn from dot rounding.
        selected = np.linspace(0, 20479, 24, dtype=int)
        fn = np.zeros((24, 20480), 'f')
        fn[np.arange(24), selected] = 1
        scale = np.array([1.25, -.75, 2], 'f')
        # The first two comb rows need a max shift. Their nearly triangular
        # block still changes on the twentieth sweep, even with zero H.
        base = np.array([.25, -1.5, -100, 1.125, 1, .125, 100, -100,
                         108, 92, 92, 92, -115, -116, -126, -126,
                         -5, -5, 4, -5, -4, -6, -1, 5], 'f')
        prefix = 'blk.0.hc_ffn_'
        weights = {prefix+'fn.weight': fn, prefix+'scale.weight': scale, prefix+'base.weight': base}
        specs = {k: SimpleNamespace(kind=0, shape=v.shape) for k, v in weights.items()}
        store = SimpleNamespace(tensors=specs, read=lambda name, **kw: weights[name])
        dev = SimpleNamespace(tt=tt, cards=[None, card], store=store,
                              weight=weights.__getitem__)
        storage = Storage(dev, 0, 32)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        for batch in (1, 6, 32):
            with self.subTest(batch=batch):
                g = Graph(storage, 1, batch, [])
                self.addCleanup(g.close)
                h = g.const(np.zeros((batch, 20480), 'f'))
                gates = g.const(np.full((batch, 32), np.nan, 'f'))
                mixes(g, h, prefix, gates)
                for op, tensors, desc in g.ops:
                    op(tensors, desc)
                g.capture()
                for _ in range(2):
                    x = rng.standard_normal((batch, 20480), dtype='f')
                    x[:, selected] = rng.integers(-64, 65, (batch, 24))/32
                    if batch > 1:
                        x[1] = 0
                        x[2] *= 2.**-34
                        x[3] = 0
                        x[3, [0, -1]] = 1/128, 1
                        x[4] = np.repeat([.25, -.5, 1., -2.], 5120)
                    host = host_u32(tt, x.view('I'))
                    tt.copy_host_to_device_tensor(host, h)
                    tt.execute_trace(card, g.trace, blocking=True)
                    actual = gates.cpu().to_numpy().view('f')
                    pre, post, comb = native_ops.hyper(x.reshape(batch, 4, 5120), x[:, selected], scale, base)
                    np.testing.assert_allclose(actual[:, :4], pre, rtol=5e-5, atol=0)
                    np.testing.assert_allclose(actual[:, 4:8], post, rtol=5e-5, atol=0)
                    np.testing.assert_allclose(actual[:, 8:24].reshape(batch, 4, 4), comb,
                                               rtol=5e-5, atol=2e-6)
                    np.testing.assert_array_equal(actual[:, 24:].view('I'), 0)
                    np.testing.assert_array_equal(h.cpu().to_numpy(), x.view('I'))
