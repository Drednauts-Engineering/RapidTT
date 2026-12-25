import os
import time
import unittest
from types import SimpleNamespace

import numpy as np

from rapidtt.v41 import expert_router, hyper_gates, fpu_products
from rapidtt.v41.graph import Storage, Graph
from rapidtt.v41.reference_weights import CPU
from rapidtt.v41.release_weights import Store
from rapidtt.v41.sfpu_products import vector
from rapidtt.v41.weight_stream import host_u32
from tests import test_v41_weight_stream
from tests.test_v41_compressor_inputs import Plan

ROLES = ['ffn_gate_inp', 'hc_attn_fn', 'hc_ffn_fn']


def plan(layer, card, b, role, w):
    tt, device, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
    tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
    tt.CBFormatDescriptor.side_effect = lambda *a: a
    tt.host_tensor_from_bytes.return_value.to.return_value.buffer_address.return_value = 0x80000
    name = f'blk.{layer}.{role}.weight'
    spec = SimpleNamespace(kind=30 if role == ROLES[0] else 0, shape=w.shape)
    dev = SimpleNamespace(tt=tt, cards=[device]*2, store=SimpleNamespace(tensors={name: spec}), weight=lambda name: w)
    g = Plan(Storage(dev, layer//20, 1), card, b, [])
    g.layer = layer
    fpu_products.project(g, g.empty(b, w.shape[1]), name, g.empty(b, 384 if role == ROLES[0] else 32), *w.shape)
    return g


class Plans(unittest.TestCase):
    def test_coverage(self):
        for layer in range(40):
            b = (layer%20)%8+1
            for role in ROLES:
                router = role == ROLES[0]
                w = np.zeros((384,5120) if router else (24,20480), 'f')
                g = plan(layer, int(not router and b < 6), b, role, w)
                (_, edges, mm), = g.ops
                self.assertEqual(len(edges), 4)
                self.assertEqual(sum(map(len,mm.kernels[0].runtime_args.values())),110 if router else 88)
                cfg = mm.kernels[2].config
                self.assertTrue(cfg.fp32_dest_acc_en)
                self.assertIs(cfg.math_fidelity, g.tt.MathFidelity.HiFi4)
                self.assertLess(sum(size for size,_ in mm.cbs), 200*1024)
                self.assertEqual(edges[1].words.nbytes, 3932160 if router else 983040)
        for b in (0, 9):            # more rows come in slices
            with self.assertRaises(ValueError):
                plan(0, 0, b, ROLES[1], w)
        with self.assertRaises(ValueError):
            plan(0, 0, 6, ROLES[1], np.full_like(w, np.nan))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'hardware')
class Device(unittest.TestCase):
    def test_replay(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        store = Store()
        dev = CPU(store)
        dev.tt, dev.cards = tt, [card]
        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1214)
        for b in (6, 1, 8):
            for role in ROLES:
                with self.subTest(batch=b, role=role):
                    g = Graph(storage, 0, b, [])
                    self.addCleanup(g.close)
                    name = f'blk.0.{role}.weight'
                    n, k = store.tensors[name].shape
                    x = rng.standard_normal((b, k), dtype=np.float32)
                    src = g.const(x)
                    outputs = []
                    linear = []
                    for g.target in (False, True):      # the products of the draft and of the target
                        z = g.empty(b, max(32,n))
                        start = len(g.ops)
                        (fpu_products.project if g.target else vector)(g, src, name, z, n, k)
                        linear.append(g.ops[start:])
                        out = g.empty(b, 32)
                        if n == 384:
                            expert_router.select(g, z, g.input('blk.0.exp_probs_b.bias'), out)
                        else:
                            hyper_gates.mixes(g, src, name[:-9], out)
                        outputs.append((z,out))
                    for fn, buf, desc in g.ops:
                        fn(buf,desc)
                    g.capture()
                    if b == 6:
                        for label, seq in zip(('sfpu','mfpu'), linear):
                            trace = g.record(seq*48)
                            try:
                                times = []
                                for i in range(6):
                                    start = time.perf_counter()
                                    tt.execute_trace(card, trace, blocking=True)
                                    times.append((time.perf_counter()-start)*1e6/48)
                                print(role, label, 'us', min(times[1:]), flush=True)
                            finally:
                                tt.release_trace(card,trace)
                    cases = [x, np.zeros_like(x)]
                    for row, col, val in ((-1,-1,-np.inf), (0,0,np.nan), (b//2,k//2,np.inf)):
                        bad = x.copy()
                        bad[row,col] = val
                        cases.append(bad)
                    cases.append(x)
                    for j,a in enumerate(cases):
                        tt.copy_host_to_device_tensor(host_u32(tt,a.view('I')),src)
                        tt.execute_trace(card,g.trace,blocking=True)
                        (z0,y0),(z1,y1) = [(z.cpu().to_numpy().view('f').copy(),y.cpu().to_numpy().copy()) for z,y in outputs]
                        if n == 24:
                            np.testing.assert_array_equal(z1[:,24:].view('I'),0)
                            np.testing.assert_array_equal(y1[:,24:],0)
                        valid = np.isfinite(a).all(axis=1)
                        np.testing.assert_array_equal(np.isfinite(z1[:,:n]), np.broadcast_to(valid[:,None],(b,n)))
                        if n == 384:
                            np.testing.assert_array_equal(y1[:,12], ~valid)
                            np.testing.assert_array_equal(y1[~valid,:12],0)
                        if j == 0:
                            original = z1.copy(), y1.copy()
                        elif j == 1:
                            np.testing.assert_array_equal(z1,0)
                            np.testing.assert_array_equal(y1,y0)
                        else:
                            np.testing.assert_array_equal(z1[valid].view('I'),original[0][valid].view('I'))
                            np.testing.assert_array_equal(y1[valid], original[1][valid])
                    rel = np.linalg.norm(z1-z0)/np.linalg.norm(z0)
                    print(role,b,'nonfinite, zero and recovery OK; max Δlogit',abs(z1-z0).max(),'rel L2',rel,flush=True)
                    if n == 384:
                        np.testing.assert_array_equal(y1[:,:6],y0[:,:6])
                        np.testing.assert_allclose(y1[:,6:12].view('f'),y0[:,6:12].view('f'),atol=1e-4)
                        self.assertLess(rel, .001)
                    else:
                        delta = abs(y1.view('f')-y0.view('f')).max()
                        print('HC gate max Δ',delta,flush=True)
                        self.assertLess(rel, .01)
                        self.assertLess(delta, .01)
                    g.close()
