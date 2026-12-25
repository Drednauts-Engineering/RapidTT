from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41 import reference_model
from rapidtt.v41.engram_gates import engram
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests.v41_graph import Plan


def weight(name):
    layer = int(name.split('.')[1])
    w = np.random.default_rng(1017+layer).standard_normal((4, 5120), dtype='f')
    w[:2] += 0.4
    w[2, -1] = 0.125
    return w


def inputs(batch, replay):
    rng = np.random.default_rng(1017+replay)
    h = rng.standard_normal((batch, 4, 5120), dtype='f')
    kv = rng.standard_normal((batch, 5, 5120), dtype='f')
    if replay == 0:
        kv[0, 0] = h[0, 0]
        kv[0, 1] = -h[0, 1]
        h[0, 2] = kv[0, 3] = 0
    else:
        h[0, 0] *= 1.e-10
        kv[0, 0] *= 1.e-11
        # Negative correlation below the signed-root floor, then a pair
        # whose only live element lies in the very last stripe and lane.
        h[0, 1], kv[0, 1] = 1.e-14, -1.e-14
        h[0, 2] = kv[0, 2] = 0
        h[0, 2, -1], kv[0, 2, -1] = 2, -1
    # The first column exposes the gate directly, even for zero state/key.
    h[:, :, 0], kv[:, 4, 0] = 0, 1
    return h, kv


class EngramTests(unittest.TestCase):
    def device(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        return tt, SimpleNamespace(tt=tt, cards=[card], weight=weight)

    def test_fp32_work_partition_and_layer_reuse(self):
        tt, dev = self.device()
        # Two passes for a step of decode. The rows of the prefill take one, see below.
        for batch in (1, 7, 16):
            g = Plan(Storage(dev, 0, 1), 0, batch, [])
            h, kv = g.empty(batch, 20480), g.empty(batch, 25600)
            scratch = None
            for layer in (1, 14):
                g.layer = layer
                start = len(g.ops)
                engram(g, h, kv)
                if scratch is None:
                    scratch, = g.locals.values()
                self.assertEqual(len(g.locals), 1)
                self.assertIs(next(iter(g.locals.values())), scratch)
                w = g.weights[f'blk.{layer}.engram_gate.weight']
                moments, update = g.ops[start:]
                self.assertEqual(moments[1], [h, kv, w, scratch])
                self.assertEqual(update[1], [h, kv, scratch])
                for _, tensors, desc in (moments, update):
                    reader, writer, compute = desc.kernels
                    self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    self.assertFalse(compute.config.math_approx_mode)
                    self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                    work = []
                    for x, column in reader.runtime_args.items():
                        for y, args in column.items():
                            self.assertEqual(writer.runtime_args[x][y], args)
                            first, stride, total, *addresses = args
                            self.assertEqual(addresses, [t.buffer_address() for t in tensors])
                            tasks = range(first, total, stride)
                            self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
                            work.extend(tasks)
                    self.assertEqual(sorted(work), list(range(batch*20480//1024)))
        tt.generic_op.assert_not_called()

    def test_one_pass_for_the_rows_of_the_prefill(self):
        # One program computes moments and update, without a DRAM scratch between them.
        # kv_b is the second half of the values when two cards projected them (L14).
        tt, dev = self.device()
        for batch, halves in ((110, 1), (512, 1), (512, 2)):
            with self.subTest(batch=batch, halves=halves):
                g = Plan(Storage(dev, 0, 1), 0, batch, [])
                h = g.empty(batch, 20480)
                kv = [g.empty(batch*25, 512) for _ in range(2)] if halves == 2 else [g.empty(batch, 25600)]
                for layer in (1, 14):
                    g.layer = layer
                    start = len(g.ops)
                    engram(g, h, kv[0], kv_b=kv[1] if halves == 2 else None)
                    (_, tensors, desc), = g.ops[start:]
                    self.assertFalse(g.locals)
                    w, box = g.weights[f'blk.{layer}.engram_gate.weight'], g.weights['jobs.cast']
                    self.assertEqual(tensors, [h, kv[0], w, box, *kv[1:]])
                    readers, compute = desc.kernels[:2], desc.kernels[2]
                    self.assertEqual([dict(k.defines)['GRAPH_SIDE'] for k in readers], ['0', '1'])
                    self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    self.assertFalse(compute.config.math_approx_mode)
                    self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                    for k in desc.kernels:
                        self.assertEqual(dict(k.defines)['RAPIDTT_ENGRAM_ROW_MODE'], '1')
                        self.assertEqual(dict(k.defines)['RAPIDTT_ENGRAM_KV2'], str(halves-1))
                    done, seen = [], set()
                    columns = readers[0].runtime_args
                    gx, gy = len(columns), len(columns[0])
                    for x, column in columns.items():
                        for y, args in column.items():
                            self.assertEqual(readers[1].runtime_args[x][y], args)
                            first, workers, total, *rest = args
                            self.assertEqual((first, workers, total), (y*gx+x, gx*gy, batch))
                            self.assertEqual(rest, [t.buffer_address() for t in tensors] + [gx, gy])
                            # The movers derive this split themselves (v41_engram_gates_io.cpp).
                            each, extra = divmod(batch, workers)
                            lo, count = first*each+min(first, extra), each+(first < extra)
                            self.assertEqual(compute.runtime_args[x][y], [count, lo])
                            done.extend(range(lo, lo+count))
                            seen.add(first)
                    self.assertEqual(seen, set(range(gx*gy)))
                    self.assertEqual(sorted(done), list(range(batch)))
        tt.generic_op.assert_not_called()

    @unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
    def test_in_place_replay_against_model(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        dev = SimpleNamespace(tt=tt, cards=[card], weight=weight)
        for layer, batch in ((1, 1), (14, 7), (14, 16), (14, 512)):      # a step has up to 16 rows, the prefill 512
            with self.subTest(layer=layer, batch=batch):
                g = Graph(Storage(dev, 0, 1), 0, batch, [])
                self.addCleanup(g.close)
                g.layer = layer
                initial, projection = inputs(batch, 0)
                h, kv = g.const(initial.reshape(batch, -1)), g.const(projection.reshape(batch, -1))
                engram(g, h, kv)
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                g.capture()
                for replay in (0, 1, 0):
                    state, projected = inputs(batch, replay)
                    src = host_u32(tt, state.reshape(batch, -1).view('I'))
                    keys = host_u32(tt, projected.reshape(batch, -1).view('I'))
                    tt.copy_host_to_device_tensor(src, h)
                    tt.copy_host_to_device_tensor(keys, kv)
                    tt.execute_trace(card, g.trace, blocking=False)
                    actual = h.cpu().to_numpy().view('f').reshape(state.shape)
                    ref = SimpleNamespace(weight=weight, linear=lambda name, table: projected.astype('d'))
                    expected = reference_model.engram(ref, layer, None, state.astype('d'))
                    np.testing.assert_allclose(actual[:, :, 0], expected[:, :, 0], rtol=0, atol=2.e-5)
                    np.testing.assert_allclose(actual, expected, rtol=2.e-5, atol=5.e-5)
                    np.testing.assert_array_equal(kv.cpu().to_numpy(), projected.reshape(batch, -1).view('I'))
