import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import hyper_streams
from rapidtt.v41.executor import Group
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_attention import rms
from rapidtt.v41.weight_stream import host_u32
from tests import v41_graph, test_v41_weight_stream
from tests.test_v41_compressor_inputs import Plan


NORM = 'blk.0.attn_norm.weight'
FFN = 'blk.0.ffn_norm.weight'
HEAD = 'output_norm.weight'


def state_ops(g):
    b = g.batch
    h, updated, fused, gates, y = (g.const(np.zeros((b, k), 'f'))
                                    for k in (20480, 20480, 20480, 32, 5120))
    x, head, ffn = (g.empty(b, 5120) for _ in range(3))
    qkv, vocab, experts = (g.bf16(b, 5120) for _ in range(3))
    hyper_streams.collapse(g, h, gates, NORM, x, activation=qkv)
    hyper_streams.collapse(g, h, gates, HEAD, head, head=True, activation=vocab)
    hyper_streams.residual(g, updated, gates, y)
    hyper_streams.residual_collapse(g, fused, gates, y, FFN, ffn, experts)
    return (h, updated, fused, gates, y), (x, head, ffn), (qkv, vocab, experts)


class StatePlanTests(unittest.TestCase):
    def test_parallel_native_programs_and_reused_scratch(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        dev = SimpleNamespace(tt=tt, cards=[card], weight=lambda name: np.ones(5120, 'f'))
        for batch in (1, 3, 8, 32):
            g = Plan(Storage(dev, 0, 32), 0, batch, [])
            src, dst, packed = state_ops(g)
            self.assertEqual(set(g.weights), {NORM, FFN, HEAD})
            self.assertEqual(len(g.locals), 1)
            for x, activation, name in zip(dst, packed, (NORM, HEAD, FFN), strict=True):
                (edges, desc), = [(t, d) for _, t, d in g.ops if t[-1] is activation]
                self.assertEqual(edges, [x, g.weights[name], g.locals['hyper.squares'], activation])
                self.assertEqual(desc.kernels[0].runtime_args[0][0][2], batch*16)
                formats = [fmt for _, group in desc.cbs for fmt in group]
                self.assertIn((16, tt.float32, 4096), formats)
                self.assertIn((17, tt.bfloat16, 2048), formats)
            addresses = set()
            for _, tensors, desc in g.ops:
                read, write, compute = desc.kernels
                self.assertTrue(compute.config.fp32_dest_acc_en)
                self.assertEqual(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                self.assertLess(sum(size for size, _ in desc.cbs), 300 << 10)
                args = [t.buffer_address() for t in tensors]
                addresses.update(args)
                assigned = []
                for i, row in read.runtime_args.items():
                    for j, words in row.items():
                        self.assertEqual(words, write.runtime_args[i][j])
                        first, stride, total = words[:3]
                        self.assertEqual(words[3:3+len(args)], args)
                        tasks = range(first, total, stride)
                        self.assertEqual(compute.runtime_args[i][j], [len(tasks)])
                        assigned.extend(tasks)
                self.assertGreater(total, batch)
                self.assertEqual(sorted(assigned), list(range(total)))
            for t in (*src, *dst, *packed, *g.weights.values()):
                self.assertIn(t.buffer_address(), addresses)
        tt.generic_op.assert_not_called()

    def test_invalid_native_activation_edges(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        dev = SimpleNamespace(tt=tt, cards=[card])
        g = Plan(Storage(dev, 0, 1), 0, 8, [])
        h, gates, x = g.empty(8, 20480), g.empty(8, 32), g.empty(8, 5120)
        for activation in (x, g.bf16(1, 5120), g.bf16(8, 1280)):
            with self.assertRaises(ValueError):
                hyper_streams.collapse(g, h, gates, NORM, x, activation=activation)
        with self.assertRaises(ValueError):
            hyper_streams.residual_collapse(g, h, gates, x, FFN, x, None)
        self.assertFalse(g.ops)

    def test_group_activation_producers(self):
        """The norms before attention, experts and head pack the BF16 rows that the projections after them read."""
        for batch, predict in ((1, True), (3, True), (8, False)):
            with self.subTest(batch=batch), patch('rapidtt.v41.executor.Graph', v41_graph.Census):
                group = Group(v41_graph.engine(1), batch, [])
                group.begin_layer(39)
                group.head(predict)
                writers = [Path(d.kernels[0].kernel_source).stem for op, edges, d in group.g.ops
                           if op is group.g.tt.generic_op and any(t is group.activation for t in edges[1:])
                           and not all(Path(k.kernel_source).stem == 'v41_direct_send' for k in d.kernels)]      # which only reads them, to the other cards
                self.assertEqual(writers, ['v41_hyper_streams_io']*(2+predict))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class StateReplayTests(unittest.TestCase):
    def test_replay_residual_head_and_both_ffn_edges(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        rng = np.random.default_rng(1017)
        scales = {k: rng.standard_normal(5120, dtype='f') for k in (NORM, FFN, HEAD)}
        scales[HEAD][0] = 1
        for scale in scales.values():
            scale[[319, 320, 5118, 5119]] = [1+2**-8, 1+3*2**-8, -1-2**-8, -1-3*2**-8]
        dev = SimpleNamespace(tt=tt, cards=[card], weight=scales.__getitem__)
        storage = Storage(dev, 0, 32)
        self.addCleanup(storage.close)
        for b in (1, 3, 8, 32):
            g = Graph(storage, 0, b, [])
            self.addCleanup(g.close)
            inputs, (x, head, ffn), packed = state_ops(g)
            # Raw bits: FP32 as without an activation, and BF16 as the packer rounds it, to nearest with ties away from zero.
            comparisons, activations = [], []
            for name, result, act in zip((NORM, HEAD, FFN), (x, head, ffn), packed, strict=True):
                ref = g.empty(b, 5120)
                src = inputs[1] if name == FFN else inputs[0]
                hyper_streams.collapse(g, src, inputs[3], name, ref, head=name == HEAD)
                words = g.empty(b, 2560)
                g.copy(act, words)
                comparisons.append((result, ref))
                activations.append((words, ref))
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            g.capture()
            for replay in range(2):
                with self.subTest(batch=b, replay=replay):
                    h = rng.standard_normal((b, 4, 5120), dtype='f')
                    gates = rng.standard_normal((b, 32), dtype='f')
                    y = rng.standard_normal((b, 5120), dtype='f')
                    # The head rounds opposite products separately before summing.
                    h[0, :, 0] = [1-2**-13, -1+2**-13, 0, 0]
                    gates[0, :2] = 1+2**-13
                    gates[:, 24:] = np.nan
                    if b > 1:
                        h[1] *= 1.e-11
                        y[1] *= 1.e-11
                        h[-1] = y[-1] = 0
                        if replay:
                            h[-1, 3, -1] = 32
                    if b >= 8:
                        # Unit RMS puts BF16 ties on a band boundary and at the row end.
                        h[2] = 1
                        gates[2, :24] = 0
                        gates[2, 0] = gates[2, 8] = 1
                    flat = h.reshape(b, -1)
                    data = (flat, flat, flat, gates, y)
                    hosts = [host_u32(tt, a.view('I')) for a in data]
                    for host, tensor in zip(hosts, inputs, strict=True):
                        tt.copy_host_to_device_tensor(host, tensor)
                    tt.execute_trace(card, g.trace, blocking=True)

                    before, updated, fused, pre, branch = inputs
                    for t, expected in ((before, flat), (pre, gates), (branch, y)):
                        np.testing.assert_array_equal(t.cpu().to_numpy(), expected.view('I'))
                    comb = gates[:, 8:24].reshape(b, 4, 4)
                    state = np.einsum('bst,bsk->btk', comb, h.astype('d')) + gates[:, 4:8, None]*y[:, None]
                    for t in (updated, fused):
                        result = t.cpu().to_numpy().view('f').reshape(h.shape)
                        np.testing.assert_allclose(result, state, rtol=3.e-6, atol=3.e-6)
                    for t, src, name in ((x, h.astype('d'), NORM), (head, h, HEAD), (ffn, state, FFN)):
                        collapsed = (src*gates[:, :4, None]).sum(axis=1)
                        expected = rms(collapsed.astype('d'), scales[name])
                        np.testing.assert_allclose(t.cpu().to_numpy().view('f'), expected,
                                                   rtol=2.e-5, atol=2.e-5)
                    self.assertEqual(head.cpu().to_numpy().view('f')[0, 0], 0)
                    for actual, reference in comparisons:
                        np.testing.assert_array_equal(actual.cpu().to_numpy(), reference.cpu().to_numpy())
                    for words, reference in activations:
                        actual = words.cpu().to_numpy().view('<u2').astype('I') << 16
                        expected = reference.cpu().to_numpy().view('I')+0x8000 & 0xffff0000
                        np.testing.assert_array_equal(actual.view('f'), expected.view('f'))
