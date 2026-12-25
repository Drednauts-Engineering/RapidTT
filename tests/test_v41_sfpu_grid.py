"""vecfast: 24x20480 FP32 HC projection on a strip x row core grid.

Every W strip and input row is read from DRAM once and multicast; each
compute core runs the unchanged generic arithmetic for one (strip, row)."""
from collections import Counter
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import sfpu_products
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_weights import CPU
from rapidtt.spec.kernels import choose
from rapidtt.v41.weight_stream import host_u32
from tests import test_v41_weight_stream
from tests.test_v41_compressor_inputs import Plan

NAME = 'blk.7.hc_attn_fn.weight'


def always(kernel):
    return lambda operation, **case: kernel


def weights():
    rng = np.random.default_rng(1017)
    raw = rng.standard_normal((24, 20480), dtype=np.float32)
    raw[:12] = 0
    # Same-lane cancellation inside a face, across faces/blocks, across a
    # W flag chunk (K 2048) and an X flag chunk (K 4096), on several strips.
    raw[5, [0, 256, 512, 768, 1024]] = [2**25, 1, -2**25, 1, 1]
    for j in range(5):
        raw[j, j:j+4] = [2**25, 1, -2**25, 1]
    for row, k0 in ((6, 2048-16), (7, 4096-16), (9, 20480-32), (10, 8192-8), (11, 16)):
        raw[row, k0:k0+32:8] = [2**25, 1, -2**25, 1]
    raw[8, [8, 264]] = [-1, 1-2**-23]  # separate MUL and ADD vs contracted
    return raw


def inputs(batch, seed=1909):
    rng = np.random.default_rng(seed+batch)
    for sign in (1, -1):
        x = rng.standard_normal((batch, 20480), dtype=np.float32)
        x[0, :8] = x[0, [256, 512, 768, 1024]] = sign
        for k0 in (2048-16, 4096-16, 20480-32, 8192-8, 16):
            x[:, k0:k0+32:8] = sign
        x[:, 264] = sign*(1+2**-23)
        yield x


def device(tt, card, raw=None):
    raw = weights() if raw is None else raw
    dev = CPU(SimpleNamespace(tensors={NAME: Tensor(NAME, raw.shape, 0)},
                              read=lambda name, index=None: raw))
    dev.tt, dev.cards = tt, [card]
    return dev


class GridPlanTests(unittest.TestCase):
    def setUp(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBFormatDescriptor.side_effect = tt.DataMovementConfigDescriptor.side_effect = lambda *args: args
        tt.CoreCoord.side_effect = lambda x, y: (x, y)
        tt.CoreRange.side_effect = lambda a, b: (a, b)
        tt.CoreRangeSet.side_effect = lambda ranges: ranges
        tt.host_tensor_from_bytes.return_value.to.return_value.buffer_address.return_value = 0x80000
        self.tt, self.card = tt, card

    def plan(self, batch, rows=24, cols=20480, name=NAME):
        dev = device(self.tt, self.card, np.zeros((rows, cols), np.float32))
        dev.store.tensors = {name: Tensor(name, (rows, cols), 0)}
        g = Plan(Storage(dev, 0, 1), 0, batch, [])
        sfpu_products.vector(g, g.empty(batch, cols), name, g.empty(batch, (rows+15)//16*16), rows, cols)
        (_, edges, desc), = g.ops
        return g, edges, desc

    def common_kernels(self, desc):
        tt = self.tt
        read, write, compute = desc.kernels
        self.assertTrue(read.kernel_source.endswith('v41_sfpu_grid_io.cpp'))
        self.assertTrue(compute.kernel_source.endswith('v41_sfpu_products_compute.cpp'))
        self.assertEqual(read.config, (tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1))
        self.assertEqual(write.config, (tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        for k in desc.kernels:
            self.assertIs(k.runtime_args, read.runtime_args)
            self.assertIs(k.core_ranges, read.core_ranges)
            defines = dict(k.defines)
            del defines['GRAPH_REV']
            self.assertEqual(defines, {'RAPIDTT_VECTOR_GRID': str(sfpu_products._GRID_CHUNK)})
        self.assertEqual(compute.config.unpack_to_dest_mode[:3],
                         [tt.UnpackToDestMode.UnpackToDestFp32]*2+[tt.UnpackToDestMode.Default])
        self.assertTrue(compute.config.fp32_dest_acc_en)
        self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
        return read

    def test_mode_table(self):
        self.assertEqual(sfpu_products._GRID_CHUNK, 4)
        for batch in range(1, 10):
            _, _, desc = self.plan(batch)
            source, kernel = desc.kernels[0].kernel_source, choose('product.fp32', rows=batch, strips=6)
            self.assertTrue(source.endswith('v41_sfpu_products_io.cpp' if kernel == 'panels' else 'v41_sfpu_grid_io.cpp'), (batch, source))

    @patch.object(sfpu_products, 'choose', always('grid'))
    def test_grid_roles(self):
        tt = self.tt
        for batch in range(1, 9):
            g, (src, w, dst), desc = self.plan(batch)
            self.common_kernels(desc)
            read = desc.kernels[0]
            ranges = read.core_ranges
            self.assertEqual(ranges, [((1, 0), (6, 0)), ((0, 1), (6, batch))])
            cbs = {i: size for size, ((i, dtype, page),) in desc.cbs if dtype is tt.float32 and page == 4096}
            self.assertEqual(cbs, {0: 80*1024, 1: 320*1024, 16: 8192})
            self.assertEqual(sum(size for size, _ in desc.cbs), 408*1024)
            mailbox = g.weights['vector.mailbox'].buffer_address()
            common = [batch, 6, 80, src.buffer_address(), w.buffer_address(), dst.buffer_address(), mailbox]
            args = {(x, y): a for x, column in read.runtime_args.items() for y, a in column.items()}
            inside = {(x, y) for (lo, hi) in ranges for x in range(lo[0], hi[0]+1) for y in range(lo[1], hi[1]+1)}
            self.assertEqual(set(args), inside)
            roles = Counter()
            for (x, y), a in args.items():
                role, s, b, *rest = a
                self.assertEqual(rest[:7], common)
                self.assertEqual(len(a), 14)
                roles[role] += 1
                if role == 0:
                    # Its own column's W sender (above) and row's X sender (left).
                    self.assertEqual(((x, y), rest[7:]), ((1+s, 1+b), [x, 0, 0, y]))
                    self.assertEqual(args[(x, 0)][:2], [1, s])
                    self.assertEqual(args[(0, y)][:3], [2, 0, b])
                elif role == 1:
                    # Multicast right/down: the whole column below the sender.
                    self.assertEqual(((x, y), b, rest[7:]), ((1+s, 0), 0, [x, 1, x, batch]))
                else:
                    self.assertEqual(((x, y), s, rest[7:]), ((0, 1+b), 0, [1, y, 6, y]))
            self.assertEqual(roles, {0: 6*batch, 1: 6, 2: batch})
            self.assertEqual(w.words.shape, (480, 1024))

    def test_other_paths_unchanged(self):
        # Wide batches keep their frozen descriptors.
        for batch, rows, cols, name in ((9, 24, 20480, NAME), (32, 24, 20480, NAME), (9, 128, 5120, 'mtp.1.ffn.gate.weight')):
            with self.subTest(batch=batch, rows=rows):
                _, _, desc = self.plan(batch, rows, cols, name)
                for k in desc.kernels:
                    self.assertNotIn('RAPIDTT_VECTOR_GRID', dict(k.defines))
                    self.assertIn('v41_sfpu_products_', k.kernel_source)

    def test_hc_gate_rings(self):
        from rapidtt.v41 import hyper_gates
        tt = self.tt
        prefix = 'blk.0.hc_attn_'
        for batch, burst in ((1, True), (6, True), (8, True), (9, False), (32, False)):
            self.assertEqual(choose('gates', rows=batch), 'tail' if burst else 'slices')
            g = Plan(Storage(SimpleNamespace(tt=tt, cards=[self.card]), 0, 32), 0, batch, [])
            g.input = {prefix+'scale.weight': g.empty(1, 16), prefix+'base.weight': g.empty(1, 32)}.__getitem__
            # Up to eight rows the FPU program has the whole function (fpu_products.py). The rings of this program are checked for all widths.
            with patch('rapidtt.v41.fpu_products.sliced'), patch.object(hyper_gates, 'choose', always('slices')):
                hyper_gates.mixes(g, g.empty(batch, 20480), prefix, g.empty(batch, 32))
            (_, _, desc), = g.ops
            cbs = {i: (size, page) for size, ((i, dtype, page),) in desc.cbs}
            compute = desc.kernels[2]
            defines = dict(compute.defines)
            if burst:
                self.assertEqual(defines['RAPIDTT_HC_BURST'], '5')
                self.assertEqual(cbs, {0: (8192, 4096), 1: (40960, 4096), 16: (4096, 4096)})
                self.assertEqual(compute.config.unpack_to_dest_mode[:3], [tt.UnpackToDestMode.UnpackToDestFp32]*2
                                 + [tt.UnpackToDestMode.Default])
            else:
                # Wide rows keep the frozen per-tile reader and buffers.
                self.assertNotIn('RAPIDTT_HC_BURST', defines)
                self.assertEqual(cbs, {0: (16384, 4096), 16: (4096, 4096)})
                self.assertEqual(compute.config.unpack_to_dest_mode[:2], [tt.UnpackToDestMode.UnpackToDestFp32,
                                                                          tt.UnpackToDestMode.Default])
        self.assertEqual(20 % hyper_gates._BURST, 0)

    def test_grid_flag_accounting(self):
        # Receivers wait for every chunk the senders publish, X in 16-block
        # flags and W in _GRID_CHUNK-tile flags, with K a whole number of both.
        self.assertEqual(80 % sfpu_products._GRID_CHUNK, 0)
        self.assertEqual((80//4) % 4, 0)


class GridDeviceTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
    def test_grid_replay_and_timing(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        dev = device(tt, card)
        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        report = []
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                g = Graph(storage, 0, batch, [])
                self.addCleanup(g.close)
                src = g.const(np.zeros((batch, 20480), np.float32))
                outs = {}
                # Two consecutive programs of every variant: mailbox and ring
                # reuse across invocations within one trace.
                labels = ['grid', 'grid+', 'panels', 'panels+']
                for label in labels:
                    outs[label] = g.empty(batch, 32)
                    with patch.object(sfpu_products, 'choose', always(label.rstrip('+'))):
                        g.linear(src, NAME, outs[label])
                ops = list(g.ops)
                self.assertEqual(len(ops), len(labels))
                for fn, tensors, desc in ops:
                    fn(tensors, desc)
                g.capture()
                poison = host_u32(tt, np.full((batch, 32), 0xffffffff, np.uint32))
                for x in inputs(batch):
                    tt.copy_host_to_device_tensor(host_u32(tt, x.view(np.uint32)), src)
                    for out in outs.values():
                        tt.copy_host_to_device_tensor(poison, out)
                    tt.execute_trace(card, g.trace, blocking=True)
                    want = np.zeros((batch, 32), np.uint32)
                    want[:, :24] = dev.linear(NAME, x).view(np.uint32)
                    for label in labels:
                        np.testing.assert_array_equal(outs[label].cpu().to_numpy(), want, err_msg=label)
                if batch not in (1, 2, 5, 6, 7, 8):
                    continue
                # Timing: N back-to-back programs per trace, best of 5 replays.
                n = 64
                for label, op in zip(labels, ops):
                    if label.endswith('+'):
                        continue
                    trace = g.record([op]*n)
                    try:
                        tt.execute_trace(card, trace, blocking=True)
                        best = min(self._time(tt, card, trace) for _ in range(5))
                    finally:
                        tt.release_trace(card, trace)
                    report.append(f'B{batch} {label:14s} {best/n*1e6:8.2f} us/op')
                    print(report[-1], flush=True)
                # The last replay left these words.
                for label in labels:
                    np.testing.assert_array_equal(outs[label].cpu().to_numpy(), want, err_msg=label)
        print('\n'.join(['vecfast timing (host wall, trace of 64 identical programs):', *report]), flush=True)

    @unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
    def test_hc_gates_burst_exact_and_timing(self):
        import ttnn as tt
        from rapidtt.v41 import hyper_gates
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=64 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        rng = np.random.default_rng(2026)
        prefix = 'blk.0.hc_ffn_'
        weights = {prefix+'fn.weight': rng.standard_normal((24, 20480), dtype=np.float32)/64,
                   prefix+'scale.weight': np.array([1.25, -.75, 2], 'f'),
                   prefix+'base.weight': rng.standard_normal(24, dtype=np.float32)}
        specs = {k: SimpleNamespace(kind=0, shape=v.shape) for k, v in weights.items()}
        store = SimpleNamespace(tensors=specs, read=lambda name, **kw: weights[name])
        dev = SimpleNamespace(tt=tt, cards=[card], store=store, weight=weights.__getitem__)
        storage = Storage(dev, 0, 32)
        self.addCleanup(storage.close)
        report = []
        for batch in (1, 6, 8):
            with self.subTest(batch=batch):
                g = Graph(storage, 0, batch, [])
                self.addCleanup(g.close)
                h = g.const(np.zeros((batch, 20480), np.float32))
                # As chosen, with H read tile by tile, and then also with the generic product.
                gates = {k: g.empty(batch, 32) for k in ('chosen', 'tiles', 'panels')}
                hyper_gates.mixes(g, h, prefix, gates['chosen'])
                with patch.object(hyper_gates, '_BURST', 1):
                    hyper_gates.mixes(g, h, prefix, gates['tiles'])
                    with patch.object(sfpu_products, 'choose', always('panels')):
                        hyper_gates.mixes(g, h, prefix, gates['panels'])
                ops = list(g.ops)
                self.assertEqual(len(ops), 6)
                for fn, tensors, desc in ops:
                    fn(tensors, desc)
                g.capture()
                for _ in range(2):
                    x = rng.standard_normal((batch, 20480), dtype=np.float32)
                    tt.copy_host_to_device_tensor(host_u32(tt, x.view(np.uint32)), h)
                    tt.execute_trace(card, g.trace, blocking=True)
                    words = {k: v.cpu().to_numpy() for k, v in gates.items()}
                    self.assertTrue(np.isfinite(words['chosen'][:, :24].view(np.float32)).all())
                    np.testing.assert_array_equal(words['tiles'], words['chosen'])
                    np.testing.assert_array_equal(words['panels'], words['chosen'])
                n = 64
                for label, op in (('gates-burst', ops[1]), ('gates-tiles', ops[3]),
                                  ('product', ops[0]), ('product-panels', ops[4])):
                    trace = g.record([op]*n)
                    try:
                        tt.execute_trace(card, trace, blocking=True)
                        best = min(self._time(tt, card, trace) for _ in range(5))
                    finally:
                        tt.release_trace(card, trace)
                    report.append(f'B{batch} {label:14s} {best/n*1e6:8.2f} us/op')
                    print(report[-1], flush=True)
        print('\n'.join(['vecfast HC gate timing (host wall, trace of 64 identical programs):', *report]),
              flush=True)

    @staticmethod
    def _time(tt, card, trace):
        started = time.perf_counter()
        tt.execute_trace(card, trace, blocking=True)
        return time.perf_counter()-started
