from collections import defaultdict
import os
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rapidtt.spec import LAYOUT
from rapidtt.v41 import chunk_router
from rapidtt.v41.chunk_run import IMAGE
from rapidtt.v41.expert_router import route, select
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_experts import route as cpu_route
from rapidtt.v41.weight_stream import host_u32
from tests.test_v41_draft_experts import Mover
from tests.v41_graph import Plan


class RoutePlanTests(unittest.TestCase):
    def graph(self, batch):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 32)
        g = Plan(storage, 0, batch, [])
        g.input = Mock(return_value=g.empty(1, 384))
        return g

    @patch('rapidtt.v41.fpu_products.sliced')
    def test_projection_and_fp32_rows(self, sliced):
        for batch in (1, 7, 16):
            g = self.graph(batch)
            x, dst = g.empty(batch, 5120), g.empty(batch, 32)
            for layer in (2, 19):
                g.layer = layer
                route(g, x, dst, 'slices')
                fn, edges, desc = g.ops[-1]
                logits, bias, out = edges
                self.assertEqual(logits.shape, (batch, 384))
                self.assertIs(out, dst)
                self.assertIs(bias, g.input.return_value)
                g.input.assert_called_with(f'blk.{layer}.exp_probs_b.bias')
                sliced.assert_called_with(g, x, f'blk.{layer}.ffn_gate_inp.weight', logits, 384, 5120)
                self.assertIs(fn, g.tt.generic_op)
                reader, writer, compute = desc.kernels
                self.assertTrue(compute.config.fp32_dest_acc_en)
                self.assertIs(compute.config.math_fidelity, g.tt.MathFidelity.HiFi4)
                self.assertIs(compute.config.unpack_to_dest_mode[0], g.tt.UnpackToDestMode.UnpackToDestFp32)
                rows = []
                for i, column in reader.runtime_args.items():
                    for j, args in column.items():
                        self.assertEqual(args, writer.runtime_args[i][j])
                        first, stride, end, *base = args
                        self.assertEqual(base, [t.buffer_address() for t in edges])
                        owned = range(first, end, stride)
                        self.assertEqual(compute.runtime_args[i][j], [len(owned)])
                        rows.extend(owned)
                self.assertEqual(sorted(rows), list(range(batch)))
            self.assertIs(g.ops[0][1][0], g.ops[1][1][0])
            g.tt.generic_op.assert_not_called()

    @patch('rapidtt.v41.fpu_products.project')
    def test_the_rest_runs_behind_the_product(self, project):
        g = self.graph(6)
        g.layer = 2
        x, dst = g.empty(6, 5120), g.empty(6, 32)
        for kernel in ('sends', 'tail'):
            route(g, x, dst, kernel)
            project.assert_called_with(g, x, 'blk.2.ffn_gate_inp.weight', dst, 384, 5120, tail=(g.input.return_value,))
        self.assertFalse(g.ops)

    def test_invalid_edges_are_rejected_before_append(self):
        g = self.graph(7)
        x, dst = g.empty(7, 5120), g.empty(7, 32)
        for cols, rows, words in ((383, 1, 32), (384, 7, 32), (384, 1, 16)):
            with self.assertRaises(ValueError):
                select(g, g.empty(7, cols), g.empty(rows, 384), g.empty(7, words))
        with self.assertRaises(ValueError):
            route(g, g.empty(7, 512), dst, 'tail')
        g.input.return_value = g.empty(1, 512)
        with self.assertRaises(ValueError):
            route(g, x, dst, 'tail')
        self.assertFalse(g.ops)


class ChunkRows:
    """Rows of a chunk of a prompt: text, images, and rows behind its end. SLOTS stands for no slot."""
    SLOTS = 8

    def __init__(self, rows, seed=1214):
        rng = np.random.default_rng(seed)
        self.logits = rng.standard_normal((rows, 384), 'f')*2
        self.biases = [rng.standard_normal((1, 384), 'f') for _ in chunk_router.BIASES]
        self.image, self.dead = rng.random(rows) < .4, np.arange(rows) >= rows-rows//5
        self.control = rng.integers(0, 1 << 20, (rows, 256), np.uint32)     # the router reads two words
        self.control[:, 1] = np.where(self.dead, self.SLOTS, 3)
        self.control[:, IMAGE] = self.image

    def check(self, info):
        """The packets of the router: as the CPU has them, with the bias for each row."""
        ids, weights = zip(*(cpu_route(z[None], self.biases[int(i)]) for z, i in zip(self.logits, self.image)))
        np.testing.assert_array_equal(info[:, :6], np.concatenate(ids))
        np.testing.assert_allclose(info[:, 6:12].view('f'), np.concatenate(weights), rtol=4.e-6, atol=1.e-7)
        np.testing.assert_array_equal(info[:, 12], 0)
        np.testing.assert_array_equal(info[:, 13], self.dead)
        np.testing.assert_array_equal(info[:, 14:], 0)


@unittest.skipUnless(shutil.which('c++'), 'needs a C++ compiler')
class ChunkMoverTests(unittest.TestCase):
    def test_every_row_gets_the_bias_of_its_kind(self):
        """Both data movers as chunk_router.select builds them, and the CPU in place of the selection between them."""
        def word(vector):                       # v41_expert_router_row.hpp, first_word
            return vector//2*64 + vector % 2
        folder = self.enterContext(tempfile.TemporaryDirectory())
        reader, writer = (Mover(folder, 'v41_expert_router_io', side, HW_ROUTE_DEAD=1, HW_ROUTE_SLOTS=ChunkRows.SLOTS) for side in (0, 1))
        rows, workers = 60, 11
        chunk = ChunkRows(rows)
        self.assertTrue(chunk.image[~chunk.dead].any() and not chunk.image[~chunk.dead].all())
        info = np.full((rows, 32), 0xabababab, np.uint32)
        bias, image_bias = (b.view('I') for b in chunk.biases)
        tensors = chunk.logits.view('I'), bias, info, chunk.control, image_bias
        for first in range(workers):
            mine = np.arange(first, rows, workers)
            tiles = np.zeros((len(mine), 1024), np.uint32)
            reader(*tensors, pages=tiles, tasks=rows, first=first, stride=workers)
            np.testing.assert_array_equal(tiles[:, :384], chunk.logits[mine].view('I'))
            np.testing.assert_array_equal(tiles[:, 512:896], np.where(chunk.image[mine, None], image_bias, bias))
            chosen = np.zeros_like(tiles)
            for tile, out in zip(tiles.view('f'), chosen):
                (ids,), (weights,) = cpu_route(tile[None, :384], tile[None, 512:896])
                for i, expert in enumerate(ids[::-1]):          # the writer sorts them
                    out[word(i)] = expert
                out[512+ids] = weights.astype('f').view('I')
            writer(*tensors, pages=chosen, tasks=rows, first=first, stride=workers)
        chunk.check(info)


def cases(batch):
    zeros = np.zeros((batch, 384), 'f')
    bias = np.zeros((1, 384), 'f')
    tied = zeros.copy()
    tied[0, [9, 12, 41, 319, 380]] = 2
    tied[0, [48, 82, 250, 301]] = 4
    promoted = bias.copy()
    promoted[0, 360] = 10
    yield 'boundary tie, unbiased weights', tied, promoted
    # Adjacent negative ranks separated by one FP32 bias ulp; truncating
    # the rank to fit an ID in the low bits would select the wrong end.
    close = (0x3f800000+np.arange(384, dtype='I')[::-1]).view('f')
    yield 'negative ranks', zeros, -close[None]
    yield 'all tied', zeros, bias
    yield 'epsilon', np.full_like(zeros, -90.), bias
    yield 'underflow', np.full_like(zeros, -1000.), bias
    rng = np.random.default_rng(1017)
    mixed = rng.standard_normal(zeros.shape, dtype='f')*6
    mixed[0, [0, 15, 16, 63, 64, 255, 383]] = [-1000, -50, -6, 0, 15, 100, 1000]
    offsets = rng.standard_normal(bias.shape, dtype='f')
    yield 'mixed', mixed, offsets
    bad = mixed.copy()
    bad[::3, 383] = -np.inf
    bad[1::5, 7] = np.inf
    bad[2::7, 96] = np.nan
    yield 'invalid logits', bad, offsets
    bad_bias = bias.copy()
    bad_bias[0, 271] = -np.inf
    yield 'invalid bias', mixed, bad_bias
    yield 'valid again', mixed, offsets


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class RouteDeviceTests(unittest.TestCase):
    def test_selection_on_trace_replay(self):
        import ttnn as tt

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 32)
        self.addCleanup(storage.close)
        for batch in (1, 32):
            g = Graph(storage, 0, batch, [])
            self.addCleanup(g.close)
            logits = g.const(np.zeros((batch, 384), 'f'))
            bias = g.const(np.zeros((1, 384), 'f'))
            dst = g.empty(batch, 32)
            select(g, logits, bias, dst)
            for fn, edges, desc in g.ops:
                fn(edges, desc)
            g.capture()
            sentinel = np.full((batch, 32), 0xffffffff, 'I')
            for case, values, offsets in cases(batch):
                with self.subTest(batch=batch, case=case):
                    src = [host_u32(tt, a.view('I')) for a in (values, offsets, sentinel)]
                    for data, dest in zip(src, (logits, bias, dst)):
                        tt.copy_host_to_device_tensor(data, dest)
                    tt.execute_trace(card, g.trace, blocking=False)
                    words = dst.cpu().to_numpy()
                    valid = np.isfinite(values).all(axis=1) & np.isfinite(offsets).all()
                    np.testing.assert_array_equal(words[:, 12], ~valid)
                    np.testing.assert_array_equal(words[~valid, :12], 0)
                    np.testing.assert_array_equal(words[:, 13:], 0)
                    if valid.any():
                        ids, weights = cpu_route(values[valid], offsets)
                        np.testing.assert_array_equal(words[valid, :6], ids)
                        np.testing.assert_allclose(words[valid, 6:12].view('f'), weights,
                                                   rtol=4.e-6, atol=1.e-7)

    def test_rows_of_a_chunk(self):
        """The router of the chunked prefill: text and images in one chunk, and rows behind its end."""
        import ttnn as tt

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, ChunkRows.SLOTS)
        self.addCleanup(storage.close)
        chunk = ChunkRows(1024)
        g = Graph(storage, 0, 1024, [])
        self.addCleanup(g.close)
        g.panel_views = True                       # the control rows are a part of a larger buffer
        g.ctrl_view = g.const(np.tile(chunk.control, (LAYOUT.shards, 1)))
        for name, bias in zip(chunk_router.BIASES, chunk.biases):
            g.weights[f'blk.0.{name}.bias'] = g.const(bias)
        logits, info = g.const(chunk.logits), g.empty(1024, 32)
        chunk_router.select(g, logits, info)
        for replay in range(2):
            tt.copy_host_to_device_tensor(host_u32(tt, np.full((1024, 32), 0xffffffff, 'I')), info)
            for fn, edges, desc in g.ops:
                fn(edges, desc)
            chunk.check(info.cpu().to_numpy())
