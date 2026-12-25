import os
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.spec import LAYOUT
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.index_blocks import candidates, remap
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.reference_attention import candidates as reference
from rapidtt.v41.weight_stream import host_u32
from tests.test_v41_index_score import score_graph


class BlockPlanTests(unittest.TestCase):
    def check_work(self, g, op, count):
        fn, tensors, desc = op
        self.assertIs(fn, g.tt.generic_op)
        self.assertIs(tensors[0], g.ctrl)
        self.assertLess(sum(desc.cbs), 300 << 10)
        reader = desc.kernels[0]
        work = []
        for x, column in reader.runtime_args.items():
            for y, args in column.items():
                first, stride, total, *base = args
                self.assertEqual(base, [t.buffer_address() for t in tensors])
                tasks = range(first, total, stride)
                work.extend(tasks)
                if len(desc.kernels) == 3:
                    _, writer, compute = desc.kernels
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    self.assertEqual(args, writer.runtime_args[x][y])
                    self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
        if len(desc.kernels) == 2:
            other = desc.kernels[1]
            for x, column in other.runtime_args.items():
                for y, args in column.items():
                    first, stride, total, *base = args
                    self.assertEqual(args[1:], reader.runtime_args[x][y][1:])
                    work.extend(range(first, total, stride))
        self.assertEqual(sorted(work), list(range(count)))

    def test_paged_maxima_and_retained_ids(self):
        for batch in (1, 5, 8, 32):
            spec = plan(20, batch)
            g = score_graph(spec, 1)
            scores = g.empty(batch*512, 2048)
            selected = g.empty(batch, 512)
            blocks = candidates(g, scores, spec.config)
            self.assertEqual(blocks.shape, (batch, 2048))
            self.check_work(g, g.ops[0], batch*512)
            _, (_, src, maxima), _ = g.ops[0]
            self.assertIs(src, scores)
            self.assertEqual(maxima.shape, (batch*64, 2048))
            if batch <= 8:
                self.assertEqual(len(g.ops), 2)
                self.check_work(g, g.ops[-1], batch*min(32, 110//batch))
                self.assertEqual(g.ops[-1][1], [g.ctrl, maxima, blocks, g.weights['heads.sync']])
            else:
                self.check_work(g, g.ops[-1], batch)
                _, (_, *groups, dst), _ = g.ops[-1]
                self.assertIs(dst, blocks)
                self.assertEqual(len({t.buffer_address() for t in groups}), 4)
                self.assertTrue(all(t.shape == (batch, 512) for t in groups))
                # All but the final group mask their winners before the next tree.
                masks = [op for op in g.ops[1:-1] if op[1][-1] is maxima]
                self.assertEqual([op[1][1] for op in masks], groups[:-1])
                for mask in masks:
                    self.check_work(g, mask, batch*32)
            retained = dict(g.locals)
            for layer in (24, 28, 32, 36):
                remap(g, selected, blocks, plan(layer, batch).config)
                self.check_work(g, g.ops[-1], batch)
                self.assertEqual(g.ops[-1][1], [g.ctrl, selected, blocks])
            self.assertEqual(g.locals, retained)
            g.tt.generic_op.assert_not_called()

    def test_reject_wrong_pitch_paired_prefix_or_id_width(self):
        spec = plan(20, 1)
        g = score_graph(spec, 1)
        with self.assertRaises(ValueError):
            candidates(g, g.empty(1, LONG_CONTEXT), spec.config)
        with self.assertRaises(ValueError):
            candidates(g, g.empty(512, 2048), plan(2, 1).config)
        with self.assertRaises(ValueError):
            remap(g, g.empty(1, 512), g.empty(1, 16384), spec.config)
        with self.assertRaises(ValueError):
            remap(g, g.empty(1, 2048), g.empty(1, 2048), spec.config)
        self.assertFalse(g.ops)
        self.assertFalse(g.locals)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires a free Blackhole device')
class BlockDeviceTests(unittest.TestCase):
    def test_replay_candidates_and_absolute_positions(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), LAYOUT.layer_rank(20), 1)
        storage.context = LONG_CONTEXT
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        for batch, starts in ((1, [16384, 16385, LONG_CONTEXT, 16384]),
                              (6, [65533, 199995, 262141]),
                              (8, [16383, 212989, LONG_CONTEXT-7, 16385, 1])):
            g = Graph(storage, 0, batch, [])
            slots = [0]*batch
            g.ctrl = g.const(controls(range(batch), slots, LONG_CONTEXT))
            scores, selected = g.empty(batch*512, 2048), g.empty(batch, 512)
            blocks = candidates(g, scores, plan(20, batch).config)
            remap(g, selected, blocks, plan(24, batch).config)
            try:
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                g.capture()
                for start in starts:
                    with self.subTest(batch=batch, first_visible=start):
                        lengths = range(start, start+batch)
                        ctrl = controls([n-1 for n in lengths], slots, LONG_CONTEXT)
                        values = np.full((batch, LONG_CONTEXT), 1.e6, 'f')
                        blank = np.full((batch, 2048), 0xffffffff, 'I')
                        compact = np.full((batch, 512), 0xffffffff, 'I')
                        expected, absolute = blank.copy(), compact.copy()
                        for r, n in enumerate(lengths):
                            live = values[r, :n]
                            last = (n-1)//8*8
                            if r == 5 and n > 17000:
                                # More than 2048 older +inf ties. FLT_MAX must
                                # lose to every +inf, and the latest still wins.
                                live.fill(np.inf)
                                live[:512] = np.finfo('f').max
                                live[last:] = -np.inf
                                keys = np.r_[512:512+2047*8, last:n]
                            elif n == 16385 or r == 1:
                                # All -inf or NaN, including raw retired bits.
                                live.fill(-np.inf)
                                live[::2] = np.nan
                                live.view('I')[1::4] = 0xffffffff
                                keys = reference(np.where(np.isnan(live), -np.inf, live))
                            else:
                                if r == 4:
                                    live.fill(0.)
                                    live[::2] = -0.
                                elif r % 4 == 3:
                                    live[:] = rng.standard_normal(n, dtype='f')
                                    if r == 3:
                                        live[::8] = np.nan
                                else:
                                    # Close FP32 scores with one BF16 prefix.
                                    live[:] = (0x3f800000 + rng.integers(0, 4096, n, dtype='I')).view('f')
                                    if r % 4 == 2:
                                        live *= -1
                                # Pin even a full block with the worst scores.
                                live[last:] = -1.e5
                                keys = reference(np.where(np.isnan(live), -np.inf, live))
                            if n > 16384:
                                expected[r] = keys[::8]//8
                            if n > 512:
                                compact[r] = np.linspace(0, len(keys)-1, 512, dtype='I')
                                absolute[r] = keys[compact[r]]
                        inputs = (ctrl, values.reshape(-1, 2048), blank, compact)
                        host = [host_u32(tt, a.view('I')) for a in inputs]
                        for source, dst in zip(host, (g.ctrl, scores, blocks, selected)):
                            tt.copy_host_to_device_tensor(source, dst)
                        tt.execute_trace(card, g.trace, blocking=False)
                        np.testing.assert_array_equal(blocks.cpu().to_numpy(), expected)
                        np.testing.assert_array_equal(selected.cpu().to_numpy(), absolute)
            finally:
                g.close()
