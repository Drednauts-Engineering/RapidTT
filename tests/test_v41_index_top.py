from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.index_top import top512
from rapidtt.v41.kv_plan import LONG_CONTEXT, plan
from rapidtt.v41.reference_attention import best
from rapidtt.v41.weight_stream import host_u32
from tests.v41_graph import Plan


def geometry(layer, mode, batch):
    spec = plan(layer, batch)
    capacity = {'full': spec.capacity, 'subset': 16384, 'blocks': 131072}[mode]
    return spec.config, capacity


class TreePlanTests(unittest.TestCase):
    def graph(self, batch):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBDescriptor.side_effect = lambda size, cores, formats: size
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 1)
        storage.context = LONG_CONTEXT
        return Plan(storage, 0, batch, [])

    def test_bounded_reuse_and_aligned_pages(self):
        for batch in (1, 32):
            g = self.graph(batch)
            ids = g.empty(batch, 512)
            for layer, mode in [(20, 'full'), (2, 'full'), *[(20, 'blocks')]*4, (24, 'subset')]:
                config, capacity = geometry(layer, mode, batch)
                scores = g.empty(batch*capacity//2048, 2048)
                start = len(g.ops)
                top512(g, scores, ids, config, mode)
                scratch = sum(buf.shape[0]*buf.shape[1]*4 for buf in g.locals.values())
                self.assertLessEqual(scratch, batch*(256 << 10))
                ops = g.ops[start:]
                self.assertIs(ops[0][1][1], scores)
                self.assertIs(ops[-1][1][2], ids)
                # Only one full scan. The two stable-selection passes may each
                # reread at most 512 groups of 64 scores from the original plane.
                reads = [desc.kernels[0].runtime_args[0][0][2] for _, tensors, desc in ops
                         if tensors[1] is scores]
                self.assertEqual(reads[0], scores.shape[0])
                fused = mode == 'subset'
                if mode == 'full':
                    self.assertLessEqual(sum(reads[1:]), 2*batch*16)
                elif fused:
                    # One program per subset: the eight leaves stay in L1 between its passes.
                    self.assertEqual((reads, len(ops)), ([scores.shape[0]], 1))
                else:
                    self.assertEqual(reads, [scores.shape[0]]*2)
                for fn, tensors, desc in ops:
                    self.assertIs(fn, g.tt.generic_op)
                    self.assertIs(tensors[0], g.ctrl)
                    self.assertIsNot(tensors[1], tensors[2])
                    if fused:
                        *tensors, box = tensors
                        self.assertIs(box, g.weights['links.cast'])      # L1 mailbox, not a DRAM page
                        self.assertEqual(tensors, [g.ctrl, scores, ids])
                    self.assertTrue(all(t.shape[1]*4 % 64 == 0 for t in tensors))
                    self.assertTrue(all(n % 64 == 0 for n in desc.cbs))
                    self.assertLess(sum(desc.cbs), 300 << 10)
                    reader, writer, compute = desc.kernels
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    pages = []
                    for x, column in reader.runtime_args.items():
                        for y, args in column.items():
                            self.assertEqual(args, writer.runtime_args[x][y])
                            first, stride, count = args[:3]
                            tasks = range(first, count, stride)
                            self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
                            pages.extend(tasks)
                    self.assertEqual(sorted(pages), list(range(count)))
                    if fused:
                        self.assertEqual(count, scores.shape[0])       # one leaf per score page
                    elif tensors[2].shape[1] == 2048:
                        # Each score page writes 32 consecutive group maxima.
                        self.assertEqual(count, scores.shape[0])
                        self.assertLessEqual(count*32, tensors[2].shape[0]*2048)
                    else:
                        self.assertLessEqual(count, tensors[2].shape[0])
            g.tt.generic_op.assert_not_called()

    def test_reject_mismatched_score_pages(self):
        g = self.graph(5)
        ids = g.empty(5, 512)
        for layer, mode in ((2, 'full'), (20, 'full'), (20, 'blocks'), (24, 'subset')):
            config, capacity = geometry(layer, mode, 5)
            with self.assertRaises(ValueError):
                top512(g, g.empty(5, capacity), ids, config, mode)
            with self.assertRaises(ValueError):
                top512(g, g.empty(5*capacity//2048, 2048), g.empty(5, 2048), config, mode)
        self.assertFalse(g.ops)
        self.assertFalse(g.locals)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class TreeDeviceTests(unittest.TestCase):
    def test_replay_exact_stable_ids(self):
        import ttnn as tt
        from rapidtt.v41.executor import controls

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 1)
        storage.context = LONG_CONTEXT
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        for layer, mode, batch, starts in (
            (20, 'full', 4, [509, LONG_CONTEXT-4, 32766, 32768, 32830, 2046, 8190, 510]),
            (2, 'full', 4, [0, 1022, 4095, LONG_CONTEXT-4, 65534, 65537, 0]),
            (24, 'subset', 32, [500, 16369, LONG_CONTEXT-32, 0]),
            (20, 'blocks', 4, [16382, LONG_CONTEXT-4, 16385, 0]),
            (20, 'full', 1, [512, 2048, LONG_CONTEXT-1, 511]),
        ):
            config, capacity = geometry(layer, mode, batch)
            g = Graph(storage, 0, batch, [])
            slots = [0]*batch
            g.ctrl = g.const(controls(range(batch), slots, LONG_CONTEXT))
            scores = g.empty(batch*capacity//2048, 2048)
            ids = g.empty(batch, 512)
            top512(g, scores, ids, config, mode)
            try:
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                g.capture()
                for start in starts:
                    with self.subTest(layer=layer, mode=mode, batch=batch, start=start):
                        ctrl = controls(range(start, start+batch), slots, LONG_CONTEXT)
                        values = np.full((batch, capacity), np.inf, 'f')
                        sentinel = np.full((batch, 512), 0xffffffff, 'I')
                        expected = sentinel.copy()
                        for row in range(batch):
                            n = (start+row+1)//(2 if layer == 2 else 1)
                            if mode == 'blocks':
                                n = (n+7)//8 if n > 16384 else 0
                            elif mode == 'subset' and n > 16384:
                                n -= ((n+7)//8-2048)*8
                            if n <= 512:
                                continue
                            live = values[row, :n]
                            # Poison all unreachable slots, including the last DMA line.
                            if mode == 'full' and n == 32769:
                                # A stale +inf in the final partial group must not
                                # evict the 512th real winner in an earlier group.
                                live.fill(-np.inf)
                                live[63::64] = 1.
                            elif mode == 'full' and n == 32831:
                                # Keep every winner in the same few late groups.
                                live.fill(-1.)
                                live[-512:] = 0.
                            elif mode == 'full' and n == 32832:
                                # 513 equally good groups. Precisely the last loses.
                                live.fill(-1.)
                                live[::64] = 0.
                            elif row % 4 == 0:
                                live.fill(0.)
                                live[::2] = -0.
                                live[np.linspace(1, n-1, 387, dtype=int)] = 2.
                            elif row % 4 == 1:
                                live[:] = (0x3f800000+np.arange(n, dtype='I')).view('f')
                            elif row % 4 == 2:
                                live.fill(-np.inf)
                                live[::3] = np.nan
                                # Three rounds of retired blocks, or ordinary NaNs
                                # in a score plane. The valid cutoff is -inf.
                                live.view('I')[:1536] = 0xffffffff
                                live[-1] = np.inf
                            else:
                                live[:] = rng.integers(-8, 9, n)
                                live[:4] = [-np.nan, -np.inf, np.nan, np.inf]
                            ranked = np.where(np.isnan(live), -np.inf, live)
                            if mode == 'blocks':
                                valid = np.flatnonzero(live.view('I') != 0xffffffff)
                                expected[row] = valid[best(ranked[valid], 512)]
                            else:
                                expected[row] = best(ranked, 512)
                        inputs = (ctrl, values.reshape(-1, 2048), sentinel)
                        src = [host_u32(tt, a.view('I')) for a in inputs]
                        for data, dst in zip(src, (g.ctrl, scores, ids)):
                            tt.copy_host_to_device_tensor(data, dst)
                        tt.execute_trace(card, g.trace, blocking=False)
                        np.testing.assert_array_equal(ids.cpu().to_numpy(), expected)
            finally:
                g.close()


class DecodeTree(unittest.TestCase):
    """One owner card. Check final absolute IDs, including the remap of all eight live leaves."""
    def setUp(self):
        from rapidtt.v41 import kv_plan
        from tests.on_cards import cards
        self.cards = cards()
        self.addCleanup(self.cards.close)
        self.addCleanup(kv_plan.configure, kv_plan.SLOTS, kv_plan.SLOT_CONTEXT)
        kv_plan.configure(8, 131072)
        self.storage = Storage(SimpleNamespace(tt=self.cards.tt, cards=[self.cards.mesh]), 0, 8)
        self.addCleanup(self.storage.close)

    def check(self, layer, positions, ties=False):
        from rapidtt.v41.executor import controls
        from rapidtt.nn.rows import everywhere
        from tests.v41_graph import execute
        from tools.measure.programs import Listener
        mode = 'subset' if layer == 24 else 'full'
        rows = len(positions)
        config, width = geometry(layer, mode, rows)
        g = Graph(self.storage, 0, rows, [])
        self.addCleanup(g.close)
        g.ctrl = g.const(controls(positions, range(rows), LONG_CONTEXT))
        scores = np.full((rows, width), np.inf, 'f')
        sentinel = np.full((rows, 512), 0xffffffff, 'I')
        expected, blocks = sentinel.copy(), np.zeros((rows, 2048), 'I')
        rng = np.random.default_rng(1017)
        for row, pos in enumerate(positions):
            count = (pos+1)//(2 if layer == 2 else 1)
            if count <= 512:
                continue
            n = count if count <= width else width - (-count % 8)
            live = scores[row, :n]
            live[:] = rng.standard_normal(n, 'f')
            if ties:
                live[:] = rng.integers(-4, 5, n)
                if row % 3 == 0:
                    live.fill(-np.inf)
                    live[1::2] = np.nan
                elif row % 3 == 1:
                    live.fill(0.)
                    live[::2] = -0.
                live[-1] = np.inf
            ids = best(np.where(np.isnan(live), -np.inf, live), 512)
            if count > width:
                blocks[row] = np.linspace(0, (count-1)//8, 2048, dtype='I')
                ids = blocks[row, ids//8]*8 + ids%8
            expected[row] = ids
        scores = g.const(scores.reshape(-1, 2048))
        remap = g.const(blocks) if mode == 'subset' else None
        out = g.const(sentinel)
        times = everywhere(self.cards, 32)
        top512(g, scores, out, dict(config, RAPIDTT_TREE_STAMPS=times.buffer_address()), mode, remap=remap)
        self.assertEqual(len(g.ops), 2 if remap is not None or rows > 6 else 1)
        if os.getenv('RAPIDTT_SIMULATED'):
            execute(g)
        else:
            with Listener(self.cards) as listener:
                execute(g)
            (steps,), names = listener.rows()
            for number, start, end in steps:
                print(f'{names[number]} {(end-start)/1350:.2f} us')
            log = times.cpu().to_numpy().reshape(110, 2, 16)
            rel = (log-log[:, :1, :1]).view('i').astype(float)
            rel -= rel[:, :, :1].min(1)[:, None]
            us = np.where(log, rel/1350, np.nan)
            last = np.nanargmax(us)//32
            print(f'Layer {layer}, positions {positions}, last core {last}')
            for side, name in enumerate(('NCRISC', 'BRISC')):
                for key, at in (('last', us[last, side]), ('max', np.where(log[:, side], us[:, side], -1).max(0))):
                    print(name, key, ' '.join(f'{i}:{x:.2f}' for i, x in enumerate(at) if x >= 0), flush=True)
        if not os.getenv('TT_METAL_MOCK_CLUSTER_DESC_PATH'):
            np.testing.assert_array_equal(out.cpu().to_numpy(), expected)
        if remap is not None:
            g.ops.clear()
            old = g.const(sentinel)
            with patch('rapidtt.v41.index_top.choose', return_value='levels'):
                top512(g, scores, old, config, mode, remap=remap)
            self.assertEqual(len(g.ops), 6)
            execute(g)
            if not os.getenv('TT_METAL_MOCK_CLUSTER_DESC_PATH'):
                np.testing.assert_array_equal(old.cpu().to_numpy(), expected)

    def test_subset(self):
        for first in 2299, 65531:
            self.check(24, list(range(first, first+6)))
        self.check(24, [511, 512, 2047, 2048, 5001, 8888, 16383, 65538], ties=True)
        self.check(24, [24578], ties=True)

    def test_long_leaves(self):
        from rapidtt.v41 import kv_plan
        kv_plan.configure(8, LONG_CONTEXT)
        # Switch between one and two leaves of group maxima. Every leaf must restore
        # absolute IDs, even when all the winning keys have equal scores.
        self.check(2, list(range(199994, 200000)))
        # Partitions can span two pages of maxima and can be empty at the tail.
        self.check(20, [32768, 50123, 147457, 200000, 745123, LONG_CONTEXT-1])
        self.check(20, [32768, 65536, 131071, 131072, 199999, LONG_CONTEXT-1], ties=True)
        self.check(20, [1149, 32768, 50123, 513, 147457, 200000, 2047, LONG_CONTEXT-1])
        self.check(2, [65537, 199999, 100, 65536, LONG_CONTEXT-1, 40000, 131072], ties=True)

    def test_one_leaf(self):
        self.check(2, list(range(2299, 2305)))
        # 512 (inactive), 513 to 2048 (one leaf), then two and many leaves in the same launch.
        self.check(2, [1023, 1025, 2047, 4095, 4097, 8201], ties=True)
        self.check(20, [1149, 1500, 2047, 2048], ties=True)
        self.check(20, [513, 1777])
        self.check(2, list(range(2299, 2307)))
        self.check(2, [1023, 1025, 2047, 4095, 4097, 8201, 33333, 65535], ties=True)
        self.check(20, [4095, 1500, 511, 2048, 20000, 2047, 512], ties=True)
