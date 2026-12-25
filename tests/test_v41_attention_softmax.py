from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41.attention_softmax import softmax
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32, tile_rows
from tests.v41_graph import Plan


# Position, live columns. Cross face, tile, packed register and selection boundaries.
CASES = (
    (0, ((0, 1), (15, 16), (16, 17), (30, 31), (31, 32), (32, 33), (126, 127), (127, 128))),
    (1024, ((0, 1), (21, 33), (85, 129), (169, 213), (255, 256), (767, 512), (1021, 639), (1023, 640))),
    (2048, ((0, 2), (15, 32), (64, 130), (127, 256), (128, 257), (384, 513), (510, 639), (2047, 640))),
)


def config(prefix):
    return {'RAPIDTT_ATTN_CONTEXT': '2048', 'RAPIDTT_ATTN_PREFIX': str(prefix),
            'RAPIDTT_TILED_CHUNKS': '20' if prefix else '4', 'RAPIDTT_TILED_PITCH': '20'}


class SoftmaxPlanTests(unittest.TestCase):
    def test_in_place_head_coverage(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        tt.CBDescriptor.side_effect = lambda size, cores, formats: size
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 32)
        storage.context = 2048
        for batch in (1, 8, 32):
            for prefix, _ in CASES:
                g = Plan(storage, 0, batch, [])
                sink, p = g.empty(1, 64), g.empty(batch*2*20, 1024)
                softmax(g, sink, p, config(prefix))
                (_, tensors, desc), = g.ops
                self.assertEqual(tensors, [g.ctrl, sink, p])
                self.assertLess(sum(desc.cbs), 300 << 10)
                reader, writer, compute = desc.kernels
                self.assertTrue(compute.config.fp32_dest_acc_en)
                self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                heads = []
                for x, row in reader.runtime_args.items():
                    for y, args in row.items():
                        self.assertEqual(args, writer.runtime_args[x][y])
                        first, step, total, *base = args
                        self.assertEqual(base, [t.buffer_address() for t in tensors]+[g.slots])
                        tasks = range(first, total, step)
                        self.assertEqual(compute.runtime_args[x][y], [len(tasks)])
                        heads.extend(4*i+h for i in tasks for h in range(4))
                self.assertEqual(sorted(heads), list(range(batch*64)))
        tt.generic_op.assert_not_called()


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class SoftmaxDeviceTests(unittest.TestCase):
    def test_stable_sink_and_mask_on_replay(self):
        import ttnn as tt
        from rapidtt.v41.executor import controls
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 32)
        storage.context = 2048
        rng = np.random.default_rng(1017)
        sinks = np.linspace(-4, 8, 64, dtype='f')
        sinks[::4] -= 1024
        sinks[1::4] += 1024
        for prefix, cases in CASES:
            with self.subTest(prefix=prefix):
                g = Graph(storage, 0, len(cases), [])
                self.addCleanup(g.close)
                p = g.empty(g.batch*2*20, 1024)
                softmax(g, g.const(sinks[None]), p, config(prefix))
                for schedule in (cases, cases[::-1]):
                    positions, lengths = zip(*schedule)
                    ctrl = controls(positions, range(g.batch), 2048)
                    dots = rng.standard_normal((g.batch, 64, 640), dtype='f')
                    dots[:, ::4] -= 1024  # All visible logits and their sinks underflow without a max shift.
                    dots[:, 2::4] = 0
                    for row, n in zip(dots, lengths):
                        row[3::4, n-1] = 1000
                        row[::2, n:] = 1e6
                        row[1::2, n:] = np.nan
                    dots *= np.float32(np.sqrt(512))
                    faces = dots.reshape(g.batch, 2, 2, 16, 20, 2, 16).transpose(0, 1, 4, 2, 5, 3, 6)
                    tiles = np.ascontiguousarray(faces).reshape(-1, 1024).view('I')
                    tt.copy_host_to_device_tensor(host_u32(tt, ctrl), g.ctrl)
                    tt.copy_host_to_device_tensor(host_u32(tt, tiles), p)
                    if g.trace is None:
                        for fn, tensors, desc in g.ops:
                            fn(tensors, desc)
                        g.capture()
                        tt.copy_host_to_device_tensor(host_u32(tt, tiles), p)
                    tt.execute_trace(card, g.trace, blocking=False)
                    result = p.cpu().to_numpy().view('f').reshape(g.batch, 2, 20, 1024)
                    for row, groups, n in zip(dots, result, lengths):
                        actual = np.vstack([tile_rows(t, 32, 32) for t in groups])
                        logits = np.column_stack((row[:, :n].astype('d')/np.sqrt(512), sinks))
                        probs = np.exp(logits-logits.max(axis=1, keepdims=True))
                        probs /= probs.sum(axis=1, keepdims=True)
                        np.testing.assert_allclose(actual[:, :n], probs[:, :-1], rtol=5e-4, atol=1e-7)
                        end = ((n+31)//32)*32
                        np.testing.assert_array_equal(actual[:, n:end].view('I'), 0)
                        np.testing.assert_array_equal(actual[:, end:].view('I'), row[:, end:].view('I'))
