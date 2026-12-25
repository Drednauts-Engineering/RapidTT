from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.greedy import VOCAB, select, status
from rapidtt.v41.weight_stream import host_u32
from tests.v41_graph import Plan


class SamplePlanTests(unittest.TestCase):
    def graph(self, batch):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        return Plan(Storage(SimpleNamespace(tt=tt, cards=[card]), 1, 32), 0, batch, [])

    def test_deferred_fp32_graph_and_output_pages(self):
        for batch in (1, 17, 32):
            g = self.graph(batch)
            for op, src, shape in ((select, g.alloc(batch, VOCAB, g.tt.float32), (1, batch)),
                                   (status, g.empty(batch, 20480), (batch, 16))):
                start = len(g.ops)
                result = op(g, src)
                self.assertEqual(result.shape, shape)
                self.assertIs(result.dtype, g.tt.uint32)
                self.assertIs(g.ops[start][1][0], src)
                self.assertIs(g.ops[-1][1][-1], result)
                for fn, tensors, desc in g.ops[start:]:
                    self.assertIs(fn, g.tt.generic_op)
                    reader, writer, compute = desc.kernels
                    self.assertTrue(compute.config.fp32_dest_acc_en)
                    self.assertIs(compute.config.unpack_to_dest_mode[0], g.tt.UnpackToDestMode.UnpackToDestFp32)
                    tasks = []
                    for x, column in reader.runtime_args.items():
                        for y, args in column.items():
                            self.assertEqual(args, writer.runtime_args[x][y])
                            first, step, count, *base = args
                            self.assertEqual(base, [t.buffer_address() for t in tensors])
                            work = range(first, count, step)
                            self.assertEqual(compute.runtime_args[x][y], [len(work)])
                            tasks.extend(work)
                    self.assertEqual(sorted(tasks), list(range(count)))
                self.assertEqual(count, batch)
            g.tt.generic_op.assert_not_called()

    def test_reject_wrong_pitch_or_precision(self):
        g = self.graph(3)
        for op, x in ((select, g.empty(3, VOCAB-16)), (select, g.bf16(3, VOCAB)),
                      (select, g.empty(VOCAB//32, 3*32)), (status, g.empty(3, 5120))):
            with self.assertRaises(ValueError):
                op(g, x)
        self.assertFalse(g.ops)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class SampleDeviceTests(unittest.TestCase):
    def test_exact_ids_and_prefill_status_on_replay(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 1, 32)
        self.addCleanup(storage.close)
        rng = np.random.default_rng(1017)
        limit = np.finfo(np.float32)
        for batch in (1, 17, 32):
            with self.subTest(batch=batch):
                g = Graph(storage, 0, batch, [])
                x = np.zeros((batch, VOCAB), 'f')
                h = np.zeros((batch, 20480), 'f')
                logits = tt.Tensor(x, tt.float32).to(card)
                hidden = g.const(h)
                ids, flags = select(g, logits), status(g, hidden)
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                g.capture()

                def replay():
                    dirty = np.full((batch, 16), 123, 'I')
                    hosts = tt.Tensor(x, tt.float32), host_u32(tt, h.view('I')), host_u32(tt, dirty)
                    for host, device in zip(hosts, (logits, hidden, flags)):
                        tt.copy_host_to_device_tensor(host, device)
                    tt.execute_trace(card, g.trace, blocking=False)
                    expected = x.argmax(1).astype('I')
                    expected[~np.isfinite(x).all(1)] = 0xffffffff
                    bad = np.zeros((batch, 16), 'I')
                    bad[~np.isfinite(h).all(1), 0] = 0xffffffff
                    np.testing.assert_array_equal(ids.cpu().to_numpy(), expected[None])
                    np.testing.assert_array_equal(flags.cpu().to_numpy(), bad)

                try:
                    x.fill(-limit.max)
                    x[0, -1] = -1
                    h[:, ::2], h[:, 1::2] = limit.max, -limit.max
                    if batch > 1:
                        x[1, 15], x[1, -1] = -0., 0.
                        x[2, 16], x[2, 17] = 1., np.nextafter(np.float32(1), np.float32(2))
                        x[3, 0], x[3, 65536] = 0., limit.smallest_subnormal
                        x[4, 31], x[4, 32] = -2*limit.smallest_subnormal, -limit.smallest_subnormal
                        x[5, [1023, 1024, 128256]] = limit.max
                        x[6, [63, 64, 65535, 65536]] = -3.
                        x[7, 1008] = 1.
                        x[8, [129278, 129279]] = 7.
                    replay()
                    x[0, 0], h[-1, -1] = -np.inf, np.inf
                    if batch > 1:
                        x[1, 1009], x[-1, -1] = np.nan, np.inf
                        h[0, 0], h[3, 1024] = -np.nan, -np.inf
                    replay()
                    x[:] = rng.standard_normal(x.shape, dtype='f')
                    h[:] = rng.standard_normal(h.shape, dtype='f')
                    replay()
                finally:
                    g.close()
