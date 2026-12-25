from contextlib import closing
from functools import partial
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

import numpy as np

from rapidtt.v41.executor import IDS, Step
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32, place


class WeightGuardReplyTests(unittest.TestCase):
    def test_owner_fences_missing_expert_reply_before_raising(self):
        ids = np.array([[-2 - (8*384 + 129)]], dtype='<i4')
        group = Mock(**{'edges.direct': None})
        group.ids.cpu.return_value.to_numpy.return_value = ids
        signature = bytes(range(32))                                                        # of what this host has staged
        step = Mock(spec=Step, batch=1, predict=True, groups=[group], commands=Mock(), signature=signature)    # one program: no cuts
        step.message = partial(Step.message, step)
        link = Mock(rank=1, device=object())
        engine = SimpleNamespace(device=None, link=link, prefetch_queue=(), engram=None)
        with self.assertRaisesRegex(FileNotFoundError, 'layer=8 id=129 rank=1'):
            Step.execute(step, engine, full=False)
        self.assertEqual(link.mock_calls, [
            call.send(IDS, 40, 10, ids.tobytes()+signature+bytes(4)),     # the IDs, the signature behind them, and that no step comes for certain
            call.tt.synchronize_device(link.device),
            call.drained(),
        ])


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class WeightGuardTests(unittest.TestCase):
    def test_first_missing_expert_on_replay(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 1, 32)
        self.addCleanup(storage.close)
        for predict in (False, True):
            for batch in (1, 3, 17, 32):
                with self.subTest(predict=predict, batch=batch), closing(Graph(storage, 0, batch, [])) as g:
                    self.check_replays(g, predict)

    def check_replays(self, g, predict):
        tt, batch = g.tt, g.batch
        coverage = np.zeros((40, 16), np.uint32)
        coverage[:, [0, 1, 2, 11]] = [0x80000001, 0x80000001, 1, 0x80000000]
        routes = np.zeros((40, batch, 32), np.uint32)
        routes[:, :, :6] = [0, 31, 32, 63, 64, 383]
        routes[:, :, 6] = 1  # Not an ID.
        routes[1, 0, :2] = [384, 0xffffffff]
        routes[2, 0, 0], routes[2, 0, 12] = 1, 7  # Failed route.
        shape = (1, batch) if predict else (batch, 16)
        seed = np.arange(100, 100+np.prod(shape), dtype=np.uint32).reshape(shape)
        if not predict:
            seed[0, 0] = 0xffffffff
        masks, ids = g.const(coverage), place(tt, g.device, seed)
        packets = [g.const(layer) for layer in routes]
        g.op('v41_status_gather', [masks, ids, *packets], [int(predict), batch],
             work=1, scratch=128+40*128+40*64)
        for fn, tensors, desc in g.ops:
            fn(tensors, desc)
        g.capture()

        def replay(*changed, missing=None):
            inputs = [(seed, ids), (coverage, masks)] + [(routes[l], packets[l]) for l in changed]
            hosts = [host_u32(tt, data) for data, _ in inputs]
            for host, (_, device) in zip(hosts, inputs):
                tt.copy_host_to_device_tensor(host, device)
            tt.execute_trace(g.device, g.trace, blocking=False)
            expected = seed.copy()
            if missing is not None:
                layer, eid = missing
                expected[0, 0] = 0xfffffffe - (layer*384 + eid)
            np.testing.assert_array_equal(ids.cpu().to_numpy(), expected)

        replay()
        coverage[39, 11] = 0
        routes[39, :-1, 5] = 64
        replay(39, missing=(39, 383))  # Last layer, last row, sixth slot.
        coverage[39, 11] = 0x80000000
        replay()

        # Earlier layer beats earlier row. Skip out-of-range slots, not the row.
        routes[8, max(0, batch-2), :4] = [384, 0xffffffff, 129, 1]
        routes[8, -1, 4] = 3
        routes[9, 0, 0] = 2
        replay(8, 9, missing=(8, 129))
        routes[8, :, 12] = routes[9, 0, 12] = 1
        replay(8, 9)
        coverage[0, 0] = 0x80000000
        replay(missing=(0, 0))
