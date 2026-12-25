"""FP32 EP packet ABI and replay with device-owned dispatch maps."""
from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.spec import HUB
from rapidtt.v41.direct_wire import BESIDE
from rapidtt.v41.edges import Edges
from rapidtt.v41.expert_fold import combine_local, local_return, prepare_return, send_return
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests.v41_graph import fabric
from tests.v41_transfers import CARD, KIND, PIECES, sends, waits


class CombinePlanTests(unittest.TestCase):
    def setUp(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace

        def tensor(shape, dtype, **kw):
            x = SimpleNamespace(shape=shape, dtype=dtype, buffer_page_size=lambda: 4*shape[1])
            x.buffer_address = lambda: id(x)
            return x

        tt.empty.side_effect = tensor
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        dev = SimpleNamespace(tt=tt, cards=[card, card], **fabric(tt, [card, card]))
        self.storage, self.direct = Storage(dev, 1, 32), Edges(dev, 1).direct

    def pair(self, b):
        order = []
        return Graph(self.storage, 1, b, order), Graph(self.storage, 0, b, order)

    def reply(self, g):
        """FP32 rows in the pages of the wire."""
        return g.empty(10*g.batch, 512)

    def test_socket_and_fp32_work_coverage(self):
        tt, direct = self.direct.tt, self.direct
        for batch in (1, 2, 3, 4, 6, 8, 15, 16, 31, 32):
            for owner in (False, True):
                p, g = self.pair(batch)
                p.target = g.target = True
                shared = p.empty(batch, 5120) if owner else None
                remote = self.reply(g) if owner else None
                prepare_return(p, p.empty(batch, 16), shared)
                packet = local_return(direct, p, g)
                tx, rx = packet.source.tensor, packet.target.tensor
                self.assertIs(tx, p.ep_tx[0])
                send_return(direct, p, packet, 'whole')
                direct.wait(g, packet)
                dst = g.empty(batch, 5120) if owner else self.reply(g)
                combine_local(g, g.empty(batch, 32), g.empty(batch, 16), g.empty(6*batch, 5120),
                              rx, dst, remote)
                (_, (*_, source), sender), = p.ops
                (_, (*_, target), waiter), (_, tensors, desc) = g.ops
                (side, args), = sends(sender)
                self.assertEqual((side, args[CARD], args[PIECES]), (BESIDE, HUB, tx.shape[0]))
                self.assertIs(source, tx)
                self.assertIs(target, rx)
                self.assertEqual(list(waits(waiter)), [args[KIND]])
                self.assertEqual(tx.shape, rx.shape)
                self.assertEqual(tuple(rx.shape), (1+10*batch*(6+owner), 512))
                self.assertIs(tensors[2], rx)
                self.assertIs(tensors[-1], dst)
                if owner:
                    self.assertIs(tensors[-2], remote)
                reader, writer, compute = desc.kernels
                self.assertTrue(compute.config.fp32_dest_acc_en)
                self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                self.assertIs(compute.config.unpack_to_dest_mode[0], tt.UnpackToDestMode.UnpackToDestFp32)
                lanes = int(dict(reader.defines)['RAPIDTT_COMBINE_LANES'])
                self.assertEqual(lanes % 64, 0)
                if batch == 6:
                    self.assertEqual(lanes, 320)            # 96 tasks for 110 cores
                else:
                    self.assertEqual(2048 % (4*lanes), 0)
                tasks = []
                for x, row in reader.runtime_args.items():
                    for y, args in row.items():
                        self.assertEqual(args, writer.runtime_args[x][y])
                        first, step, total = args[:3]
                        part = range(first, total, step)
                        self.assertEqual(compute.runtime_args[x][y], [len(part)])
                        tasks.extend(part)
                self.assertEqual(sorted(tasks), list(range(batch*5120//lanes)))
        tt.generic_op.assert_not_called()

    def test_role_and_reply_width(self):
        p, g = self.pair(1)

        def packet(shared=None):
            prepare_return(p, p.empty(1, 16), shared)
            return local_return(self.direct, p, g).target.tensor
        rx = packet()
        self.assertIs(rx, packet())
        owner = packet(p.empty(1, 5120))
        rows, pages, half = g.empty(1, 5120), self.reply(g), g.empty(1, 2560)
        for data, dst, remote in ((rx, half, None), (rx, rows, None), (owner, rows, half), (owner, rows, rows),
                                  (rx, rows, pages), (owner, pages, None)):
            with self.assertRaises(ValueError):
                combine_local(g, None, None, None, data, dst, remote)
        with self.assertRaises(ValueError):
            prepare_return(self.pair(33)[0], None, None)


def example(batch, rank, phase):
    rng = np.random.default_rng(1017+phase)
    # Exact dyadic sums across all columns, plus explicit order-sensitive probes.
    def values(rows):
        return rng.integers(-4096, 4096, (rows, 5120)).astype('f')/4096

    route = np.zeros((batch, 32), 'I')
    maps = np.full((2, batch, 16), 0xffffffff, 'I')
    y = np.full((2, 6*batch, 5120), np.nan, 'f')
    remote, shared = values(batch), values(batch)
    peer, owner = np.zeros_like(remote), np.zeros_like(remote)
    layouts = ('111111', '------', '1-----', '011111', '101111', '010101', '000000', '-0-11-',
               '1----0', '0011--')
    faults = ('missing', 'duplicate', 'bad0', 'bad1', 'id', 'error')
    cases = layouts+faults
    for r in range(batch):
        case = cases[(r+phase)%len(cases)]
        layout = '1-----' if case in faults else case
        terms = values(6)
        if '-' not in layout:
            remote[r] = np.nan  # An all-local owner must not consume this.
            terms[:, 0] = [2**26, -2**26, 1, 0, 0, 0]
        if case == '1-----':
            terms[0, :6] = [-0., 4096, 1+2**-20, 65520, np.inf, np.nan]
            remote[r, 1], shared[r, 1] = -4096, 2**-14
        if case == '------':
            remote[r, :2] = [1+2**-20, np.nan]
            shared[r, :2] = [0, 0]
        for s, card in enumerate(layout):
            route[r, s] = 2*s+(1-rank if card == '-' else rank)
            if card == '-':
                continue
            page = batch*6-1-(6*r+s)
            maps[int(card), r, s] = page
            y[int(card), page] = terms[s]
            peer[r] += terms[s]
        owner[r] = peer[r]
        if '-' in layout:
            owner[r] += remote[r]
        else:
            peer[r, 0] = 0  # Peer head + tail; owner left fold yielded 1.
        owner[r] += shared[r]
        if case == '1-----':
            peer[r, 0] = -0.
            peer[r, 4:6] = owner[r, 4:6] = np.nan
        if case == 'missing':
            maps[1, r, 0] = 0xffffffff
        elif case == 'duplicate':
            maps[0, r, 0] = 0
        elif case == 'bad0':
            maps[:, r, 0] = (batch*6, 0xffffffff)
        elif case == 'bad1':
            maps[1, r, 0] = batch*6
        elif case == 'id':
            route[r, 0] = 384+rank
        elif case == 'error':
            route[r, 12] = 1
        else:
            continue
        peer[r] = owner[r] = np.nan
    return (route, *maps, *y, shared, remote), (peer, owner)


def packed(maps, y, shared):
    """What Down on card 1 leaves for the hub: its maps, then ten pages for each slot of each row."""
    b, slots = len(maps), 6+(shared is not None)
    pages = np.zeros((1+10*b*slots, 512), 'I')
    pages[0, :16*b] = maps.ravel()
    rows = pages[1:].reshape(b, slots, 5120)
    r, s = np.nonzero(maps[:, :6] < len(y))
    rows[r, s] = y[maps[r, s]]
    if shared is not None:
        rows[:, 6] = shared
    return pages


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class CombineReplayTests(unittest.TestCase):
    def test_changed_routes_and_missing_maps(self):
        import ttnn as tt
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        dev = SimpleNamespace(tt=tt, cards=[card])
        for b, rank in ((1, 1), (6, 0), (8, 1), (32, 0)):
            storage = Storage(dev, rank, 32)
            g = Graph(storage, 0, b, [])
            g.target = True
            self.addCleanup(g.close)
            route, map0, y0, remote = g.empty(b, 32), g.empty(b, 16), g.empty(6*b, 5120), g.empty(10*b, 512)
            packets = [g.empty(1+10*b*(6+owner), 512) for owner in (0, 1)]
            outputs = g.empty(10*b, 512), g.empty(b, 5120)
            for owner, (packet, dst) in enumerate(zip(packets, outputs)):
                combine_local(g, route, map0, y0, packet, dst, remote if owner else None)
            for phase in (0, 6, 12):            # with six rows, every layout and every fault
                inputs, expected = example(b, rank, phase)
                routes, maps, map1, rows, y1, shared, reply = [x.view('I') for x in inputs]
                data = [(route, routes), (map0, maps), (y0, rows), (remote, reply.reshape(-1, 512)),
                        *((t, packed(map1, y1, shared if owner else None)) for owner, t in enumerate(packets))]
                for t, x in data:
                    tt.copy_host_to_device_tensor(host_u32(tt, np.ascontiguousarray(x)), t)
                if g.trace is None:
                    for fn, tensors, desc in g.ops:
                        fn(tensors, desc)
                    g.capture()
                tt.execute_trace(card, g.trace, blocking=False)
                for dst, ref in zip(outputs, expected, strict=True):
                    np.testing.assert_array_equal(dst.cpu().to_numpy().reshape(b, -1), ref.view('I'))
