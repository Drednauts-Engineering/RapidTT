"""What dispatch builds for a layer: the table of the experts' homes, and one table of jobs."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.expert_packets import CODE, matrix_bytes
from rapidtt.v41.graph import Storage


def store(formats=lambda eid: (2, 2), **kwargs):
    """The native store, for experts with the formats (Gate and Up, Down): 1 compact, 2 BFP2, 4 BFP4."""
    def bits(layer, eid):
        gate, down = formats(eid)
        return CODE[gate] << 4 | CODE[down] << 6

    def parts(layer, eid):
        gate, down = formats(eid)
        return matrix_bytes(gate), matrix_bytes(gate), matrix_bytes(down)
    return SimpleNamespace(**dict(warm_packet=1792, mid=[0x60000]*2, bits=bits, wire_bits=bits, parts=parts,
                                  wire_parts=parts) | kwargs)


def resident(**kwargs):
    """A device with three layers and no expert yet: kwargs add what a test is about."""
    bank = np.zeros((3, 384, 4), np.uintp)
    return SimpleNamespace(**dict(plan=SimpleNamespace(bank=bank), kinds=[(16, 16, 29)]*3, ram={}, expert_set=store(),
                                  panel_cache=False, panel_slots={}) | kwargs)


def inputs(b, make=lambda shape: SimpleNamespace(shape=shape)):
    return [make(shape) for shape in ((b, 32), (b, 5120), (6*b, 2304), (6*b, 5120), (b, 16))]


class DispatchGraphTests(unittest.TestCase):
    def test_one_op_and_a_reusable_table(self):
        for b, height in ((1, 1), (3, 4), (6, 8), (8, 8), (16, 8)):
            pool = {}
            g = SimpleNamespace(batch=b, rank=0, card=0, layer=1, dev=resident(), weights={}, op=Mock(),
                                const=np.asarray, temp=lambda key, n, w: pool.setdefault(key, np.empty((n, w), 'u4')))
            jobs = dispatch(g, *inputs(b))
            g.op.assert_called_once()
            self.assertEqual(g.op.call_args.kwargs['work'], 1)
            self.assertEqual(g.op.call_args.kwargs['defines']['RAPIDTT_EP_TILE'], str(height))
            self.assertEqual(jobs.shape, (6*b, 80))
            g.layer = 2
            self.assertIs(dispatch(g, *inputs(b)), jobs)

    def test_all_widths_share_the_homes_of_a_layer(self):
        dev = resident()
        dev.plan.bank[2, 1] = 1 | 0x50, 64, 128, 192
        dev.plan.bank[2, 3] = 2 | 0x50, 256, 320, 384
        dev.plan.bank[2, 6] = 2 | 0x50, 640, 704, 768       # of the other rank
        storage = Storage(dev, 1, 8)
        upload = Mock(side_effect=np.copy)

        def build(card, layer, b):
            g = SimpleNamespace(batch=b, rank=1, card=card, layer=layer, dev=dev, weights=storage.fixed[card], op=Mock(),
                                const=upload, temp=lambda key, n, w: np.empty((n, w), 'u4'))
            dispatch(g, *inputs(b))
            return g.op.call_args.args[1][1]
        hub, leaf = build(0, 2, 1), build(1, 2, 1)
        self.assertIsNot(build(0, 1, 1), hub)
        count = upload.call_count
        self.assertIs(build(0, 2, 8), hub)
        self.assertIs(build(1, 2, 8), leaf)
        self.assertEqual(upload.call_count, count)
        for table, eid, home in ((hub, 1, (64, 128, 192)), (leaf, 3, (256, 320, 384))):
            np.testing.assert_array_equal(table.reshape(384, 4)[eid], (2 | 0x50, *home))
            self.assertEqual(np.count_nonzero(table), 4)


if __name__ == '__main__':
    unittest.main()
