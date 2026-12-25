from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.graph import Storage
from tests.test_v41_expert_jobs import inputs, resident, store


BFP2 = 0x50     # Gate, Up and Down, in bits 4 to 7 of a mode


def mixed(**kwargs):
    dev = resident(expert_set=store(wire_parts=lambda layer, eid: (0x300000, 0x300000, 0x280000)),
                   ram={(2, 5): (0, 0), (2, 7): (127, 0x20000040)}, **kwargs)
    bank = dev.plan.bank[2]
    bank[1] = (BFP2 | 1, 0x80000040, 0x80000080, 0x800000c0)
    bank[3] = (BFP2 | 2, 64, 128, 192)
    bank[5] = (BFP2 | 0x101, 0, 0x300000, 0x600000)
    bank[7] = (BFP2 | 0x8001, 0x20000040, 0x20300040, 0x20600040)
    bank[8] = (BFP2 | 1, 256, 320, 384)  # Other rank.
    return dev


class WeightDispatchTests(unittest.TestCase):
    def build(self, storage, card=0, layer=2):
        g = SimpleNamespace(batch=1, rank=1, card=card, layer=layer, dev=storage.dev,
                            weights=storage.fixed[card], op=Mock(), const=np.copy,
                            temp=lambda key, n, w: np.empty((n, w), 'u4'))
        dispatch(g, *inputs(1))
        g.op.assert_called_once()
        tensors = g.op.call_args.args[1]
        self.assertIs(tensors[-1], g.weights['supply.stats', layer])
        return tensors[1], tensors[-1]

    def test_card_index_and_persistent_counters(self):
        dev = mixed()
        dev.ram[2, 9] = (127, 0x3f780000)
        dev.plan.bank[2, 9] = (BFP2 | 0x8001, 0x3f780000, 0x3fa80000, 0x3fd80000)
        original = dev.plan.bank.copy()
        storage = Storage(dev, 1, 1)
        index, counters = self.build(storage)
        other, second = self.build(storage, card=1)
        expected = np.zeros((384, 4), np.uint32)
        expected[1] = (BFP2 | 2, 0x80000040, 0x80000080, 0x800000c0)
        expected[5] = (BFP2 | 5, 0x01000000, 0x300000, 0x600000)
        expected[7] = (BFP2 | 5, 0x80800001, 0x20300040, 0x20600040)
        expected[9] = (BFP2 | 5, 0x80fde000, 0x3fa80000, 0x3fd80000)
        np.testing.assert_array_equal(index, expected.reshape(1, -1))
        expected.fill(0)
        expected[3] = (BFP2 | 2, 64, 128, 192)
        np.testing.assert_array_equal(other, expected.reshape(1, -1))
        np.testing.assert_array_equal(dev.plan.bank, original)
        np.testing.assert_array_equal(counters, np.zeros((1, 16), np.uint32))
        self.assertEqual(counters.dtype, np.uint32)
        counters[0, :4] = [2, 3, 4, 5]
        again, same = self.build(storage)
        self.assertIs(index, again)
        self.assertIs(counters, same)
        np.testing.assert_array_equal(same[0, :4], [2, 3, 4, 5])
        np.testing.assert_array_equal(second, 0)
        np.testing.assert_array_equal(self.build(storage, layer=1)[1], 0)

    def test_wrong_format_is_rejected(self):
        for eid in (1, 7):
            dev = mixed()
            dev.plan.bank[2, eid, 0] ^= np.uintp(0x30)        # BFP4 instead of BFP2 for Gate and Up
            with self.subTest(eid=eid), self.assertRaisesRegex(ValueError, f'wrong transport for expert {eid}'):
                self.build(Storage(dev, 1, 1))

    def test_ram_descriptor_must_match_preload(self):
        # Expert 7's aligned, nonzero offsets also look like GDDR addresses.
        for lane, shift in [(1, 0), (2, 0), (0x8002, 0), (0x7f01, 0), (0x8001, 64)]:
            dev = mixed()
            dev.plan.bank[2, 7, 0] = BFP2 | lane
            dev.plan.bank[2, 7, 1:] += shift
            with self.subTest(lane=lane, shift=shift), self.assertRaisesRegex(ValueError, 'expert 7'):
                self.build(Storage(dev, 1, 1))

    def test_gddr_descriptor_must_match_preload(self):
        dev = mixed(on_card={(2, 1): 0, (2, 3): 1})
        dev.bank = {key: tuple(dev.plan.bank[key][1:]) for key in dev.on_card}
        self.build(Storage(dev, 1, 1))
        for field, homes in [('on_card', dev.on_card), ('bank', dev.bank)]:
            # A different GDDR home, or a second home for a RAM expert.
            for eid in (3, 7):
                bad = homes | {(2, eid): homes[2, 1]}
                with self.subTest(field=field, eid=eid), self.assertRaisesRegex(ValueError, f'expert {eid}'):
                    self.build(Storage(mixed(**{field: bad}), 1, 1))

    def test_invalid_entries_rejected_before_narrowing(self):
        dev = mixed()
        for row in [(0x101, 0, 0, 0), (0x101, 0, 0x300000, 0x600000),
                    (0, 64, 128, 192), (3, 64, 128, 192), (0x102, 0, 64, 128),
                    (0x10001, 0, 64, 128), (0x101, 1 << 30, 64, 128),
                    (0x101, 1, 64, 128), (0x101, 0, 65, 128), (0x101, 0, 64, 1 << 40),
                    (1, 0, 64, 128), (1, 64, 128, 193), (2, 64, 1 << 32, 192)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                dev.plan.bank[2, 1] = row
                dev.plan.bank[2, 1, 0] |= np.uintp(BFP2)
                self.build(Storage(dev, 1, 1))
