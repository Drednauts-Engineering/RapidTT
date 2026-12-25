"""CPU checks: the mailbox of the multicasts is allocated when the cards open (no trace yet), never lazily, and a
program of weight_stream.py that multicasts cannot be recorded without it."""
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from rapidtt.v41 import graph, weight_stream, expert_products


def fake_tt(traces=0, free=1 << 20):
    tt = MagicMock()
    tt.BufferType.TRACE, tt.BufferType.L1 = 'trace', 'l1'
    views = {'trace': SimpleNamespace(total_bytes_allocated_per_bank=traces),
             'l1': SimpleNamespace(largest_contiguous_bytes_free_per_bank=free)}
    tt.get_memory_view.side_effect = lambda card, kind: views[kind]
    box = MagicMock()
    box.buffer_address.return_value = 0x1f000
    tt.host_tensor_from_bytes.return_value.to.return_value = box
    return tt, box


def card(x=11, y=10):
    return SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=x, y=y))


class MailboxTests(unittest.TestCase):
    def test_allocation_preconditions(self):
        tt, box = fake_tt()
        self.assertIs(weight_stream.allocate_expert_mailbox(tt, card()), box)
        # Without it the programs would run without multicast: slower, and nobody would notice.
        for tt, dev, error in ((fake_tt(traces=4096)[0], card(), 'before the first trace'),
                               (fake_tt(free=weight_stream.EXPERT_CB_BYTES)[0], card(), 'bytes of L1 are free'),
                               (fake_tt()[0], card(8, 9), '11x10 workers of a P150A, not 8x9')):
            with self.assertRaisesRegex((ValueError, MemoryError), error):
                weight_stream.allocate_expert_mailbox(tt, dev)

    def test_the_middle_of_the_experts_too(self):
        tt, box = fake_tt()
        self.assertIs(expert_products.allocate_mid(tt, card()), box)
        for tt, error in ((fake_tt(traces=4096)[0], 'before the first trace'),
                          (fake_tt(free=weight_stream.EXPERT_CB_BYTES+expert_products.MID_SHARD)[0], 'bytes of L1 are free')):
            with self.assertRaisesRegex((ValueError, MemoryError), error):
                expert_products.allocate_mid(tt, card())

    def test_never_lazy_and_record_guard(self):
        g = SimpleNamespace(dev=SimpleNamespace(), card=0)
        self.assertEqual(graph.expert_mailbox(g), 0)
        g.dev.expert_mailboxes = [None, None]
        self.assertEqual(graph.expert_mailbox(g), 0)
        _, box = fake_tt()
        g.dev.expert_mailboxes = [box, None]
        self.assertEqual(graph.expert_mailbox(g), 0x1f000)
        g.card = 1
        self.assertEqual(graph.expert_mailbox(g), 0)
        kernel = SimpleNamespace(defines=[('RAPIDTT_CAST', '1')])
        ops = [(lambda *args: None, None, SimpleNamespace(kernels=[kernel]))]
        fake = SimpleNamespace(dev=g.dev, card=1, tt=MagicMock(), device=None)
        with self.assertRaises(RuntimeError):
            graph.Graph.record(fake, ops)
        fake.card = 0
        graph.Graph.record(fake, [])   # no such program: plain capture
        graph.Graph.record(fake, ops)  # mailbox present: capture proceeds


if __name__ == '__main__':
    unittest.main()
