"""The circular buffers of the experts of a step fit beside what stays in L1, up to 16 rows. CPU only."""
from types import SimpleNamespace as NS
import unittest

from rapidtt.spec.kernels import choose
from rapidtt.v41 import weight_stream, expert_products
from tests.test_v41_expert_products import mock_tt


class Buffers(unittest.TestCase):
    def program(self, tt, dims, slots, rows=8, **options):
        def buffer(*shape):
            return NS(buffer_address=lambda: 0x10000000, shape=shape)
        gate, on_leaf, cold = dims[3] == weight_stream.GATE, options.pop('on_leaf', False), options.pop('cold', False)
        xcast = gate and slots <= 48 and not options.get('draft')
        options = dict(swizzled=True) | options
        return expert_products.descriptor(
            tt, NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10)), dims, buffer(8, 5120), buffer(8, 2304), buffer(slots, 80), rows, slots=slots,
            pages=buffer(16, 4) if cold else None, hadamard=0x20000000 if gate else 0, mailbox=0x30000000 if xcast or options.get('early') else 0,
            xcast=xcast, middle=0x40000000, reply=(buffer(1),)*3 if on_leaf and not gate else None, **options)

    def test_target(self):
        """On both cards, with compact homes and without, and with experts of host RAM on the hub."""
        self.assertEqual((expert_products.MAX_BATCH, expert_products.BATCHES), (16, range(1, 17)))
        tt = mock_tt()
        for rows in (6, 12, 16):
            for dims in weight_stream.EXPERT:
                gate = dims[3] == weight_stream.GATE
                for on_leaf, warm in ((a, b) for a in (False, True) for b in (0, 2)):
                    for more in [dict(cold=False), dict(cold=True)] if not on_leaf else [dict(early=False)]+[dict(early=True)]*(not gate):
                        with self.subTest(rows=rows, gate=gate, on_leaf=on_leaf, warm=warm, **more):
                            program = self.program(tt, dims, 6*rows, on_leaf=on_leaf, warm=warm, **more)
                            used = sum(c[0] for c in program.cbs)
                            self.assertLessEqual(used, min(weight_stream.EXPERT_CB_BYTES, expert_products.CB_LIMIT[on_leaf and not gate], 1_015_808))
                            if gate and rows > 8 and warm:              # two rows wait for their turn, and the packets
                                self.assertGreaterEqual(program.cbs[3][0], 2048+2*dims[0]*2)
        for rows in (12, 16):
            self.assertEqual(choose('experts.gate', rows=rows), 'each')

    def test_a_wide_gate_leaves_room(self):
        program = self.program(mock_tt(), weight_stream.EXPERT[0], 96, warm=0)
        self.assertGreaterEqual(expert_products.CB_LIMIT[0]-sum(c[0] for c in program.cbs), 50 << 10)
        for slots, rows in (97, 8), (72, 4):
            with self.assertRaises(ValueError):
                self.program(mock_tt(), weight_stream.EXPERT[0], slots, rows=rows, warm=0)

    def test_draft(self):
        tt = mock_tt()
        for dims in weight_stream.EXPERT:
            for slots in (15, 18, 24, 36):
                program = self.program(tt, dims, slots, warm=0, draft=True, swizzled=False)
                self.assertLessEqual(sum(c[0] for c in program.cbs), expert_products.CB_LIMIT[0])
        for slots, rows in (48, 8), (24, 16):
            with self.assertRaises(ValueError):
                self.program(tt, weight_stream.EXPERT[0], slots, rows=rows, warm=0, draft=True, swizzled=False)


if __name__ == '__main__':
    unittest.main()
