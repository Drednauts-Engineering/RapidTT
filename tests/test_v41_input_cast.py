"""projcast: the activation of the dense projections read once per card and multicast to every core
(kernels/v41_input_cast.hpp; the RAPIDTT_CAST blocks of v41_weight_stream_io.cpp; weight_stream.cast_plan)."""
import re
from types import SimpleNamespace
import unittest

from rapidtt.kernel_files import KERNELS
from rapidtt.v41 import weight_stream
from rapidtt.v41.weight_stream import OUTPUT, QKV
from tests.test_speed_gddr import fake_tt

MAILBOX = 0x17fe00
GRID = SimpleNamespace(x=11, y=10)
KINDS = {'QKV.a': 0, 'QKV.b': 1, 'out.a': 2, 'out.b': 3, 'out.b.slice': 4}
SLICES = {40: (4, 10), 80: (8, 10)}     # stripes of a card (tp.OB_STRIPES) -> core rectangle (one stripe per core)


def defines_of(desc):
    return [dict(k.defines) for k in desc.kernels]


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.tt = fake_tt()
        self.card = SimpleNamespace(compute_with_storage_grid_size=lambda: GRID)

    def test_tensor_parallel_slices_cast_with_their_own_lines(self):
        tt = self.tt
        card = self.card
        for stripes, (w, h) in SLICES.items():
            for m, batch in ((2, 2), (4, 3), (8, 6), (8, 8)):
                shape = weight_stream.midtile_shape(OUTPUT[0], m, 2048)
                x = SimpleNamespace(buffer_address=lambda: 4096, shape=shape, dtype=tt.bfloat16, buffer_page_size=lambda: shape[1]*2)
                y = SimpleNamespace(buffer_address=lambda: 8192, shape=(batch, 5120), dtype=tt.float32, buffer_page_size=lambda: 5120*4)
                jobs = SimpleNamespace(buffer_address=lambda: 4096, shape=(1, weight_stream.WORDS), dtype=tt.uint32,
                                       buffer_page_size=lambda: weight_stream.WORDS*4)
                dims = (stripes*32, 8192, 1, weight_stream.SECOND)
                for bits in (8, 16):
                    desc = weight_stream.descriptor(tt, card, dims, x, y, jobs, 1, y, m, bits=bits, midtile=True,
                                             mid_page=2048, mailbox=MAILBOX)
                    d = defines_of(desc)[0]
                    self.assertEqual((d['RAPIDTT_CAST'], int(d['RAPIDTT_CAST_KIND']), int(d['RAPIDTT_CAST_W']), int(d['RAPIDTT_CAST_H'])),
                                     ('1', 4, w, h), (stripes, m, bits))
                    self.assertEqual(sum(len(c) for c in desc.kernels[0].runtime_args.values()), stripes)
                    roots = [(cx, cy) for cx, col in desc.kernels[0].runtime_args.items() for cy, a in col.items() if a[11] == 0]
                    self.assertEqual(roots, [(0, 0)])
                    with self.assertRaisesRegex(ValueError, 'only with a multicast'):
                        weight_stream.descriptor(tt, card, dims, x, y, jobs, 1, y, m, bits=bits, midtile=True, mid_page=2048)
        # A slice of anything else, or of a different K, is not out.b's.
        plain = SimpleNamespace(buffer_address=lambda: 4096, shape=(8, 5120), dtype=tt.bfloat16, buffer_page_size=lambda: 10240)
        for dims in ((2816, 4096, 1, weight_stream.SECOND), (2816, 8192, 8, weight_stream.SECOND), (5120, 8192, 1, weight_stream.GROUPED)):
            try:
                desc = weight_stream.descriptor(tt, card, dims, plain, plain, plain, 1, plain, 8, bits=8, mailbox=MAILBOX)
            except ValueError:
                continue
            self.assertNotIn('RAPIDTT_CAST', defines_of(desc)[0], dims)

    def test_other_users_of_stream_cpp_keep_the_old_reader(self):
        tt = self.tt
        buf = SimpleNamespace(buffer_address=lambda: 4096, shape=(8, 5120), dtype=tt.bfloat16, buffer_page_size=lambda: 10240)
        for dims in weight_stream.EXPERT:
            plan = weight_stream.descriptor(tt, self.card, dims, buf, buf, buf, 1, buf, 8, bits=8, mailbox=MAILBOX)
            self.assertNotIn('RAPIDTT_CAST', dict(plan.kernels[0].defines))
        # Tall prefill tiles and a tensor-parallel column slice are not the four production programs.
        plan = weight_stream.descriptor(tt, self.card, QKV[1], buf, buf, buf, 1, buf, 32, bits=8, mailbox=MAILBOX)
        self.assertNotIn('RAPIDTT_CAST', dict(plan.kernels[0].defines))
        sliced = (QKV[1][0]//2,) + QKV[1][1:]
        plan = weight_stream.descriptor(tt, self.card, sliced, buf, buf, buf, 1, buf, 2, bits=8, mailbox=MAILBOX)
        self.assertNotIn('RAPIDTT_CAST', dict(plan.kernels[0].defines))

    def test_cast_plan_edge_cases(self):
        spans = [(i, 1, 0) for i in range(8)]
        self.assertEqual(weight_stream.cast_plan(4, 2, 1, spans, 20, 1, weight_stream.SECOND, 64)[:2], (4, 2))
        self.assertIsNone(weight_stream.cast_plan(4, 2, 1, spans[:7] + [(7, 0, 0)], 20, 1, weight_stream.SECOND, 64))   # an idle core
        self.assertIsNone(weight_stream.cast_plan(1, 1, 1, spans[:1], 20, 1, weight_stream.SECOND, 64))                 # one core
        # Groups must be whole grid rows: 3 cores per group on a 4-wide grid is not a rectangle.
        grouped = [(i, 1, i//3) for i in range(12)]
        self.assertIsNone(weight_stream.cast_plan(4, 3, 4, grouped, 20, 1, weight_stream.SECOND, 64))
        rows = [(i, 1, i//4) for i in range(12)]
        self.assertEqual(weight_stream.cast_plan(4, 3, 3, rows, 20, 1, weight_stream.SECOND, 64)[:2], (4, 1))
        self.assertIsNone(weight_stream.cast_plan(4, 3, 3, [(i, 1, (i+1)//4) for i in range(12)], 20, 1, weight_stream.SECOND, 64))
        # Row-major rows need a slice per core and room to stage them.
        self.assertIsNone(weight_stream.cast_plan(7, 8, 1, [(i, 1, 0) for i in range(56)], 13, 4, weight_stream.QUERY, 81920))   # 52 slices < 56
        self.assertIsNone(weight_stream.cast_plan(7, 8, 1, [(i, 1, 0) for i in range(56)], 20, 8, weight_stream.QUERY, 4032))     # staging too small
        self.assertIsNotNone(weight_stream.cast_plan(7, 8, 1, [(i, 1, 0) for i in range(56)], 20, 8, weight_stream.QUERY, 81920))

    def test_mailbox_lines_are_disjoint_and_aligned(self):
        text = (KERNELS/'v41_input_cast.hpp').read_text()
        base, block, kinds = (int(re.search(rf'{n} = (\d+)', text).group(1)) for n in ('BASE', 'BLOCK', 'KINDS'))
        lines = {n: int(re.search(rf'{n} = (\d+)', text).group(1)) for n in ('COUNT', 'GO', 'ONE', 'ARRIVE', 'READY')}
        expert = (KERNELS/'v41_expert_input_cast.hpp').read_text()
        expert_lines = [int(v) for v in re.search(r'X_COUNT = (\d+), X_GO = (\d+), X_ONE = (\d+), X_ARRIVE = (\d+), X_READY = (\d+), X_LINES = (\d+)', expert).groups()]
        self.assertEqual(kinds, len(KINDS))
        self.assertEqual(sorted(weight_stream.CAST_KINDS.values()), list(range(kinds)))
        self.assertTrue(all(v % 16 == 0 for v in lines.values()), lines)
        self.assertEqual(len(set(lines.values())), 5)
        self.assertLess(max(lines.values()), block)
        self.assertGreaterEqual(base, expert_lines[-1])            # above the expert X lines [0, 80)
        self.assertEqual(base, expert_lines[-1])                   # directly above
        self.assertLessEqual(base + kinds*block, weight_stream.MAILBOX_WORDS*4)
        self.assertEqual(base % 16, 0)
        self.assertEqual(block % 16, 0)
