"""Private native BF16 tiles between the two programs of a pair of matrices."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from rapidtt.v41 import expert_shared
from rapidtt.v41.weight_stream import EXPERT, OUTPUT, QKV, WORDS, descriptor, midtile_shape, tile_m
from tests.v41_graph import PacketPlan, engine


def graph(batch):
    g = PacketPlan(engine(0).storage, 1, batch, [])
    g.tt.CBFormatDescriptor = g.tt.TileDescriptor = lambda *args: args
    g.tt.CBDescriptor = lambda size, cores, formats: (size, formats)
    return g


def ends(dims, batch=6):
    """The rows, the job, the middle and the result of a pair."""
    g = graph(batch)
    return (g, g.bf16(batch*dims[0][2], dims[0][1]), g.const(np.zeros((1, WORDS), np.uint32)),
            g.bf16(*midtile_shape(dims[0], tile_m(batch))), g.empty(batch, 34560 if dims == QKV else 5120))


def buffers(plan):
    return {i: (size, dtype, page, tile) for size, formats in plan.cbs for i, dtype, page, tile in formats}


class MiddleTests(TestCase):
    def test_the_shared_expert(self):
        """The same two programs for any number of rows, with tiles of eight in between."""
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                g = graph(batch)
                x, y = g.bf16(batch, 5120), g.empty(batch, 5120)
                expert_shared.append(g, x, y)
                (_, (act, jobs, mid), a), (_, (src, meta, dst), b) = g.ops
                self.assertTrue(act is x and src is mid and meta is jobs and dst is y)
                np.testing.assert_array_equal(jobs.words[0, 3:5], [0, batch])
                np.testing.assert_array_equal(jobs.words[0, 37:37+batch], np.arange(batch))
                np.testing.assert_array_equal(jobs.words[0, 5:5+batch].view('f'), np.ones(batch))
                np.testing.assert_array_equal(jobs.words[0, :3], (64, 128, 192))
                np.testing.assert_array_equal(jobs.words[0, 74:77], [t.buffer_address() for t in (x, mid, y)])
                self.assertEqual((mid.dtype, mid.shape), (g.tt.bfloat16, (8, 2304)))
                self.assertEqual([[Path(k.kernel_source).stem for k in plan.kernels] for plan in (a, b)], [['v41_expert_shared_io']*2+['v41_expert_shared_compute']]*2)
                self.assertEqual([dict(plan.kernels[0].defines)['POOL_GU'] for plan in (a, b)], ['1', '0'])
                again = g.bf16(batch, 5120), g.empty(batch, 5120)
                expert_shared.append(g, *again)
                self.assertIs(g.ops[2][1][2], mid)

    def test_a_wrong_middle_is_rejected_on_both_ends(self):
        for dims in (QKV, OUTPUT, EXPERT):
            g, x, jobs, mid, dst = ends(dims)
            for bad in (g.bf16(6, dims[1][1]), g.empty(*mid.shape), mid):
                if bad is mid:
                    bad.buffer_page_size = lambda: 2048
                for item, src, out in ((dims[0], x, bad), (dims[1], bad, dst)):
                    with self.assertRaisesRegex(ValueError, 'bad tiled middle buffer'):
                        descriptor(g.tt, g.device, item, src, out, jobs, 1, dst, 8, bits=4,
                                   midtile=True)

    def test_static_job_and_mode_guards(self):
        g, x, jobs, mid, dst = ends(EXPERT)
        for item, src, out in ((EXPERT[0], x, mid), (EXPERT[1], mid, dst)):
            opts = dict(jobs=jobs, count=1, joined=dst, m=8, bits=4, midtile=True, target_shared=True, shared_cast=0x1000,
                        shared_width=EXPERT[0][0])
            descriptor(g.tt, g.device, item, src, out, **opts)
            for change in (dict(m=1), dict(m=16), dict(count=2), dict(bits=2),
                           dict(jobs=g.empty(2, WORDS)), dict(jobs=g.empty(1, WORDS-16))):
                with self.subTest(item=item, change=change), self.assertRaises(ValueError):
                    descriptor(g.tt, g.device, item, src, out, **(opts | change))
        with self.assertRaisesRegex(ValueError, 'only with a multicast'):
            descriptor(g.tt, g.device, item, src, out, **(opts | dict(shared_cast=0)))
        with self.assertRaisesRegex(ValueError, 'unsupported tiled middle'):
            descriptor(g.tt, g.device, (2304, 4096, 1, EXPERT[0][3]), x, mid, jobs, 1, dst,
                       8, bits=4, midtile=True)
