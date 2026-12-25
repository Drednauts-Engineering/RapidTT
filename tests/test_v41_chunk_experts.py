"""The input of the experts of a chunk, turned by H32 on the cores that the dispatch leaves idle. CPU only."""
import unittest
from types import SimpleNamespace as NS


class Rotation(unittest.TestCase):
    def test_rotation_fills_the_idle_cores(self):
        """The rotation of a chunk shares the launch of the dispatch: every tile once, on the 78 cores that it leaves idle."""
        from rapidtt.v41 import chunk_experts
        from rapidtt.v41.chunk_views import Device
        dispatch = {(x, y) for x in range(8) for y in range(4)}
        plain = NS(
            CoreCoord=lambda x, y: (x, y),
            CoreRange=lambda a, b: (a, b),
            CoreRangeSet=lambda rs: rs,
            RuntimeArgs=lambda: [[[] for _ in range(10)] for _ in range(11)],
            KernelDescriptor=lambda **kw: NS(**kw),
            ReaderConfigDescriptor=lambda: NS(),
            WriterConfigDescriptor=lambda: NS(),
            ComputeConfigDescriptor=lambda **kw: NS(**kw),
            CBFormatDescriptor=lambda *a: a,
            CBDescriptor=lambda *a: a,
            TensorAccessorArgs=lambda x: NS(get_compile_time_args=lambda: []),
            MathFidelity=NS(HiFi4=0),
            bfloat16=0,
            uint32=1,
        )
        q = NS(batch=4096, tt=Device(plain), device=NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10)))
        def tensor(page):
            return NS(buffer_address=lambda: 0x1000, buffer_page_size=lambda: page, shape=(4096, 2560), dtype=0, backing=None)
        io = [tensor(2048), tensor(10240), tensor(2048)]
        kernels, cbs = chunk_experts._rotate_on(q, io, dispatch)
        self.assertEqual([k.kernel_source.split('/')[-1] for k in kernels],
                         ['v41_expert_rotate_io.cpp', 'v41_expert_rotate_io.cpp', 'v41_expert_rotate_compute.cpp'])       # not the one that Fenced puts in their place
        self.assertTrue(all(('EXPERT_ROT_FAST', '1') in k.defines for k in kernels))
        cores = [(x, y) for (x0, y0), (x1, y1) in kernels[0].core_ranges for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        self.assertEqual((len(cores), len(set(cores))), (78, 78))
        self.assertTrue(dispatch.isdisjoint(cores))
        tiles = [kernels[2].runtime_args[x][y][0] for x, y in cores]
        self.assertEqual(sum(tiles), 4096 // 32 * (5120 // 32))
        self.assertLessEqual(max(tiles) - min(tiles), chunk_experts.ROTATE_G)
        self.assertLessEqual(sum(c[0] for c in cbs), 1_015_808)
        with self.assertRaises(ValueError):                 # row-major activations
            chunk_experts._rotate_on(q, [tensor(10240), *io[1:]], dispatch)


if __name__ == '__main__':
    unittest.main()
