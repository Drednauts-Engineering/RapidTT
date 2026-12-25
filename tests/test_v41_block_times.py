"""The times in the records of graph_greedy. And TT-NN as far as a few programs of the draft use it (fake_tt, tensor)."""
import unittest
from collections import defaultdict
from types import SimpleNamespace as NS

from tests import test_v41_executor_ahead as host


def fake_tt():
    tt = NS(generic_op=object(), float32='f32')
    tt.RuntimeArgs = lambda: defaultdict(dict)
    tt.CoreCoord = lambda x, y: (x, y)
    tt.CoreRange = lambda a, b: (a, b)
    tt.CoreRangeSet = lambda ranges: list(ranges)
    tt.KernelDescriptor = lambda **kw: NS(**kw)
    tt.DataMovementProcessor = NS(RISCV_0='dm0', RISCV_1='dm1')
    tt.NOC = NS(NOC_0='noc0', NOC_1='noc1')
    tt.DataMovementConfigDescriptor = lambda proc, noc: ('dm', proc, noc)
    tt.TensorAccessorArgs = lambda t: NS(get_compile_time_args=lambda: [7, 3, 1])
    tt.MathFidelity = NS(HiFi4='hifi4')
    tt.UnpackToDestMode = NS(UnpackToDestFp32='fp32', Default='default')
    tt.ComputeConfigDescriptor = lambda **kw: NS(**kw)
    tt.CBDescriptor = lambda size, cores, formats: NS(size=size, cores=cores, formats=formats)
    tt.CBFormatDescriptor = lambda k, dtype, page: (k, dtype, page)
    tt.ProgramDescriptor = lambda kernels=(), cbs=(), semaphores=(): NS(kernels=kernels, cbs=cbs)
    return tt


def tensor(address, shape):
    return NS(buffer_address=lambda: address, shape=shape)


class BlockStart(unittest.TestCase):
    """block_start: each block's loop-top time; consecutive starts give the true period in both modes."""

    def check(self, defer):
        out, log, e = host.DeferredGreedy.run_greedy(self, defer)
        blocks = []
        for ids, argmax, seconds, m in out:
            if m['block_offset'] == 0:
                blocks.append((m['block_start'], m['block_seconds'], m['block_emitted']))
            else:
                self.assertEqual(m['block_start'], blocks[-1][0])
        starts = [b[0] for b in blocks]
        self.assertEqual(starts, sorted(set(starts)))
        for (s0, seconds, _), (s1, _, _) in zip(blocks, blocks[1:]):
            # The period covers the block and the outputs emitted before the next loop top.
            self.assertGreaterEqual(s1-s0, seconds)
        return blocks

    def test_both_modes(self):
        plain, deferred = self.check(False), self.check(True)
        self.assertEqual([b[2] for b in plain], [b[2] for b in deferred])


if __name__ == '__main__':
    unittest.main()
