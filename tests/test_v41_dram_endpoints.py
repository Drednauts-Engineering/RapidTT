"""Each NoC reads and writes DRAM through its own endpoints (docs/engine.md, section 5). CPU only.

noc_address.hpp marks the address of a DRAM page with the NoC that it was resolved for. The simulators that run both halves of a kernel use
it: stream_mock.hpp, tfmt_ep_host.cpp, tree_mock.hpp and the fold of the draft (test_v41_draft_experts.py), each in its own test. Here is
v41_chunk_expert_partial_io.cpp, whose reader resolves addresses for its writer.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent/'rapidtt/kernels'


class Rank(unittest.TestCase):
    """Both halves of v41_chunk_expert_partial_io.cpp at the same time (sim/rank.cpp)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        (cls.tmp/'api/dataflow').mkdir(parents=True)
        (cls.tmp/'api/dataflow/dataflow_api.h').touch()
        cls.source = (KERNELS/'v41_chunk_expert_partial_io.cpp').read_text()

    def run_kernel(self, owner, source):
        (self.tmp/'io.cpp').write_text(source)
        subprocess.run(['c++', '-std=c++20', '-O1', '-w', f'-I{self.tmp}', f'-I{KERNELS}', '-DKERNEL="io.cpp"',
                        f'-DRAPIDTT_COMBINE_OWNER={owner}', '-DRAPIDTT_COMBINE_LANES=512', '-DRAPIDTT_COMBINE_TILES=4',
                        str(HERE/'sim/rank.cpp'), '-o', str(self.tmp/'rank')], check=True)
        return subprocess.run([str(self.tmp/'rank')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)

    def test_operands_and_endpoints(self):
        for owner in (0, 1):
            with self.subTest(owner=owner):
                result = self.run_kernel(owner, self.source)
                self.assertEqual(result.returncode, 0, result.stdout)

    def test_address_of_the_other_noc_is_found(self):
        """What stopped the cards in December 2026: the reader left an address for its own NoC to the writer."""
        for operand in ('y0', 'packet', 'reply'):
            with self.subTest(operand):
                right = f'{operand}_f[other].at('
                self.assertEqual(self.source.count(right), 1)
                result = self.run_kernel(1, self.source.replace(right, f'{operand}_f[0].at('))
                self.assertIn('NoC 1 uses a DRAM address that was resolved for NoC 0', result.stdout)
                self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
