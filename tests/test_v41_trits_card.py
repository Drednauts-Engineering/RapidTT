"""The fast decoder of compact pages, their cache on disk, and the Gate of one row (CPU only)."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rapidtt.v41 import weight_stream, trits
from rapidtt.v41.weight_stream import EXPERT
from tests import test_v41_expert_products as fast

HERE = Path(__file__).resolve().parent
KERNELS = Path(weight_stream.KERNELS)
CXX = shutil.which('c++')
needs_cxx = unittest.skipUnless(sys.platform == 'linux' and CXX, 'Linux host kernel model')


class FastTritsSfpu(unittest.TestCase):
    @needs_cxx
    def test_fast_trits_page_all_243_bytes_logical_and_arithmetic(self):
        rng = np.random.default_rng(262144)
        src = (KERNELS/'v41_packet_sfpu.hpp').read_text()
        block = src[src.index('#ifdef TRISC_MATH\nnamespace trits {'):src.index('#include "v41_expert_short_pack.hpp"')]
        # Deterministic exhaustive sweep over all 243 trit bytes across all 12 vector slots + random + arbitrary literal tail
        n_pages = 32
        p = np.empty((n_pages, 1792), 'u1')
        p[:, :1536] = rng.integers(0, 243, (n_pages, 1536), dtype='u1')
        p[:, 1536:] = rng.integers(0, 256, (n_pages, 256), dtype='u1')
        # First page covers all 0..242 in every lane position + boundary bytes (0, 1, 2, 241, 242)
        p[0, :1536] = (np.arange(1536) % 243).astype('u1')
        p[1, :1536] = 242
        p[2, :1536] = 0
        p[3, :1536] = 121
        p[0, 1536:1664] = 0xaa  # literal tail must remain untouched even with 10 fields
        cb20 = rng.integers(0, 256, (n_pages, 4096), dtype='u1')
        cb20[:, :1792] = p
        want = trits.from_t1792(p)[0].view('u1').reshape(n_pages, 2048)

        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp/'trits_only.hpp').write_text(block)
            for arithmetic in (0, 1):
                exe = tmp/f'sim_fast_{arithmetic}'
                subprocess.run([CXX, '-std=c++20', '-O2', f'-DSHIFT_ARITHMETIC={arithmetic}', '-DEP_FAST=262144',
                                '-I', str(KERNELS), '-I', str(tmp), str(HERE/'tb_sfpu_sim.cpp'), '-o', str(exe)], check=True)
                out = subprocess.run([str(exe)], input=np.array([2, n_pages], '<u4').tobytes() + cb20.tobytes(),
                                     stdout=subprocess.PIPE, check=True).stdout
                got = np.frombuffer(out[:n_pages*2048], 'u1').reshape(n_pages, 2048)
                count = int(np.frombuffer(out[n_pages*2048:], '<u8')[0])
                np.testing.assert_array_equal(got, want)
                self.assertEqual(count, 862)
        print('fast trits::page() (EP_FAST=262144): exhaustive 0..242 exact (logical & arithmetic >>), 862 ops/page (vs 926)', flush=True)


class VectorizedCodec(unittest.TestCase):
    def test_no_pages(self):
        self.assertEqual(trits.transcode(np.zeros((0, 1792), 'u1')).shape, (0, 480))


class OneRow(unittest.TestCase):
    def test_one_root_reads_x(self):
        defines = dict(fast.program(EXPERT[0], 1, cold=False, slots=6)[1].kernels[0].defines)
        self.assertEqual((defines['EXPERT_XONE'], defines['RAPIDTT_GRID_X'], defines['RAPIDTT_GRID_Y']), ('1', '11', '10'))


if __name__ == '__main__':
    unittest.main()
