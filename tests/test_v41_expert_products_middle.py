"""The input of Down, which Gate and Up leave in the L1 of the cores: its places, and who reads them (v41_expert_products_io.cpp)."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from rapidtt.v41 import weight_stream


class Middle(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'a C++ compiler')
    def test_places(self):
        """Every stripe pair of every window has a place of its own in the 16 KiB of a core, and the workers read all of a window: alone, or one half on
        each NoC. The functions are those of the kernel."""
        text = (Path(weight_stream.KERNELS)/'v41_expert_products_io.cpp').read_text()
        first = text.index('inline uint64_t mid_addr_fast')
        code = text[first:text.index('#else\ninline uint64_t mid_addr(', first)]
        main = """
            #include <cstdint>
            #include <cstdio>
            #include <initializer_list>
            struct Core { uint32_t x, y; };
            Core get_virtual_coord_from_worker_logical_coord(uint32_t x, uint32_t y) { return {x, y}; }
            uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t at) { return uint64_t(y*11+x) << 32 | at; }
            void noc_async_read_one_packet(uint64_t from, uint32_t to, uint32_t bytes) {
                std::printf("%u %u %u %u\\n", uint32_t(from >> 32), uint32_t(from), to, bytes);
            }
            CODE
            int main() {
                for (uint32_t w = 0; w < 48; ++w)
                    for (uint32_t s = 0; s < 36; ++s) noc_async_read_one_packet(mid_addr(0, w, s), 0, 0);
                for (uint32_t w : {0, 1, 8, 47})
                    for (uint32_t worker = 0; worker < 110; ++worker) {
                        read_window<1>(0, w, 0, worker);
                        read_window<2>(0, w, 0, worker);
                        read_window<2>(0, w, 0, worker, 1);
                    }
            }"""
        for rows in 1, 6, 8:
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as folder:
                subprocess.run(['c++', '-std=c++20', f'-DRAPIDTT_ROWS={rows}', '-x', 'c++', '-', '-o', f'{folder}/a'], text=True, check=True,
                               input=main.replace('CODE', code))
                out = subprocess.run([f'{folder}/a'], capture_output=True, check=True, text=True).stdout
                got = np.array([line.split() for line in out.splitlines()], int)
                places, reads = got[:48*36, :2].reshape(48, 36, 2), got[48*36:].reshape(4, 110, 2, 36, 4)
                self.assertEqual(len(np.unique(places.reshape(-1, 2), axis=0)), 48*36)
                self.assertLess(places[..., 0].max(), 108)
                self.assertTrue((places[..., 1] % 1024 == 0).all() and places[..., 1].max() < 16*1024)
                for w, workers in zip((0, 1, 8, 47), reads):
                    want = np.c_[places[w], np.arange(36)*rows*128, np.full(36, rows*128)]
                    for one, halves in workers:
                        np.testing.assert_array_equal(one[np.argsort(one[:, 2])], want)
                        np.testing.assert_array_equal(halves[np.argsort(halves[:, 2])], want)
                        self.assertEqual(sorted(halves[:18, 2]//(rows*128)), list(range(0, 36, 2)))


if __name__ == '__main__':
    unittest.main()
