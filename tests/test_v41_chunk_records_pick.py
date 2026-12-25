"""The records that a row of a chunk has selected, after v41_chunk_records_compact.cpp may have put places in the slab in their stead (rapidtt/v41/chunk_records.py).

Host runs both kernels as they are, compiled for this machine, on memory that is an array. Card runs them on a card:

    tools/sim 1 -m unittest tests.test_v41_chunk_records_pick.Card"""
import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41 import kv_plan, chunk_records
from rapidtt.v41.chunk_views import Panel
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import host_u32
from tests import on_cards

KERNELS = Path(chunk_records.__file__).parents[1]/'kernels'
KEEP, FULL = MODEL.index.keep, 65536            # records of a row, and of the slab
SHIM = r'''
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
static uint8_t* l1 = (uint8_t*)mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
static uint8_t* tensors[8];
static uint32_t core, numbers[8], many;
struct Pages { uint8_t* start; uint32_t bytes; uint64_t get_noc_addr(uint32_t page, uint32_t at = 0) const { return (uint64_t)(start + (size_t)page*bytes + at); } };
static uint32_t graph_first() { return core; }
static uint32_t graph_arg(uint32_t i) { return numbers[i-many]; }
static Pages graph_mem(uint32_t i, uint32_t bytes) { return {tensors[i], bytes}; }
static uint32_t get_write_ptr(uint32_t) { return (uint32_t)(uintptr_t)l1; }
static void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) { memcpy((void*)(uintptr_t)to, (void*)from, bytes); }
static void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) { memcpy((void*)to, (void*)(uintptr_t)from, bytes); }
static void noc_async_read_barrier() {}
static void noc_async_write_barrier() {}
static void invalidate_l1_cache() {}
'''
RUN = r'''
extern "C" void run(uint32_t cores, uint32_t n, uint8_t** t, uint32_t args, const uint32_t* a) {
    many = n;
    for (uint32_t i = 0; i < n; ++i) tensors[i] = t[i];
    for (uint32_t i = 0; i < args; ++i) numbers[i] = a[i];
    for (core = 0; core < cores; ++core) kernel_main();
}
'''


def controls(start, rows=512, slot=3):
    c = np.zeros((512, 256), '<u4')
    c[:, 0], c[:, 1] = np.arange(start, start+512), slot
    c[rows:, 1] = 8                     # rows that do not exist
    return c


def records(rng, start, together, rows=512):
    """[512, KEEP] numbers of records before a block, each row in ascending order, out of so many that the rows have together at most."""
    pool = np.sort(rng.choice(start, min(together, start), replace=False)).astype('<u4')
    return np.stack([np.sort(rng.choice(pool, KEEP, replace=False)) for _ in range(rows)])


# What: (the first position of a block, its rows, records out of which they choose, whether the rows get places)
CASES = {'the first positions': (4096, 512, 4096, False), 'the last block without places': (FULL-512, 512, 30000, False),
         'behind them': (FULL, 512, 30000, True), 'far behind them': (900000, 512, 60000, True), 'more than fit': (900000, 512, 400000, False),
         'the last row is not the 512th': (900000, 511, 30000, False), 'the last row is the first': (900000, 1, 30000, False)}


class Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('c++'):
            raise unittest.SkipTest('no C++ compiler')
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)

        def build(name, **defines):
            text = (KERNELS/f'{name}.cpp').read_text().replace('#include "v41_graph.hpp"', '').replace('#include "internal/firmware_common.h"', '')
            source = Path(folder.name, f'{name}{len(defines) and defines["RECORDS_PASS"]}.cpp')
            source.write_text(SHIM+text+RUN)
            subprocess.run(['c++', '-std=c++20', '-O1', '-shared', '-fPIC', '-w', *(f'-D{k}={v}' for k, v in defines.items()), source, '-o', f'{source}.so'], check=True)
            return ctypes.CDLL(f'{source}.so').run
        cls.compact = [build('v41_chunk_records_compact', RECORDS_PASS=i) for i in range(3)]
        cls.pick = build('v41_chunk_records_pick')

    def run_(self, kernel, cores, tensors, *args):
        self.assertTrue(all(t.flags.c_contiguous for t in tensors))
        kernel(cores, len(tensors), (ctypes.c_void_p*len(tensors))(*(t.ctypes.data for t in tensors)), len(args), (ctypes.c_uint32*len(args))(*args))

    def test_numbers(self):
        """In every block of a chunk, whatever the others are."""
        rng = np.random.default_rng(15)
        own = np.zeros((8*512, KEEP), '<u4')
        selection, meta, inverse = own.copy(), np.zeros((64, 16), '<u4'), np.zeros((512, 1024), '<u4')
        for block, (start, rows, together, places) in enumerate(CASES.values()):
            part = slice(512*block, 512*block+512)
            own[part] = records(rng, start, together)
            selection[part] = own[part]
            tensors = [controls(start, rows), selection[part], np.zeros((1024, 1024), '<u4'), np.zeros((32, 2064), '<u4'), meta[8*block:8*block+8],
                       inverse[64*block:64*block+64]]
            for kernel in self.compact:
                self.run_(kernel, 110, tensors, 1)
            self.assertEqual((selection[part] != own[part]).any(), places)
            slab, pool, _ = chunk_records.ways(tensors[0], 1)[0]
            self.assertTrue(slab and pool or not places)
        for block, (what, (_, rows, *_)) in enumerate(CASES.items()):
            for row in 0, rows//2, rows-1:
                with self.subTest(what, row=row):
                    out = np.zeros((1, KEEP), '<u4')
                    self.run_(self.pick, 1, [selection, meta, inverse, out], 512*block+row)
                    np.testing.assert_array_equal(out[0], own[512*block+row])

    def test_no_record(self):
        """Where a row has none, v41_chunk_records_compact.cpp writes a number that is no place."""
        selection, meta, inverse = np.zeros((512, KEEP), '<u4'), np.zeros((8, 16), '<u4'), np.arange(64*1024, dtype='<u4').reshape(64, 1024)+7
        selection[5] = np.arange(KEEP)
        selection[5, [3, *range(100, KEEP)]] = none = 0xffffffff
        meta[0, 0], out = 2, np.zeros((1, KEEP), '<u4')
        self.run_(self.pick, 1, [selection, meta, inverse, out], 5)
        np.testing.assert_array_equal(out[0], np.where(selection[5] == none, none, selection[5]+7))


class Card(unittest.TestCase):
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        on_cards.soil(self.cards)

    def test_numbers(self):
        storage = Storage(NS(tt=self.cards.tt, cards=[self.cards.mesh]), 0, kv_plan.SLOTS)
        self.addCleanup(storage.close)
        g, rng = Graph(storage, 0, 1, []), np.random.default_rng(16)
        self.addCleanup(g.close)
        put = lambda t, words: self.cards.tt.copy_host_to_device_tensor(host_u32(self.cards.tt, words), t)
        read = lambda t: t.cpu().to_numpy().view('<u4')

        def run():
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            g.ops.clear()
        cases = {what: CASES[what] for what in ('behind them', 'the last row is not the 512th')}
        selection, meta, inverse, ctrl = g.empty(512*len(cases), KEEP), g.empty(8*len(cases), 16), g.empty(64*len(cases), 1024), g.empty(512, 256)
        maps, merged = g.empty(1024, 1024), g.empty(32, 2064)
        own = np.concatenate([records(rng, start, together) for start, _, together, _ in cases.values()])
        put(selection, own)
        for block, (start, rows, *_) in enumerate(cases.values()):
            put(ctrl, controls(start, rows, slot=0))
            part = [Panel(t, block, len(cases)) for t in (selection, meta, inverse)]
            for i in range(3):          # as chunk_records.prepare() does it
                g.op('v41_chunk_records_compact', [ctrl, part[0], maps, merged, *part[1:]], (1,), work=32, scratch=305152, defines={'RECORDS_PASS': i})
            run()
        found = read(selection)
        self.assertTrue((found[:512] != own[:512]).any())
        np.testing.assert_array_equal(found[512:], own[512:])
        out = g.empty(1, KEEP)
        for row in 0, 300, 511, 512, 1000, 1022:
            with self.subTest(row=row):
                chunk_records.pick(g, selection, meta, inverse, row, out)
                run()
                np.testing.assert_array_equal(read(out)[0], own[row])


if __name__ == '__main__':
    unittest.main()
