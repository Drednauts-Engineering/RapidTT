"""Exercise the actual dispatch dataflow kernel with host-backed NoC pages."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from rapidtt.kernel_files import KERNELS
from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.expert_packets import CODE, matrix_bytes
from rapidtt.v41.graph import Storage
from tests import test_v41_expert_jobs
from tests.test_v41_expert_jobs import resident

BFP4 = CODE[4]*0x50     # Gate, Up and Down in BFP4, as in the mode of a home


def device(capacity=2):
    # One static expert on each card. Give each seed independent RAM backing.
    matrix = matrix_bytes(4)
    dev = resident(panel_cache=True, expert_set=test_v41_expert_jobs.store(lambda eid: (4, 4)))
    bank = dev.plan.bank[2]
    bank[1] = (1 | BFP4, 0x1000000, 0x1800000, 0x2000000)
    bank[3] = (2 | BFP4, 0x1000000, 0x1800000, 0x2000000)
    for i, eid in enumerate(range(5, 384, 2)):
        segment, base = i % 128, i//128 * 3*matrix
        dev.ram[2, eid] = segment, base
        bank[eid] = (1 | BFP4 | 256*(segment+1), base, base+matrix, base+2*matrix)
    dev.panel_slots = {2: tuple((5+2*i, *(0x10000000+(3*i+j)*0x800000 for j in range(3)))
                                for i in range(capacity))}
    return dev


def build(storage, card=0, batch=8, **more):
    g = SimpleNamespace(batch=batch, card=card, rank=storage.rank, dev=storage.dev, layer=2,
                        weights=storage.fixed[card], const=np.copy, op=Mock(),
                        temp=lambda key, n, w: np.empty((n, w), 'I'))
    jobs = dispatch(g, *test_v41_expert_jobs.inputs(batch, lambda shape: np.zeros(shape, 'I')), **more)
    return g.op.call_args.args[1], g.op.call_args.kwargs, jobs


class PanelGraphTests(unittest.TestCase):
    def test_storage_and_geometry(self):
        dev = device()
        storage = Storage(dev, 1, 32)
        tensors, op, _ = build(storage)
        bank, stats, state, failed = tensors[1], *tensors[-3:]
        self.assertEqual(op['defines']['RAPIDTT_PANEL_CACHE'], '1')
        self.assertEqual(state.shape, (1, 672))        # rocket's capacity bits follow the timestamps
        self.assertEqual(failed.shape, (1, 16))
        self.assertEqual(state.dtype, np.uint32)
        self.assertEqual(failed.dtype, np.uint32)
        np.testing.assert_array_equal(failed, 0)
        np.testing.assert_array_equal(state[0, :7], [0, 0, 0, 0, 0, 2, 0])
        slots = state[0, 16:272].reshape(64, 4)
        np.testing.assert_array_equal(slots[:2], [(*dest, eid) for eid, *dest in dev.panel_slots[2]])
        np.testing.assert_array_equal(slots[2:, 3], 384)
        np.testing.assert_array_equal(bank.reshape(-1, 4)[[5, 7], 0], 5 | BFP4)
        state[0, 0], failed[0, 0] = 99, 1
        again, _, _ = build(storage, batch=1)
        for first, second in zip((bank, stats, state, failed), (again[1], *again[-3:]), strict=True):
            self.assertIs(first, second)
        self.assertEqual((state[0, 0], failed[0, 0]), (99, 1))

    def test_variable_layer_capacity_keeps_runtime_abi(self):
        for n in (1, 12, 19, 64):
            dev = device(n)
            _, op, _ = build(Storage(dev, 1, 8), batch=8)
            self.assertEqual(len(op['args']), 3+1+64*3)
            self.assertEqual(op['args'][3], n)
            bounds = np.reshape(op['args'][4:], (64, 3))
            np.testing.assert_array_equal(bounds[:n], [s[1:] for s in dev.panel_slots[2]])
            np.testing.assert_array_equal(bounds[n:], 0)

    def test_layers_without_a_cache(self):
        for card, enabled, n in [(1, True, 1), (0, False, 1), (0, True, 0)]:
            dev = device(n)
            dev.panel_cache = enabled
            storage = Storage(dev, 1, 1)
            tensors, op, _ = build(storage, card=card, batch=1)
            self.assertNotIn('RAPIDTT_PANEL_CACHE', op['defines'])
            self.assertEqual(op['args'], [1, 16, 29])
            self.assertIs(tensors[-1], storage.fixed[card]['supply.stats', 2])
            self.assertNotIn(('panel.cache', 2), storage.fixed[card])

    def test_bad_seeds_and_destinations(self):
        dev = device()
        first, second = dev.panel_slots[2]
        for bad in (0, -64, 1, 1 << 32, first[2], second[2], 0x1000000, 64.0):
            with self.subTest(pointer=bad), self.assertRaises(ValueError):
                dev.panel_slots[2] = ((5, bad, *first[2:]), second)
                build(Storage(dev, 1, 1), batch=1)
        for bad in (-1, 1, 3, 6, 7, 384, 385):
            with self.subTest(owner=bad), self.assertRaises(ValueError):
                dev.panel_slots[2] = ((bad, *first[1:]), second)
                build(Storage(dev, 1, 1), batch=1)
        with self.assertRaises(ValueError):
            build(Storage(device(65), 1, 1), batch=1)
        dev = device()
        dev.plan.bank[2, 5] = 0
        with self.assertRaises(ValueError):
            build(Storage(dev, 1, 1), batch=1)


@unittest.skipUnless(shutil.which('c++'), 'requires C++ for CPU dataflow fixture')
class PanelKernelFixture(unittest.TestCase):
    batch = 8

    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        api = tmp/'api/dataflow/dataflow_api.h'
        api.parent.mkdir(parents=True)
        api.touch()
        _, op, _ = build(Storage(device(), 1, cls.batch), batch=cls.batch)
        lib = tmp/'dispatch.so'
        subprocess.run(['c++', '-std=c++20', '-O2', '-shared', '-fPIC', '-I', tmp, '-I', KERNELS,
                        *(f'-D{k}={v}' for k, v in op['defines'].items()), '-x', 'c++', '-', '-o', lib],
                       input=_KERNEL, text=True, check=True)
        cls.kernel = ct.CDLL(str(lib)).run
        cls.kernel.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32]

    def prepare(self, capacity=2):
        dev = device(capacity)
        tensors, self.op, self.jobs = build(Storage(dev, 1, self.batch), batch=self.batch)
        self.tensors = tensors
        self.route, self.inverse = tensors[0], tensors[5]
        self.stats, self.state, self.failed = [t[0] for t in tensors[-3:]]
        self.flag_address = 64*len(tensors)
        self.dest = [s[1:] for s in dev.panel_slots[2]]
        self.ram = dev.plan.bank[2]

    def replay(self):
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in self.tensors], np.uintp)
        args = np.asarray([*range(64, self.flag_address+1, 64), *self.op['args']], 'I')
        self.assertEqual(self.kernel(edges.ctypes.data, args.ctypes.data, len(args), self.op['scratch']), 0)
        return self.jobs


class OneWaveKernelTests(PanelKernelFixture):
    batch = 6

    def test_one_live_job_per_expert_and_protected_fills(self):
        self.prepare()
        ids = self.route[:, :6]
        ids[:] = [[1, 9, 11, 13, 15, 5], [5, 1, 9, 15, 13, 17], [13, 5, 15, 1, 19, 21],
                  [15, 23, 5, 25, 1, 27], [29, 31, 33, 5, 35, 1], [37, 39, 41, 43, 5, 45]]
        self.route[:, 6:12] = np.arange(100, 136).reshape(6, 6)
        jobs = self.replay()
        self.assertEqual(jobs[0, 77], 21)
        np.testing.assert_array_equal(jobs[1:21, 77], 0)
        np.testing.assert_array_equal(jobs[:6, 4], [5, 2, 1, 3, 4, 6])
        # 9 fills before the last seed 5 is looked up; neither may be evicted.
        np.testing.assert_array_equal(jobs[1, [71, 72, 73, 78, 79]],
                                      [3, *self.dest[1][:2], self.flag_address, self.dest[1][2]])
        np.testing.assert_array_equal(jobs[2:21, [72, 73, 78, 79]], 0)
        np.testing.assert_array_equal(self.state[:7], [1, 1, 18, 1, 1, 2, 0])
        np.testing.assert_array_equal(self.stats[:4], [2, 0, 19, 0])
        expected = np.full_like(self.inverse, 0xffffffff)
        for job, eid in zip(jobs[:21], dict.fromkeys(ids.ravel()), strict=True):
            rows, slots = np.nonzero(ids == eid)
            first, n = map(int, job[3:5])
            self.assertEqual(n, len(rows))
            np.testing.assert_array_equal(job[:3], self.dest[0] if eid == 5 else self.ram[eid, 1:])
            coeff = np.zeros(8, 'I')
            coeff[rows] = self.route[rows, 6+slots]
            np.testing.assert_array_equal(job[5:13], coeff)
            self.assertEqual(job[13], (1 << self.batch) - 1)
            np.testing.assert_array_equal(job[37:37+n], rows)
            np.testing.assert_array_equal(job[69:71], 4)
            expected[rows, slots] = first + np.arange(n)
        np.testing.assert_array_equal(self.inverse, expected)
        np.testing.assert_array_equal(np.sort(self.inverse[:, :6], axis=None), np.arange(36))
        np.testing.assert_array_equal(self.replay()[1, :3], self.dest[1])

    def test_max_jobs_then_empty_replay(self):
        self.prepare()
        self.route[:, :6] = np.arange(9, 81, 2).reshape(6, 6)
        jobs = self.replay()
        self.assertEqual(jobs[0, 77], 36)
        np.testing.assert_array_equal(jobs[:, 4], 1)
        np.testing.assert_array_equal(self.inverse[:, :6], np.arange(36).reshape(6, 6))
        self.route[:, 12] = 1
        np.testing.assert_array_equal(self.replay()[0], 0)
        np.testing.assert_array_equal(self.inverse, 0xffffffff)


class PanelKernelTests(PanelKernelFixture):
    def test_lru_and_failed_fill_recovery(self):
        self.prepare()
        self.route[0, 0] = 5
        self.replay()
        self.route[0, 0] = 9
        np.testing.assert_array_equal(self.replay()[0, [72, 73, 79]], self.dest[1])
        # DM0 reports a failed write/read. Neither the new nor the old owner is safe.
        self.failed[0] = 1
        self.route[0, :2] = [9, 5]
        retry = self.replay()
        np.testing.assert_array_equal(retry[:2, 71], [3, 1])
        np.testing.assert_array_equal(retry[:2, 78], self.flag_address)
        np.testing.assert_array_equal(self.state[:7], [1, 3, 0, 1, 3, 2, 2])
        np.testing.assert_array_equal(self.failed, 0)
        dest = retry[:2, [72, 73, 79]].copy()
        hits = self.replay()
        np.testing.assert_array_equal(hits[:2, :3], dest)
        np.testing.assert_array_equal(hits[:2, [71, 72, 73, 78, 79]], 0)
        self.failed[0] = 0xffffffff
        self.route[:, 12] = 1
        np.testing.assert_array_equal(self.replay()[0], 0)
        np.testing.assert_array_equal(self.state[19:272:4], 384)
        self.assertEqual((self.failed[0], self.state[6]), (0, 4))

    def test_invalid_state_cannot_redirect_reads_or_writes(self):
        self.prepare(1)
        initial = self.state.copy()
        self.route[0, :2] = [5, 9]
        for idx, bad in [(5, 65), (5, 2), (5, 0xffffffff), (16, 0), (17, 65),
                         (18, self.flag_address), (272+5, 127)]:
            with self.subTest(idx=idx, value=bad):
                self.state[:] = initial
                self.state[idx] = bad
                jobs = self.replay()
                np.testing.assert_array_equal(jobs[:2, 71], [1, 3])
                np.testing.assert_array_equal(jobs[:2, [72, 73, 78, 79]], 0)
        self.state[:] = initial
        self.state[19] = 0xffffffff
        self.state[18] = self.flag_address  # Aligned but not a pinned destination.
        np.testing.assert_array_equal(self.replay()[:2, [72, 73, 78, 79]], 0)
        self.state[18] = initial[18]
        np.testing.assert_array_equal(self.replay()[0, [72, 73, 79]], self.dest[0])

    def test_wide_fill_retains_max_segment(self):
        self.prepare(1)
        self.route[:, 0] = 259  # One-based segment 128, offset zero.
        wide = self.replay()[0]
        np.testing.assert_array_equal(wide[:3], self.ram[259, 1:])
        np.testing.assert_array_equal(wide[[71, 72, 73, 78, 79]],
                                      [128, *self.dest[0][:2], self.flag_address, self.dest[0][2]])
        self.replay()
        np.testing.assert_array_equal(wide[:3], self.dest[0])
        np.testing.assert_array_equal(wide[[71, 72, 73, 78, 79]], 0)


class FullCacheTests(PanelKernelFixture):
    batch = 16

    def test_full_capacity_and_non_header_fills(self):
        self.prepare(64)
        self.route[:, :6] = np.arange(133, 133+2*96, 2).reshape(16, 6)
        jobs = self.replay()
        self.assertEqual(jobs[0, 77], 96)
        np.testing.assert_array_equal(jobs[:64, [72, 73, 79]], self.dest)
        np.testing.assert_array_equal(jobs[:64, 78], self.flag_address)
        np.testing.assert_array_equal(jobs[64:, [72, 73, 78, 79]], 0)
        np.testing.assert_array_equal(self.state[:4], [0, 64, 32, 64])
        hits = self.replay()
        np.testing.assert_array_equal(hits[:64, :3], self.dest)
        np.testing.assert_array_equal(hits[:, [72, 73, 78, 79]], 0)
        np.testing.assert_array_equal(self.stats[:4], [64, 0, 128, 0])


_KERNEL = r'''
#include <cstdint>
#include <cstring>
struct Edge { uintptr_t data, rows, pitch; };
static const Edge* edges;
static const uint32_t* runtime;
static uint32_t words, limit;
alignas(64) static uint8_t l1[350*1024];
template<class T> T get_arg_val(int i) {
    if (i < 3) return i != 0;
    if (uint32_t(i-3) >= words) throw 1;
    return runtime[i-3];
}
uintptr_t get_write_ptr(int) { return uintptr_t(l1)+16; }
template<int> struct TensorAccessorArgs {};
struct TensorAccessor {
    TensorAccessorArgs<0> args;
    uint32_t base, pitch;
    uintptr_t get_noc_addr(uint32_t row) const {
        if (!base || base%64 || base/64 > 12) throw 2;
        const auto& e = edges[base/64-1];
        if (row >= e.rows || pitch != e.pitch) throw 3;
        return e.data + row*pitch;
    }
};
// The queue in the L1 of the borrowed cores (kernels/v41_expert_fetch.hpp), if there are any: core k is at (12, 4+k), and its queue at address 64.
static uintptr_t boxes, box_bytes;
extern "C" void lend(uintptr_t data, uintptr_t bytes) { boxes = data; box_bytes = bytes; }
uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t address) {
    if (x < 12) return (uint64_t(x) << 8 | y) << 32 | address;                  // a core that sends the picks
    if (x > 12 || y < 4 || y > 7 || address < 64 || address >= 64+box_bytes) throw 6;
    return boxes + (y-4)*box_bytes + address-64;
}
void check(uintptr_t ptr, uint32_t n, uintptr_t other) {
    const bool l1 = other >= boxes && other < boxes+4*box_bytes;
    if (l1 && ((ptr ^ (other-boxes))%16 || other+n > boxes+((other-boxes)/box_bytes+1)*box_bytes)) throw 7;
    if (ptr%(l1 ? 16 : 64) || ptr < get_write_ptr(0) || ptr+n > get_write_ptr(0)+limit) throw 4;
}
void noc_async_read(uintptr_t src, uintptr_t dst, uint32_t n) {
    check(dst, n, src);
    std::memcpy((void*)dst, (void*)src, n);
}
void noc_async_write(uintptr_t src, uintptr_t dst, uint32_t n) {
    check(src, n, dst);
    std::memcpy((void*)dst, (void*)src, n);
}
void noc_async_read_barrier() {}
void noc_async_write_barrier() {}
void noc_async_atomic_barrier() {}
static uint32_t told;                       // to the cores that send the picks
void noc_semaphore_inc(uint64_t address, uint32_t n) { told += n*uint32_t(address >> 32); }
extern "C" uint32_t signals() { return told; }
#define GRAPH_SIDE 0
#include "v41_expert_jobs.cpp"
extern "C" int run(const Edge* e, const uint32_t* rt, uint32_t count, uint32_t scratch) {
    edges = e; runtime = rt; words = count; limit = scratch;
    if (limit+16 > sizeof l1) return 5;
    try { kernel_main(); } catch (int error) { return error; }
    return 0;
}
'''
