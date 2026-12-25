"""speed_host: device microbenchmark of host-pinned -> L1 PCIe reads (kernels/speed_host.cpp).

Never asserts a speed. Prints one TSV row per configuration ('speed_host' prefix):
name, segment (thp/4k), noc, cores, tasks, request bytes, requests per barrier,
fill, bytes per task, median device GB/s (1350 ticks/us, max end - min start),
median host GB/s (submit..synchronize). Data is checked on both NoCs first.
"""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rapidtt import weight_dma
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.host_pages import WeightPages

SEG = 1 << 30
PAGE = 3456
STRIPE = 20*PAGE      # one Gate+Up lane stripe (Down: 9 pages)
TOTAL = 32*STRIPE     # bytes per task
SINK = 8192           # 3,456-byte sink pages
TICKS = 1350.0


def configs():
    """(name, segment, noc, cores, chunk, k, fill, dual, base, total)."""
    c = []
    add = lambda name, seg='thp', noc=0, cores=110, chunk=PAGE, k=20, fill=0, dual=False, base=0, total=TOTAL: \
        c.append((name, seg, noc, cores, chunk, k, fill, dual, base, total))
    add('prod-replica', fill=1)                       # read 20 pages, barrier, copy out, barrier
    add('prod-replica-2stripes', k=40, fill=1)
    for k in (1, 4, 20, 40, 80):
        add(f'page-k{k}', k=k)
    for chunk, k in ((2*PAGE, 10), (4*PAGE, 5), (16384, 4), (STRIPE, 1), (16384, 1), (16384, 8), (16384, 16), (STRIPE, 4)):
        add(f'chunk{chunk}-k{k}', chunk=chunk, k=k)
    for cores in (1, 2, 4, 8, 16, 32, 55):
        add(f'cores{cores}', cores=cores)
        add(f'cores{cores}-16k-k8', cores=cores, chunk=16384, k=8)
    add('align4k-4096-k17', chunk=4096, k=17)
    add('mis64-4096-k17', chunk=4096, k=17, base=64)
    for seg in ('4k',):
        add('4k-page-k20', seg=seg)
        add('4k-page-k80', seg=seg, k=80)
        add('4k-16k-k8', seg=seg, chunk=16384, k=8)
        add('4k-prod-replica', seg=seg, fill=1)
    add('noc1-page-k20', noc=1)
    add('noc1-16k-k8', noc=1, chunk=16384, k=8)
    add('noc1-prod-replica', noc=1, fill=1)
    add('dual-page-k20', dual=True)
    add('dual-16k-k8', dual=True, chunk=16384, k=8)
    add('dual-prod-replica', dual=True, fill=1)
    add('dual-4k-page-k20', seg='4k', dual=True)
    return c


class ConfigTests(unittest.TestCase):
    def test_grid_fits_one_program(self):
        for name, seg, noc, cores, chunk, k, fill, dual, base, total in configs():
            ring = max(k*chunk, chunk)
            self.assertLessEqual(ring+128, 350*1024, name)
            self.assertTrue(chunk % 64 == 0 and base % 64 == 0 and total % chunk == 0, name)
            tasks = cores*(2 if dual else 1)
            self.assertLessEqual(tasks*total+base, SEG, name)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free Blackhole device')
class RamRateDeviceTests(unittest.TestCase):
    def test_pcie_read_rates(self):
        import ttnn as tt

        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        payload = (np.arange(SEG//4, dtype=np.uint32)*np.uint32(2654435761)) ^ np.uint32(0x5bd1e995)
        metas = {}
        for name, huge in (('thp', weight_dma.HUGE), ('4k', 1 << 62)):
            with patch.object(weight_dma, 'HUGE', huge):
                pages = WeightPages(tt, card, private=True)
                self.addCleanup(pages.close)
                pages.reserve([SEG], segment_bytes=SEG)
                pages.add(payload)
                metas[name] = pages.finish()
        raw = payload.view(np.uint8)
        storage = Storage(SimpleNamespace(tt=tt, cards=[card]), 0, 1)
        self.addCleanup(storage.close)
        g = Graph(storage, 0, 1, [])
        out, sink = g.empty(256, 16), g.empty(SINK, PAGE//4)
        R0, R1 = tt.DataMovementProcessor.RISCV_0, tt.DataMovementProcessor.RISCV_1

        def run(meta, noc, cores, chunk, k, fill, dual, base, total):
            tasks = cores*(2 if dual else 1)
            ring = max(k*chunk, chunk)
            stride = (SEG-base-total)//max(tasks-1, 1)//4096*4096 if tasks > 1 else 0
            stride = min(stride, 64 << 20)
            g.op('speed_host', [meta, out, sink], [0, chunk, k, total, stride, fill, ring, base, PAGE, SINK],
                 work=tasks, scratch=ring+128, dual=dual)
            fn, tensors, program = g.ops.pop()
            sides = [(R0, tt.NOC.NOC_0), (R1, tt.NOC.NOC_1)] if dual else \
                [(R1, tt.NOC.NOC_1) if noc else (R0, tt.NOC.NOC_0)]
            kernels = list(program.kernels)
            self.assertEqual(len(kernels), len(sides))
            for kernel, (proc, n) in zip(kernels, sides):
                kernel.config = tt.DataMovementConfigDescriptor(proc, n)
            program.kernels = kernels
            t = time.perf_counter()
            fn(tensors, program)
            tt.synchronize_device(card)
            host = time.perf_counter()-t
            rows = out.cpu().to_numpy()[:tasks].astype(np.uint64)
            self.assertTrue((rows[:, 4] == total).all())
            t0 = rows[:, 0] | (rows[:, 1] << np.uint64(32))
            t1 = rows[:, 2] | (rows[:, 3] << np.uint64(32))
            span = float(t1.max()-t0.min())/TICKS
            return tasks*total/span/1e3, tasks*total/host/1e9

        # Data first: one task, one 20-page stripe through the sink, each NoC.
        for noc in (0, 1):
            for base in (0, 64*977):
                run(metas['thp'], noc, 1, PAGE, 20, 1, False, base, STRIPE)
                got = sink.cpu().to_numpy()[:20].view(np.uint8).ravel()
                np.testing.assert_array_equal(got, raw[base:base+STRIPE], f'noc{noc} base{base}')
        print('speed_host\tcheck\tdata equal on NoC0 and NoC1', flush=True)
        print('speed_host\tname\tseg\tnoc\tcores\ttasks\tchunk\tk\tfill\tbytes_per_task\tdevice_GBps\thost_GBps', flush=True)
        for name, seg, noc, cores, chunk, k, fill, dual, base, total in configs():
            dev, host = zip(*(run(metas[seg], noc, cores, chunk, k, fill, dual, base, total) for _ in range(3)))
            print(f'speed_host\t{name}\t{seg}\t{"0+1" if dual else noc}\t{cores}\t{cores*(2 if dual else 1)}\t{chunk}\t{k}\t'
                  f'{fill}\t{total}\t{np.median(dev):.2f}\t{np.median(host):.2f}', flush=True)


if __name__ == '__main__':
    unittest.main()
