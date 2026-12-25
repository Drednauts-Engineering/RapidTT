"""The packets of experts in a chunk (chunk_expert_products.py): the kernels read the kind that the homes on the card have. CPU only."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.v41 import trits, chunk_expert_products


class Packets(unittest.TestCase):
    def test_the_kind_of_the_store(self):
        def _fake_tt():
            class _Obj:
                def __init__(self, *a, **kw):
                    self.a, self.kw = a, kw
                    for k, v in kw.items():
                        setattr(self, k, v)
            def _rt():
                return [[None]*10 for _ in range(11)]
            return NS(
                bfloat16=0, bfloat4_b=1, uint32=2, float32=3,
                CoreCoord=lambda x, y: (x, y),
                CoreRange=lambda a, b: (a, b),
                CoreRangeSet=lambda rs: rs,
                RuntimeArgs=_rt,
                TensorAccessorArgs=lambda t: NS(get_compile_time_args=lambda: [2, 2048]),
                KernelDescriptor=lambda **kw: _Obj(**kw),
                ComputeConfigDescriptor=lambda **kw: _Obj(**kw),
                DataMovementConfigDescriptor=lambda *a, **kw: _Obj(*a, **kw),
                DataMovementProcessor=NS(RISCV_0=0, RISCV_1=1),
                NOC=NS(NOC_0=0, NOC_1=1),
                MathFidelity=NS(HiFi4=4),
                UnpackToDestMode=NS(UnpackToDestFp32=1, Default=0),
                CBFormatDescriptor=lambda *a, **kw: _Obj(*a, **kw),
                CBDescriptor=lambda sz, cores, fmts: _Obj(sz=sz, cores=cores, fmts=fmts),
                TileDescriptor=lambda *a, **kw: _Obj(*a, **kw),
                ProgramDescriptor=lambda **kw: _Obj(**kw),
                generic_op=lambda io, desc: None,
            )
        def _build(warm_packet):
            tt = _fake_tt()
            ops = []
            buf = lambda addr: NS(buffer_address=lambda: addr, shape=(1, 1))
            g = NS(
                tt=tt, card=0, dev=NS(expert_set=NS(warm_packet=warm_packet)),
                device=NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10)),
                weights={'jobs.cast': buf(0x1000), 'expert_store.hadamard': buf(0x2000)},
                const=lambda a: buf(0x2000),
                append=lambda fn, io, desc: ops.append(desc),
            )
            sz = chunk_expert_products.grouped(g, buf(0x10000), buf(0x20000), buf(0x30000), buf(0x40000),
                            buf(0x50000), True, buf(0x60000), buf(0x70000))
            defs = dict(ops[0].kernels[0].defines)
            return sz, defs['EXPERT_WARM']

        sz1, w1 = _build(1792)
        sz2, w2 = _build(1920)
        self.assertEqual((w1, w2), ('1', '2'))
        self.assertEqual(sz1, sz2)

    def test_both_kinds_have_the_same_weights(self):
        cxx = shutil.which('c++')
        if not cxx:
            self.skipTest('requires a C++ compiler')
        from rapidtt.v41.graph import KERNELS
        rng = np.random.default_rng(1920)
        raw = rng.integers(0, 243, size=(32, 1536), dtype='u1')
        p = np.empty((32, 1792), dtype='u1')
        p[:, :1536] = raw
        p[:, 1536:] = rng.integers(0, 256, size=(32, 256), dtype='u1')
        tb = trits.transcode(p)
        cb20_tb = np.zeros((32, 4096), dtype='u1')
        cb20_tb[:, :1920] = tb.view('u1').reshape(32, 1920)
        cb20_ti = np.zeros((32, 4096), dtype='u1')
        cb20_ti[:, :1792] = p

        # The function for the packets of host RAM stands in v41_chunk_expert_products_compute.cpp. It leaves its result as the other one does.
        u4c = (Path(KERNELS) / 'v41_chunk_expert_products_compute.cpp').read_text()
        ns_u4 = u4c[u4c.index('namespace chunk_trits {'):u4c.index('}  // namespace chunk_trits') + len('}  // namespace chunk_trits')]
        ns_shim = ns_u4.replace('namespace chunk_trits', 'namespace trits')
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / 'trits_only.hpp').write_text(ns_shim + '\n')
            exe = tmp / 'sim'
            subprocess.run([cxx, '-std=c++20', '-O2', '-DSHIFT_ARITHMETIC=0',
                            '-I', str(KERNELS), '-I', str(tmp), str(Path(__file__).with_name('tb_sfpu_sim.cpp')), '-o', str(exe)], check=True)
            def run(mode, data):
                out = subprocess.run([str(exe)], input=np.array([mode, len(data)], '<u4').tobytes() + data.tobytes(),
                                     stdout=subprocess.PIPE, check=True).stdout
                return np.frombuffer(out[:len(data) * 2048], 'u1').reshape(len(data), 2048), int(np.frombuffer(out[len(data) * 2048:], '<u8')[0])
            got_tb, cy_tb = run(1, cb20_tb)   # both contiguous, as mantissas() of v41_chunk_expert_products_compute.cpp has them
            got_ti, cy_ti = run(3, cb20_ti)   # chunk_trits::page()
            np.testing.assert_array_equal(got_tb, got_ti)
            self.assertEqual(cy_tb, 174)
            self.assertLess(cy_tb, cy_ti)


if __name__ == '__main__':
    unittest.main()
