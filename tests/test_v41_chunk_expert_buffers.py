"""The circular buffers of the experts of a chunk (chunk_expert_products.py): each data mover has a ring of its own for the packets. CPU only."""
from types import SimpleNamespace as NS
import unittest

from rapidtt.v41 import chunk_expert_products


def _fake_tt():
    class _Obj:
        def __init__(self, *a, **kw):
            self.a, self.kw = a, kw
            for k, v in kw.items():
                setattr(self, k, v)
    return NS(
        bfloat16=0, bfloat4_b=1, uint32=2, float32=3,
        CoreCoord=lambda x, y: (x, y),
        CoreRange=lambda a, b: (a, b),
        CoreRangeSet=lambda rs: rs,
        RuntimeArgs=lambda: [[None] * 10 for _ in range(11)],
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


class Buffers(unittest.TestCase):
    def test_gate_and_down(self):
        tt = _fake_tt()
        buf = lambda addr: NS(buffer_address=lambda: addr, shape=(1, 1))
        # A ring has the exponents of the tiles, too (load_made in v41_chunk_expert_products_io.cpp).
        for gate, exp_cb, exp_cb20 in ((True, 1008512, 32), (False, 1005824, 24)):
            ops = []
            g = NS(
                tt=tt, card=0, dev=NS(expert_set=NS(warm_packet=1920)),
                device=NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10)),
                weights={'jobs.cast': buf(0x1000), 'expert_store.hadamard': buf(0x2000)},
                const=lambda a: buf(0x2000),
                append=lambda fn, io, desc: ops.append(desc),
            )
            sz = chunk_expert_products.grouped(g, buf(0x10000), buf(0x20000), buf(0x30000), buf(0x40000),
                            buf(0x50000), gate, buf(0x60000), buf(0x70000))
            self.assertEqual(sz, exp_cb)
            self.assertLessEqual(sz, 1015808)
            defs = dict(ops[0].kernels[0].defines)
            self.assertEqual(defs['EXPERT_WARM'], '2')
            self.assertEqual(defs['EXPERTS_CB20_PAGES'], str(exp_cb20))
            self.assertEqual(defs['EXPERTS_TI_TRID'], str(chunk_expert_products.GU_TI_TRID if gate else chunk_expert_products.DN_TI_TRID))
            self.assertEqual(defs['EXPERTS_TI_ALL'], str(chunk_expert_products.DN_TI_ALL))
            self.assertEqual(defs['EXPERTS_TI_CHUNK'], str(int(chunk_expert_products.GU_TI_CHUNK if gate else chunk_expert_products.DN_TI_CHUNK)))
            self.assertEqual(defs['EXPERTS_BANDS'], '6' if gate else '5')


if __name__ == '__main__':
    unittest.main()
