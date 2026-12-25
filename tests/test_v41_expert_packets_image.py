"""The packets of an expert as the RAM of the host and as a compact home have them, against an independent count of their places. CPU only."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import numpy as np
from rapidtt.spec import PRECISION
from rapidtt.v41 import expert_packets, expert_products
from tests import test_v41_expert_products as fast
from tests.test_v41_trits import mapped


class Image(unittest.TestCase):
    def test_gddr_and_ram_from_same_swizzled_bytes(self):
        # The homes have the packets of the disk here (T1792-I). tests.test_v41_trits.Image has those that the engine uses (TB1920).
        store = expert_packets.NativeStore(replace(PRECISION, packing=dict(PRECISION.packing, card='t1792-i')), 0)
        store.warm = {(17,10)}
        store.index[17, 'rank0'] = {'10':{'calib_rank':200}}
        n = 1440*1792+1024
        store.wire[17] = {'10':{'calib_rank':200,'gu2':(1,0),'dn2':(1,n*2)}}
        store.stream[17, 'rank0'] = mapped(self,np.random.default_rng(17).integers(0,256,n*3,dtype='u1'))
        self.assertEqual(store.bits(17,10),0xf0)
        self.assertEqual(sum(store.parts(17,10)),7784448)
        for i,(g,h,k) in enumerate(zip(store.matrices(17,10),store.wire_matrices(17,10),(20,20,9),strict=True)):
            src = store.stream[17, 'rank0'][i*n:(i+1)*n]
            a = g.view('u1')
            self.assertEqual(a.shape,(1448,1792))
            np.testing.assert_array_equal(a[:1440].ravel(),src[:-1024])
            for replica in a[1440:]:
                np.testing.assert_array_equal(replica[:1024],src[-1024:])
                self.assertFalse(replica[1024:].any())
            stripe,block = np.divmod(np.arange(1440),k)
            offset = block*(1440//k)+8*(stripe//8)+(stripe+3*block+5)%8
            np.testing.assert_array_equal(h.view('u1')[:-1024],a[offset].ravel())
        store.stream[17, 'rank0'] = store.stream[17, 'rank0'][:-1]
        with self.assertRaises(ValueError):store.matrices(17,10)

    def test_peer_resources(self):
        for dims in fast.EXPERT:
            for m in (1,2,4,8):
                for cold in (False,True):
                    gate = dims[3]==fast.GATE
                    tt = fast.mock_tt()
                    desc = expert_products.descriptor(tt, NS(compute_with_storage_grid_size=lambda:NS(x=11,y=10)),
                        dims,fast.buf(),fast.buf(),fast.buf(),m,slots=48,pages=fast.buf() if cold else None,
                        warm=True,hadamard=8192 if gate else 0,mailbox=0x4000,
                        xcast=gate and m==8,early=not (gate or cold),
                        reply=None if (gate or cold) else (fast.buf(),fast.buf(),fast.buf()))
                    caps,sizes = fast.cb_table(desc)
                    self.assertEqual(bool(caps[15]),cold)
                    self.assertEqual(caps[20],dims[1]//256*(4 if gate and not cold else 2))     # two stripes in flight, one for a cold Gate
                    self.assertEqual(caps[21],caps[20])
                    self.assertEqual(caps[17],caps[18])
                    self.assertEqual(caps[17],caps[19])
                    self.assertEqual(caps[17],caps[20]*8)
                    self.assertLessEqual(sum(n for n,_ in desc.cbs),fast.weight_stream.EXPERT_CB_BYTES)
                    self.assertEqual(desc.kernels[2].config.math_fidelity,tt.MathFidelity.HiFi4)
