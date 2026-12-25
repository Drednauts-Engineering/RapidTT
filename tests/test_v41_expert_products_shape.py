"""Check the complete EP geometry including the rank-1 cold + warm cap."""
from types import SimpleNamespace as NS
import unittest
from rapidtt.v41 import weight_stream, expert_products
from tests import test_v41_expert_products as fast


class EpStream(unittest.TestCase):
    def test_limits_and_views(self):
        dev = NS(compute_with_storage_grid_size=lambda:NS(x=11,y=10))
        maxima = [0,0]
        for card in (0,1):
            for dims in weight_stream.EXPERT:
                gate = dims[3] == weight_stream.GATE
                blocks = dims[1]//256
                for m in (1,2,4,8):
                    for cast in range(2 if gate and m == 8 else 1):
                        for warm in (False,True):
                            tt = fast.mock_tt()
                            tt.TileDescriptor.side_effect = lambda *args: args
                            d = expert_products.descriptor(tt,dev,dims,fast.buf(),fast.buf(),fast.buf(),m,slots=48,
                                warm=warm,hadamard=0x1000 if gate else 0,mailbox=0x2000,
                                middle=0x3000,pages=fast.buf() if not card else None,
                                xcast=bool(cast))
                            cap,size = fast.cb_table(d)
                            self.assertTrue(all(cap[i]==2*blocks*8 for i in (1,4,6,14)))
                            self.assertEqual(cap[0],blocks*8*(1 if gate else 2))
                            used = sum(b for b,_ in d.cbs)
                            maxima[card] = max(maxima[card],used)
                            self.assertLessEqual(used,(1_133_248,1_199_680)[card])
                            self.assertLessEqual(used,weight_stream.EXPERT_CB_BYTES)
                            self.assertFalse(card and any(cap[i] for i in (12,13,15,23)))
                            if warm or not card:
                                packed, = [f for _,f in d.cbs if 17 in [v[0] for v in f]]
                                self.assertEqual({i for i,*_ in packed},{17,19}|({18} if warm else set()))
                                self.assertIn((17,320,tt.uint32,(4,16,False)),packed)
                                self.assertEqual(size[20],4096)
                                self.assertEqual(cap[20]%expert_products.burst(blocks),0)
                                self.assertEqual(cap[17],cap[19])
        print(f'EP-STREAM peak CB bytes incl. worst mixed paths, c0={maxima[0]} c1={maxima[1]}',flush=True)
