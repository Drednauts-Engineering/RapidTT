"""CPU proofs for the new rectangles, L1 lifetime, dispatch, scatter and K spans."""
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
import unittest
import numpy as np
from rapidtt.spec import LAYOUT,MODEL
from rapidtt.v41 import l1_slab, parallel, weight_shares
from tests.test_v41_step_transfers import engine, w


def args(k):
    return {(x,y):v for x,c in k.runtime_args.items() for y,v in c.items()}


def stripes(k,expected):
    items=[i for row in args(k).values() for i in range(row[3],row[3]+row[4])]
    assert sorted(items)==list(expected),items
    assert len(items)==len(set(items))


class Rectangles(unittest.TestCase):
    def test_dispatch(self):
        for mode in w.MODES:
            for b in (1,4,5,6,7,8):
                for rank in (0,1):
                    e=engine(rank,mode)
                    s=w.v.build_step(e,b,True)
                    try:
                        cnt=Counter();seen=[];largest=0
                        for q in s.queues:
                            for fn,t,d in q.ops:
                                if fn is not q.tt.generic_op:continue
                                k=d.kernels[0]
                                src=Path(k.kernel_source).stem
                                cfg=dict(k.defines)
                                largest=max(largest,sum(d.cbs))
                                if src=='v41_weight_stream_io' and len(d.kernels)==9:
                                    # O_b, and beside it the gates of the residual streams: their product and what comes behind it
                                    v,tail=d.kernels[3],d.kernels[6]
                                    self.assertEqual((cfg['RAPIDTT_STRIPES'],Path(v.kernel_source).stem,dict(v.defines)['VEC_HC']),('40','v41_fpu_products_io','1'))
                                    parts=[set(args(x)) for x in (k,v,tail)]
                                    self.assertEqual(parts[0],{(x,y) for x in range(3,8) for y in range(8)})
                                    self.assertEqual([len(p) for p in parts],[40,62,8])
                                    self.assertEqual(len(set.union(*parts)),110)
                                    stripes(k,range(40))
                                    cnt['HC']+=1
                                elif src=='v41_weight_stream_io' and len(d.kernels)==8:
                                    # Q_b of the owner's hub, below the cores that make the records of his queries, keys and values meanwhile, and those that send
                                    # these and the result of Q_a to the other cards
                                    self.assertEqual([Path(v.kernel_source).stem for v in d.kernels[3:]],['v41_attention_inputs_io']*2+['v41_attention_inputs_compute']+['v41_direct_send']*2)
                                    self.assertEqual(set(args(k)),{(x,y) for x in range(11) for y in range(2,10)})
                                    makes,sends=set(args(d.kernels[5])),{c for v in d.kernels[6:] for c in args(v)}
                                    self.assertEqual({y for x,y in makes|sends},{0,1})
                                    self.assertFalse(makes&sends)
                                    self.assertEqual(len(makes),min(2*b,22-len(sends)))
                                    stripes(k,range(256))
                                    cnt['Q_b']+=1
                                elif src=='v41_weight_stream_io' and len(d.kernels)==4:
                                    # Q_b of the other cards, and beside it the core that waits for these records
                                    wait,=args(d.kernels[3])
                                    self.assertEqual(Path(d.kernels[3].kernel_source).stem,'v41_direct_wait')
                                    self.assertNotIn(wait,args(k))
                                    stripes(k,range(256))
                                    cnt['beside']+=1
                                elif src=='v41_weight_stream_io' and len(d.kernels)>3:
                                    v=d.kernels[3]
                                    self.assertEqual(len(d.kernels),6)
                                    self.assertEqual(cfg['RAPIDTT_BFP_PHASE'],'2')
                                    left,right=set(args(k)),set(args(v))
                                    self.assertFalse(left&right)
                                    box=Path(v.kernel_source).stem
                                    cnt[box]+=1
                                    stripes(k,range(256))
                                    if box=='v41_weight_stream_io':
                                        self.assertEqual(left,{(x,y) for x in range(7) for y in range(10)})
                                        self.assertEqual(right,{(x,y) for x in range(7,11) for y in range(4 if rank else 8)})
                                        stripes(v,range(16 if rank else 32))
                                        self.assertEqual(v.compile_time_args[1],20)
                                        self.assertNotIn('RAPIDTT_BFP_PHASE',dict(v.defines))
                                    else:
                                        self.assertEqual(box,'v41_index_top_io')
                                        self.assertEqual(left,{(x,y) for x in range(11) for y in range(8)})
                                        self.assertEqual(right,{(x,8) for x in range(b)})
                                    self.assertGreaterEqual(min(x[3] for x in args(k).values()),0)
                                if src=='v41_fpu_products_io' and len(d.kernels)>6:
                                    cnt['Router']+=1
                                    self.assertEqual(cfg['VEC_HC'],'0')
                                    self.assertEqual({11*y+x for x,y in args(k)},set(range(20,104)))
                                    choosers={11*y+x for x,y in args(d.kernels[3])}
                                    self.assertEqual(choosers,{*range(104,110)}|({8,9} if b>6 else set()))
                                    # Four cores beside it send X to two cards.
                                    self.assertEqual([Path(v.kernel_source).stem for v in d.kernels[6:]],['v41_direct_send']*2)
                                    for v in d.kernels[6:]:
                                        ports={11*y+x for x,y in args(v)}
                                        self.assertEqual(len(ports),4)
                                        self.assertTrue(max(ports)<20)
                                        self.assertFalse(ports&choosers)
                                if 'TURBO_QA' in cfg:
                                    cnt['A']+=1
                                    self.assertEqual((k.compile_time_args[1],cfg['RAPIDTT_STRIPES']),(20,'56'))
                                    stripes(k,range(56))
                                if 'TURBO_STATE' in cfg:
                                    cnt['state']+=1
                                    self.assertEqual(cfg['TURBO_STATE'],'1' if b==6 else '2')
                                    self.assertEqual(len(args(k)),99 if b==6 else 110)
                                    self.assertEqual({a[2] for a in args(k).values()},{16*b})
                                if src=='v41_weight_stream_io' and cfg['RAPIDTT_STRIPES']=='400':
                                    self.assertEqual(q.card,1)
                                    self.assertEqual(tuple(t[-1].shape),(25*b,512))
                                    lo=len(seen)*80
                                    stripes(k,range(lo,lo+80));seen.append(t[-1])
                                    self.assertEqual(k.compile_time_args[1],24)
                                    self.assertNotIn('RAPIDTT_BFP_PHASE',cfg)
                        self.assertEqual(len(seen),5)
                        self.assertTrue(all(t is seen[0] for t in seen))
                        self.assertEqual(cnt['v41_index_top_io'],0)          # the owner has time for Q_b while the other cards compute their queries of the index
                        self.assertEqual(cnt['v41_weight_stream_io'],(3-2*rank)*(b>=6))
                        self.assertEqual(cnt['state'],(74+4*rank)*(6<=b<=8))
                        self.assertEqual(cnt['A'],20*(b>=5))
                        # The router beside its sends, and the gates beside O_b, for four rows and more.
                        self.assertEqual(cnt['Router'],20*(4<=b<=8))
                        self.assertEqual(cnt['HC'],20*(4<=b<=8))
                        # Not in the layers that search the index: there the owner computes Q_b while the other cards compute the queries.
                        searches={i for i,x in enumerate(MODEL.layers) if x.mixer.lookup and x.mixer.lookup.selector==i}
                        mine={i for i in range(len(MODEL.layers)) if LAYOUT.layer_rank(i)==rank}
                        self.assertEqual(cnt['Q_b'],len(mine-searches)*(b>=5))
                        self.assertEqual(cnt['beside'],(2*len(MODEL.layers)-len(mine)-2*len(searches)+len(mine&searches))*(b>=5))
                        self.assertLess(largest+l1_slab.STRIDE+2*512+64,w.L1_FOR_PROGRAMS)
                        print(mode,rank,b,'max CB upper bound',largest,dict(cnt),flush=True)
                    finally:s.close()

    def test_engram_pin(self):
        name=l1_slab.ENGRAM
        n=400*25
        for rank in (0,1):
            rows=np.arange(rank*n,rank*n+n,dtype='I')[:,None]
            pages=np.broadcast_to(rows,(n,2176)).copy()
            d=NS(pinned={},pin_bytes=[0,0],tp_segments={name:pages})
            def pin(card,payload):
                self.assertEqual(card,1)
                np.testing.assert_array_equal(payload[:,0],rows[:,0]);return 0x200
            d.pin=pin
            widths={}
            weight_shares.pin(d,rank,NS(name=name,shape=(25600,6144)),widths)
            self.assertEqual(widths,{(1,0x200):8})
            self.assertEqual(d.pin_bytes,[0,87040000]);self.assertFalse(d.tp_segments)
            self.assertEqual(d.pinned,{name+parallel.SUFFIX:(1,12800,6144,0x200)})
