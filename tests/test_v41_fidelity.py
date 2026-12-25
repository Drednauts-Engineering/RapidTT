"""No device required: guard the activation/weight and H32 scope of the phase switch."""
from types import SimpleNamespace as NS
import unittest
import json
from pathlib import Path
import numpy as np
from rapidtt.v41 import weight_stream, expert_store, expert_products
from tests.test_v41_weight_stream import StreamPlanTests as _Plan
from tests import test_v41_expert_products

fixture=_Plan._descriptor_fixture
del _Plan

class PhasePlan(unittest.TestCase):
    def test_stream(self):
        tt,device,_=fixture()
        tt.ComputeConfigDescriptor.side_effect=NS
        tt.CBFormatDescriptor.side_effect=lambda *a:a
        def buf(shape,dt):
            return NS(buffer_address=lambda:0x11000,shape=shape,dtype=dt,
                      buffer_page_size=lambda:shape[1]*(2 if dt==tt.bfloat16 else 4))
        def bf(*shape):return buf(shape,tt.bfloat16)
        jobs=buf((1,80),tt.uint32)
        for dims in ((8192,1280,1,weight_stream.SECOND),weight_stream.OA_SLICE,(1280,8192,1,weight_stream.SECOND),
                     *weight_stream.EXPERT,*weight_stream.QKV,*weight_stream.OUTPUT):
            for m in (4,8):
                n,k,groups,mode=dims
                for bits in (4,8,16):
                    # Production OA needs a 2KiB middle; these mocks exercise the actual tile layout.
                    page=2048 if dims==weight_stream.OA_SLICE else None
                    y=buf((m,n),tt.uint32)
                    middle=bf(*weight_stream.midtile_shape(dims,m,page))
                    native=mode in (weight_stream.GATE,weight_stream.QUERY,weight_stream.GROUPED)
                    x,z=(bf(m*groups,k),middle) if native else (middle,y)
                    if bits==16 and dims in weight_stream.EXPERT:
                        continue                # BFP only
                    shared=dict(target_shared=True,shared_cast=0x2000,shared_width=2304) if m==8 and bits==4 else dict(target_shared=True)
                    if m==8 and bits==8 and dims==weight_stream.EXPERT[1]:
                        continue                # no multicast: the shared expert is BFP4
                    d=weight_stream.descriptor(tt,device,dims,x,z,jobs,1,y,m,bits=bits,midtile=True,mid_page=page,
                                        mailbox=0x1000,**(shared if dims in weight_stream.EXPERT else {}))
                    phase=int(dict(d.kernels[-1].defines).get('RAPIDTT_BFP_PHASE','0'))
                    enabled = m==8 and bits==4 and dims not in weight_stream.QKV+weight_stream.OUTPUT
                    self.assertEqual(phase,2 if enabled else 0)
                    self.assertIs(d.kernels[-1].config.math_fidelity,tt.MathFidelity.HiFi2 if phase else tt.MathFidelity.HiFi4)
                    self.assertTrue(d.kernels[-1].config.fp32_dest_acc_en)

    def test_rotations_and_ep(self):
        self.assertEqual(set(np.unique(expert_store.hadamard_tile().view('H')).tolist()),{0x3e35,0xbe35})
        for m in (2,4,8):
            for mode,dims in enumerate(weight_stream.EXPERT):
                for cold in (False,True):
                    rot=mode==0 and m==8
                    tt,d=test_v41_expert_products.program(dims,m,cold=cold,xcast=rot,middle=128)
                    defs=dict(d.kernels[-1].defines)
                    self.assertIs(d.kernels[-1].config.math_fidelity,tt.MathFidelity.HiFi4)
                    self.assertEqual('EXPERT_XROT' in defs,rot)
                    self.assertEqual(defs.get('RAPIDTT_BFP_PHASE'),'2' if mode==0 and m==8 else None)

    def test_no_hc_fold(self):
        cfg=json.loads((Path(weight_stream.__file__).resolve().parents[2]/'config/official.json').read_bytes())
        for i in range(40):
            for role in ('attn','ffn'):
                prefix=f'blk.{i}.'
                spec=cfg['tensors'][prefix+'hc_'+role+'_fn.weight']
                self.assertEqual(spec['shape'],[24,20480])
                self.assertEqual(cfg['tensors'][prefix+role+'_norm.weight']['shape'],[5120])
