"""The dispatch of experts that have a copy on the other card, through the actual C++."""
from pathlib import Path
import ctypes as ct
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
import numpy as np
from rapidtt.v41.expert_packets import matrix_bytes
from rapidtt.v41.graph import Storage
from tests import test_v41_expert_jobs as dev, test_v41_expert_replacement as panel


READY=0x90000


class Dispatch(unittest.TestCase):
    def test_jobs(self):
        # Real TI RAM backing + matching unpadded x16 seed for ID8.
        n=matrix_bytes(1)
        for b in (1,6,8):
            d=dev.resident(panel_cache=True,
                mirror_layers={2},mirror_bank={(2,0):(0x1000,0x2000,0x3000),(2,2):(0x4000,0x5000,0x6000)},
                expert_set=dev.store(wire_bits=lambda l,e:0xf0,wire_parts=lambda l,e:(n,)*3),
                panel_slots={2:((8,0x10000,0x20000,0x30000),)},ram={(2,8):(0,0),(2,10):(0,3*n)})
            for i in range(4):d.plan.bank[2,2*i]=(0x51+i%2,64,128,192)
            for e,k in ((8,0),(10,3*n)):d.plan.bank[2,e]=(0x1f1,k,k+n,k+2*n)
            with tempfile.TemporaryDirectory() as tmp:
                api=Path(tmp)/'api/dataflow/dataflow_api.h';api.parent.mkdir(parents=True);api.touch()
                runs=[]
                for card in (0,1):
                    # The line with the picks is behind the other buffers (_KERNEL finds them by their number).
                    line=NS(shape=(1,16),buffer_address=lambda at=64*(9 if card else 11):at)
                    ts,op,_=panel.build(Storage(d,0,1),card,b,picks=line,tells=() if card else (READY,1,2,3,4))
                    self.assertEqual(op['also'],[line]);ts=[*ts,np.zeros((1,16),'I')]
                    lib=Path(tmp)/f'dispatch{card}.so'
                    subprocess.run(['c++','-std=c++20','-O2','-shared','-fPIC','-I',tmp,'-I',panel.KERNELS,
                        *(f'-D{k}={x}' for k,x in op['defines'].items()),'-x','c++','-','-o',lib],
                        input=panel._KERNEL,text=True,check=True)
                    fn=ct.CDLL(str(lib)).run
                    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint32,ct.c_uint32]
                    runs.append((ts,op,fn))
                    signals=signals if card else ct.CDLL(str(lib)).signals
                for slots,delay,expected in (([0,2],0,[0,1]),([0,2],50,[0,0]),([8,0],0,[0,1]),
                        ([4,6,0,2],0,[0,1,0,1]),([10,0,2],50,[0,1,1]),([10,0,2],50,[0,0,0]),
                        ([0,0,2],0,[0,None,1]),([1000],0,[None])):
                    route=np.full((b,32),0xffffffff,'I');route[:,12]=0
                    route[:,:len(slots)]=slots;route[:,6:12]=0x7fc00000
                    if b>1: route[-1,12]=1
                    inv,told=[],signals()
                    for card,(ts,op,fn) in enumerate(runs):
                        ts[0][:]=route
                        if card:ts[-1][:]=runs[0][0][-1]            # what the hub has picked
                        edges=np.asarray([(t.ctypes.data,len(t),t.strides[0]) for t in ts],np.uintp)
                        own=len(ts)-1
                        args=np.asarray([*range(64,64*(own+1),64),*op['args']],'I');args[own+1]=delay
                        self.assertEqual(fn(edges.ctypes.data,args.ctypes.data,len(args),op['scratch']),0)
                        np.testing.assert_array_equal(ts[0],route);inv.append(ts[5])
                        count=ts[6][0,77];self.assertLessEqual(count,len(set(slots)))
                        if card:self.assertFalse(ts[6][:count,71].any())
                    self.assertEqual(signals()-told,(1<<8|2)+(3<<8|4))      # both cores that send them, once
                    for i,want in enumerate(expected):
                        for card in (0,1):
                            np.testing.assert_array_equal(inv[card][:max(1,b-1),i]!=0xffffffff,card==want)
                            if b>1:self.assertEqual(inv[card][-1,i],0xffffffff)
