"""VC 1 and VC 3: time from asking for the inputs of the experts to the first packet / all of them, beside the router.

    bin/rapidtt python -m tests.on_cards tests.test_v41_expert_input_reads.Reads
"""
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.kernel_files import KERNELS
from rapidtt.spec import HUB
from rapidtt.v41 import direct_wire as wire, kv_plan, l1_slab, fpu_products
from rapidtt.v41.graph import Graph, Storage
from tests import on_cards, v41_small

LANES = wire.LANES[wire.ACROSS, 0] + wire.LANES[wire.BESIDE, HUB]


def probe(g, msg, buf, at, apart, op):
    tt = g.tt
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*xy), tt.CoreCoord(*xy)) for xy in LANES])
    rt = tt.RuntimeArgs()
    for i, (a,b) in enumerate(LANES):
        rt[a][b] = [i%2, 2-i//2, msg.shape[0], at, msg.buffer_address(), int(apart)]
    kernels, cbs = [], [tt.CBDescriptor(wire.SEATS*4096, cores, [tt.CBFormatDescriptor(0, tt.uint32, 2048)])]
    for reader in True, False:
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if reader else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        kernels.append(tt.KernelDescriptor(kernel_source=str(Path(__file__).with_name('expert_input_reads.cpp')), core_ranges=cores, config=cfg, runtime_args=rt,
                          compiler_include_paths=[str(KERNELS)], defines=[('REQUEST_SEATS',str(wire.SEATS))]+[('REQUEST_READER','1')]*reader))
    tensors, desc = op or ([], tt.ProgramDescriptor())
    g.append(tt.generic_op, [*tensors, msg, buf], tt.ProgramDescriptor(kernels=[*desc.kernels,*kernels], cbs=[*desc.cbs,*cbs]))


class Reads(unittest.TestCase):
    def test_x(self):
        cards = on_cards.cards()
        self.addCleanup(cards.close)
        tt, card = cards.tt, cards.mesh
        rng = np.random.default_rng(1414)
        dev = NS(tt=tt, cards=[card,card], weight=lambda name: rng.standard_normal((384,5120),'f'))
        storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(storage.close)
        rounds = 1 if 'RAPIDTT_SIMULATED' in os.environ else 16
        for rows in 8, 6:
            g = Graph(storage, HUB, rows, [])
            self.addCleanup(g.close)
            slab = l1_slab.slab(g)
            msg = rng.integers(0,2**32,size=(rows*5,512),dtype='I')
            request, bias, x = g.const(msg), g.const(rng.standard_normal((1,384),'f')), g.empty(rows,5120)
            addr = l1_slab.slab(g, 'request.clocks', 4*rounds*128)
            buf = g.weights['request.clocks']
            results = []
            for i in range(rounds):
                for router in False, True:
                    for apart in (False, True) if not i%2 else (True, False):
                        at = addr + 128*(i*4+2*router+apart)
                        def alongside(op):
                            probe(g, request, buf, at, apart, op)
                        if router:
                            out = g.empty(rows,32)
                            g.vector_wire, g.next_router = alongside, slab
                            fpu_products.project(g, x, 'router', out, 384, 5120, tail=(bias,))
                            results.append(out)
                        else:
                            alongside(None)
            for fn, ts, desc in g.ops:
                fn(ts, desc)
            clocks = v41_small.read(buf).reshape(110,rounds,2,2,32)[[x+11*y for x,y in LANES]]
            expected = [int(msg[i%2::2,0].sum())*(2-i//2) % 2**32 for i in range(4)]
            np.testing.assert_array_equal(clocks[...,16], np.broadcast_to(np.array(expected)[:,None,None,None], clocks.shape[:-1]))
            first = v41_small.read(results[0])
            for out in results[1:]:
                np.testing.assert_array_equal(first,v41_small.read(out))
            print('X',rows,'rows, all lanes and router answers agree, samples',rounds,flush=True)
            if 'RAPIDTT_SIMULATED' in os.environ:
                continue
            delta = clocks[...,[17,1,18,2]]-clocks[...,0:1]
            for side, lanes in [('across',delta[:2]), ('beside',delta[2:,:,:,:,:2])]:
                us = lanes.max(0)/1350
                for r in 0,1:
                    for vc in 0,1:
                        v = us[:,r,vc]
                        print(side,'router',r,'VC',1+2*vc,'first / all, p10, p50, p90 us:', np.percentile(v,[10,50,90],axis=0).round(3).tolist(), flush=True)
