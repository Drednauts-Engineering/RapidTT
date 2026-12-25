"""Check production descriptors, not a hand-written communication schedule."""
from collections import Counter
from pathlib import Path
import unittest
from rapidtt.spec import LAYOUT, LEAF, MODEL
from rapidtt.spec.kernels import choose
from rapidtt.v41 import weight_stream
from rapidtt.v41.direct_wire import ACROSS, BESIDE, LANES
from tests import v41_draft, test_v41_step_homes as x
from tests.v41_transfers import CARD, COUNTS, PACKET, PIECE, PIECES, ROWS, SHARED, SOURCE, check, programs, rows, sends
w=x.w


def engine(rank,mode):
    return x.ProductionSteps().engine(rank,mode)


def leaving(desc):
    """(side, card, bytes, buffer) of all that leaves with a program."""
    return [(side,a[CARD],a[PIECE]*a[PIECES],a[SOURCE]) for side,a in sends(desc)]


def to_all(n):
    """The same, without the buffer, of n bytes from the owner's hub to all other cards."""
    return [(side,card,n) for side,card in ((ACROSS,0),(ACROSS,1),(BESIDE,1))]


def launches(e,order):
    """Which programs share a launch, and what follows what, in the queues of a rank."""
    counts=Counter()
    for q,i in order:
        op,t,desc=q.ops[i]
        if op is not q.tt.generic_op:continue
        k=desc.kernels[0]; defs=dict(k.defines)
        name=Path(k.kernel_source).stem
        if name=='v41_weight_stream_io' and Path(desc.kernels[-1].kernel_source).stem=='v41_direct_wait':
            assert defs['RAPIDTT_STRIPES']=='256' and not leaving(desc)     # Q_b, while the records of the owner come
            counts['records']+=1
            continue
        if any(Path(h.kernel_source).stem=='v41_direct_wait' for h in desc.kernels[1:]):
            assert name in ('v41_direct_send','v41_weight_prefetch_io')     # the columns of O_a, which all cards send and get at once, and weights: tests/test_v41_weight_prefetch.py
            counts['at once']+=bool(leaving(desc))
            continue
        beside=[] if name=='v41_direct_send' else leaving(desc)
        if name=='v41_expert_products_io': assert defs['EXPERT_COLD']==str(1-q.card)
        if name=='v41_hyper_streams_io' and 'RAPIDTT_STATE_REQUEST' in defs:
            if q.router_sends:
                assert 4<=q.batch<=8
                assert 'TURBO_TILE_ROUTER' in defs
                nxt=q.ops[i+1][2].kernels
                assert 'TURBO_ROUTE' in dict(nxt[0].defines) and len(nxt)==8
                counts['x']+=1
                continue
            assert leaving(q.ops[i+1][2])==[(*there,t[-1].buffer_address()) for there in to_all(10240*q.batch)]
            # Owner HC runs on the peer below B6, adding H traffic.
            j=next(j for j,(fn,_,dd) in enumerate(q.ops[i+2:]) if fn is q.tt.generic_op and
                   Path(dd.kernels[0].kernel_source).stem=='v41_fpu_products_io' and dict(dd.kernels[0].defines)['VEC_HC']=='0')+i+2
            assert Path(q.ops[j+1][2].kernels[0].kernel_source).stem=='v41_expert_jobs'
            counts['x']+=1
        there=[tuple(x[:3]) for x in beside]
        if name=='v41_expert_jobs':                   # the routes leave with the jobs of the owner's hub, and what the leaf computes of the mirrors
            picks=[(BESIDE,1,64)]*('DISPATCH_PICKS' in defs and not q.card)
            assert there in (picks,to_all(128*q.batch)+picks)
            counts['routes']+=there!=picks;counts['picks']+=bool(picks)
        elif beside and name=='v41_weight_stream_io':             # the owner's hub computes its Q_b while the result of Q_a leaves
            # and behind it, for steps of five rows or more, the records that it makes beside the two
            ways=[x[:2] for x in to_all(0)]
            assert defs['RAPIDTT_STRIPES']=='256' and sorted(x[:2] for x in there) in (sorted(ways),sorted(2*ways)) and not q.card
            counts['queries']+=1
        elif beside:
            inputs=to_all(10240*q.batch)            # the router; in three layers the leaf gets the mean of the streams for the draft, too
            assert name=='v41_fpu_products_io' and defs['VEC_HC']=='0' and there in (inputs,[*inputs,(BESIDE,1,10240*q.batch)])
            counts['request']+=1;counts['means']+=there!=inputs
        if name=='v41_weight_stream_io' and q.card and 'RAPIDTT_TIGHT_DOWN' in defs:
            counts['shared']+=1
            gu=q.ops[i-1][2].kernels[0]
            assert int(dict(gu.defines)['RAPIDTT_STRIPES'])==8*k.compile_time_args[1]
            if weight_stream.tile_m(q.batch)==8:
                for h in (k,gu):
                    dd=dict(h.defines)
                    assert dd['RAPIDTT_CAST']=='1'
                    assert int(dd['RAPIDTT_CAST_W'])*int(dd['RAPIDTT_CAST_H'])==int(dd['RAPIDTT_WORKERS'])<=int(dd['RAPIDTT_STRIPES'])
                    assert dd['RAPIDTT_BFP_PHASE']=='2'
        if name=='v41_weight_stream_io' and k.compile_time_args[2]==weight_stream.SECOND and defs['RAPIDTT_STRIPES']=='40':
            counts['out_b']+=1                                          # every card has a quarter of the columns
            if len(desc.kernels)>3:                                     # and the owner's hub the gates beside it
                gates=dict(desc.kernels[3].defines)
                assert Path(desc.kernels[3].kernel_source).stem=='v41_fpu_products_io' and gates['VEC_HC']==gates['HC_BESIDE']=='1' and not q.card
                counts['gates']+=1
        if name=='v41_expert_shared_io' and defs['POOL_GU']=='0':
            assert q.card and dict(q.ops[i-1][2].kernels[0].defines)['POOL_GU']=='1'
            counts['shared']+=1
        down=name=='v41_expert_products_io' and k.compile_time_args[2]==2
        for wd,a in rows(desc):
            # The rows of the leaf leave with its Down, which leaves these two cores free. Which of the pages go depends on the maps: tests/sim/return_wire.py.
            assert down and q.card and 'RAPIDTT_WIRE_DRAINED' not in wd and a[COUNTS]
            coords={(x,y) for x,col in k.runtime_args.items() for y in col}
            assert len(coords)==108 and not set(LANES[BESIDE,LEAF])&coords
            common=bool(int(wd['RAPIDTT_COMBINE_OWNER']))
            assert bool(a[SHARED])==common and a[ROWS]==q.batch and a[PACKET]==q.locals['fold.return',common].buffer_address()
            counts['rows']+=1
        if down: assert defs['RAPIDTT_WORKERS']==str(110-2*len(list(rows(desc))))
    return counts


class Fabric(unittest.TestCase):
    def test_all_queues(self):
        """Steps of one to eight rows, with a proposal of the draft model behind those that predict. Wider ones: test_v41_direct_order.py."""
        draft=v41_draft.proposal()
        for mode in w.MODES:
            engines=[engine(r,mode) for r in (0,1)]
            last=[]
            for b in (6,1,7,8,2,3,4,5):
                for predict in (True,False):
                    queues,first={},[]
                    for e in engines:
                        step=w.v.build_step(e,b,predict)
                        try:
                            counts=launches(e,step.order)
                            hub=choose('router',rows=b)=='sends'
                            self.assertEqual((counts['request'],counts['gates']),(20*hub,20*hub))
                            self.assertEqual(counts['queries'],(20-sum(LAYOUT.layer_rank(l)==e.storage.rank for l in MODEL.selectors))*(b>=5))
                            self.assertEqual((counts['x'],counts['routes'],counts['out_b'],counts['shared'],counts['at once']),(20,20,80,20,80))
                            self.assertEqual(counts['rows'],40*(choose('experts.return',rows=b)=='early'))
                            self.assertIn(counts['means'],(0,len(MODEL.draft.taps)))
                            queues.update(programs(e,step.order,step.transfers))
                            self.assertEqual(bool(step.early),predict)
                            if predict:
                                first+=[p for ps in programs(e,step.early.order,step.transfers).values() for p in ps]
                        finally:step.close()
                    with self.subTest(mode=mode,rows=b,predict=predict):
                        # The cut is behind the last transfer of the first layer: no card waits there for something that is sent behind the cut.
                        self.assertEqual(sorted(x[:2] for p in first for x in p.puts),sorted(x[:2] for p in first for x in p.takes))
                        now=[queues,draft] if predict else [queues]
                        check([*now,*now,*last,*now])
                        last=now
