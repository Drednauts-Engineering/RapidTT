"""The programs of a step and where its commands are divided, on both ranks. CPU only."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

from rapidtt.spec import LAYOUT
from rapidtt.v41.direct_wire import ACROSS, BESIDE
from rapidtt.v41.executor import Step
from rapidtt.v41.kv_plan import LONG_CONTEXT
from tests.v41_graph import Census, engine
from tests.v41_transfers import CARD, PIECES, SOURCE, Addresses, sends


class SplitTests(unittest.TestCase):
    def test_actual_fifo_cut_and_payloads(self):
        for r in (0,1):
            e=engine(r); e.dspark=True; e.context=LONG_CONTEXT
            with patch('rapidtt.v41.executor.Graph',Addresses().of(Census)):
                s=Step(e,6,8,True)
            q,=s.groups
            # The IDs come first, then the seed of the draft and the gather of the logits.
            tail=[o for c in (getattr(s,'seed',None),getattr(s,'gather',None)) if c for o in c.order]
            # The host with the n-gram table begins its first layer behind the first one, and the rest behind the experts of that (Step.entry).
            self.assertEqual(bool(s.entry),r==LAYOUT.ngram_rank)
            self.assertEqual(s.early.order+(s.entry.order if s.entry else [])+s.commands.order+tail,s.order)
            if s.entry:
                gathers=[[i for a,i in part.order if a is q.g for fn,_,d in [a.ops[i]] if fn is a.tt.generic_op and Path(d.kernels[0].kernel_source).stem=='v41_engram_gather']
                         for part in (s.early,s.entry,s.commands)]
                self.assertEqual([len(some) for some in gathers],[0,1,1])
                self.assertEqual(gathers[2][0],s.commands.order[0][1])          # the first program of the hub behind the cut
            self.assertTrue(all(i==j for g in (q.g,q.peer) for i,j in enumerate(t for c,t in s.order if c is g)))
            # On the owner's layers the launch of the router sends the request to all other cards.
            request=[(side,args[CARD],Path(d.kernels[0].kernel_source).stem) for fn,_,d in q.g.ops if fn is q.g.tt.generic_op
                     for side,args in sends(d) if args[SOURCE]==q.request.buffer_address()]
            self.assertEqual(Counter(request),dict.fromkeys(((ACROSS,0,'v41_fpu_products_io'),(ACROSS,1,'v41_fpu_products_io'),(BESIDE,1,'v41_fpu_products_io')),20))
            # The first layer is over when the other host's sum of its experts is here. Between the hosts go what the owner fans out (the window, the
            # request and the routes) and O_a's columns of every card, then O_b's to the owner, and that sum. The window's packet goes in two:
            # Q_a's result at once, and behind it the records of the queries, keys and values, which the same launch makes.
            fans,parts,back=4*[0,1],[0,1],[0]
            if not r:
                packet=[args for a,i in s.early.order if a is q.g for fn,_,d in [a.ops[i]] if fn is a.tt.generic_op
                        and Path(d.kernels[0].kernel_source).stem=='v41_weight_stream_io' for side,args in sends(d) if side==ACROSS and args[CARD]==0]
                first,behind=packet
                self.assertEqual(behind[SOURCE],first[SOURCE])          # one buffer, and the records from the page behind Q_a's result
                self.assertEqual((first[6],behind[6]),(0,first[PIECES]))        # 6: FROM_ROW of v41_direct_send.cpp, its first page
            for c,want in (q.g,parts+(back+back if r else fans)),(q.peer,parts+back*r):
                before=[d for a,i in s.early.order if a is c for fn,_,d in [a.ops[i]] if fn is a.tt.generic_op]
                self.assertEqual(sorted(args[CARD] for d in before for side,args in sends(d) if side==ACROSS),sorted(want))
            labels=[]
            for fn,buf,desc in q.g.ops:
                if fn is not q.g.tt.generic_op: continue
                k=desc.kernels[0]; name=Path(k.kernel_source).stem; defs=dict(k.defines)
                if name=='v41_hyper_streams_io':
                    mode=defs['RAPIDTT_STATE_MODE']
                    if mode=='ResidualCollapse':
                        self.assertIn('RAPIDTT_STATE_WIDE',defs)
                        self.assertEqual(k.runtime_args[0][0][2],6*16)
                    if 'RAPIDTT_STATE_REQUEST' in defs:
                        self.assertEqual(mode,'Normalize'); self.assertIs(buf[-1],q.request)
                        labels.append('publish')
                    labels.append(mode)
                if name=='v41_expert_fold_io':
                    self.assertIn('RAPIDTT_REPLY_PAGES',defs)
                    self.assertIs(buf[-1-int(defs['RAPIDTT_COMBINE_OWNER'])],q.reply)
                    labels.append('paged')
            n=17 if not r else 19
            # The rank of the vocabulary head: the residual of the last layer and the collapse before the head are one program.
            want=Counter({'ResidualCollapse':20+n,'Residual':20-n-r,'Collapse':20-n,'Normalize':40+r,'ResidualHead':r,'publish':20,
                          'paged':40-n})    # n replies are added in the launch of the next residual update
            self.assertEqual(Counter(labels),+want)
            self.assertEqual(q.reply.shape,(60,512))
            # The shared expert of the owner's layers: Gate and Up, then Down.
            shared=[dict(d.kernels[0].defines)['POOL_GU'] for f,b,d in q.peer.ops
                    if f is q.g.tt.generic_op and Path(d.kernels[0].kernel_source).stem=='v41_expert_shared_io']
            self.assertEqual(shared,['1','0']*20)
            s.close()
