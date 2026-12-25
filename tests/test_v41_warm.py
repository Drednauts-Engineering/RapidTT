from unittest import TestCase
from types import SimpleNamespace as NS
from tests import test_v41_plan_cache as fixtures
from rapidtt.v41 import executor
from unittest.mock import patch
from tests.fake_engine import bare

SHORT=('tp4.2048',)

class Dual(TestCase):
    def engine(self, rank):
        f=fixtures.PlanCacheTests()
        f.setUp()
        f.capacity=12
        f.cache.dual=True
        f.used[1,'dram']=31920
        f.costs={(b,p): ((14+rank,36 if b>1 else 27), (8+rank,14)) for p in (False,True) for b in range(1,9)}
        return f

    def warm_engine(self, rank, f):
        e=bare(NS(rank=rank),f.cache,dspark=True)
        e.run=lambda seqs,chunks,predict,short: f.run_step(len(chunks[0]),predict,*SHORT*short)
        return e

    def test_guarded_dual_warm(self):
        for rank in (0,1):
            f=self.engine(rank)
            e=self.warm_engine(rank,f)
            with patch.object(executor.gc_quiet,'retired'):
                e.warm_verifier()
            self.assertEqual(len(f.cache.plans),12)
            self.assertEqual(e.slots,{})
            self.assertGreater(min(f.cache.low_water),0)
            f.events.clear()
            for short in (False,True)*4:
                for b,p in ((1,True),(8,False),(6,True),(8,True),(7,False),(1,False)):
                    f.run_step(b,p,*SHORT*short)
            self.assertFalse(f.cache.builds or f.cache.drops)
            self.assertTrue(all(row[0]=='run' for row in f.events))
            # A new long scan shape under pressure must pay its real charge.
            f.limit[rank,'trace']=33
            f.run_step(8,True,'tp4.scan')
            self.assertEqual(len(f.cache.plans),1)
            self.assertEqual(len(f.cache.drops),12)
            f.cache.close()

