"""The attention of a step as the engine builds it: which kernels compute it, what it costs in DRAM, and who has which part of a matrix."""
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rapidtt.v41 import parallel
from rapidtt.v41.card_weights import Resident
from rapidtt.v41.executor import Executor, Step, controls
from rapidtt.v41.kv_plan import LONG_CONTEXT, PEER_RESERVE_BYTES, plan, replica_bytes, replica_pages, reserve_bytes, scan_bytes
from rapidtt.v41.plan_cache import PlanCache
from tests.v41_graph import MATRICES, Census, engine

# What the executor records for one step: all rows below 2,048 positions, one sequence beyond a quarter of the context,
# and everything else.
SCANS = {'short': dict(small_index=True, scan4=False), 'hub': dict(small_index=False, scan4=False),
         'cards': dict(small_index=False, scan4=True)}


def kernels(queue):
    """(name, defines) of the operations. A launch may have two of them; reader and writer of one count once."""
    for op, _, desc in queue.ops:
        if op is queue.tt.generic_op:
            seen = []
            for k in desc.kernels:
                name, defines = Path(k.kernel_source).stem, {key: str(v) for key, v in k.defines if key != 'GRAPH_SIDE'}
                if not name.endswith('_compute') and (name, defines) not in seen:
                    seen.append((name, defines))
                    yield name.removesuffix('_io'), defines


class StepTests(TestCase):
    """DeepSeek V4.1 with 1 to 8 rows on both ranks. Fewer launches of a fast kernel here mean slower steps."""
    def test_kernels_and_memory(self):
        for scan, flags in SCANS.items():
            for rank in (0, 1):
                e = engine(rank)
                vars(e).update(flags)
                for b in (6, 1, 2, 3, 4, 5, 7, 8):
                    for predict in (True, False):
                        with self.subTest(scan=scan, rank=rank, rows=b, predict=predict):
                            with patch('rapidtt.v41.executor.Graph', Census):
                                step = Step(e, b, 8, predict)
                            for q in step.queues:
                                self.check_kernels(q, scan, b)
                                self.check_memory(q, scan)
                            step.close()

    def check_kernels(self, q, scan, b):
        rank, leaf = q.rank, q.card
        used = list(kernels(q))
        names = Counter(name for name, _ in used)
        self.assertEqual(names['v41_attention_controls'], 1)
        # The heads of 40 layers; a layer that selects records also decodes them.
        crush = b >= 4
        for name, n in (('v41_attention_heads', 40*crush), ('v41_rope_keys', 40*(not crush)), ('v41_attention_products', 80*(not crush)),
                        ('v41_attention_softmax', 40*(not crush)), ('v41_rope', 40*(not crush)), ('v41_record_values', 8),
                        ('v41_attention_inputs', 0 if leaf else 20), ('dsa_gather32', 0)):
            self.assertEqual(names[name], n, name)
        # The scans: three sources on rank 0, L20 and its four later lookups on rank 1. L20 has one of its own on every
        # card once the keys are divided, and so have the other rank's sources.
        own, later = ((3, 0), (1, 4))[rank]
        parts = 4 if scan == 'cards' else 0 if leaf else own
        later = 0 if leaf else later
        scores = [defines for name, defines in used if name == 'v41_index_score']
        self.assertEqual(len(scores), parts+later)
        self.assertEqual(sum('RAPIDTT_QUARTER' in d for d in scores), parts if scan == 'cards' else 0)
        self.assertEqual(sum('RAPIDTT_SCORE_MCAST' in d for d in scores), parts if scan != 'short' and 2 <= b <= 6 else 0)
        self.assertEqual(sum(d['RAPIDTT_SCORE_SUBSET'] == '1' for d in scores), later if scan != 'short' else 0)
        self.assertEqual(names['v41_index_blocks_keys'], int(later > 0 and scan != 'short'))
        # Q_a on the hubs, Q_b, O_a and O_b: the kind of the multicast that brings the input, and the stripes of the card.
        streams = Counter((d.get('RAPIDTT_CAST_KIND'), d['RAPIDTT_STRIPES']) for name, d in used if name == 'v41_weight_stream')
        for key, n in ((('0', '56'), 0 if leaf else 20), (('1', '256'), 40), (('2', '64'), 40), (('4', '40'), 40)):
            self.assertEqual(streams[key], n, key)
        self.assertEqual(sum('RAPIDTT_COMPRESS_STREAM' in d for name, d in used if name == 'v41_weight_stream'), 0 if leaf else own)
        # No launch has a receiver any more: a program sends, another one waits.
        self.assertGreater(names['v41_direct_send'], 40)
        self.assertGreater(names['v41_direct_wait'], 40)

    def check_memory(self, q, scan):
        d = q.dev
        shared = {name: t.shape for name, t in q.pages.items() if not name.startswith('scan.')}
        if q.card:
            self.assertEqual(shared, replica_pages(0) | replica_pages(1))
        copies = sum(replica_bytes(i) for i in (0, 1))
        self.assertEqual(copies, 960*2**20+40*160*2048+3*24*4096)
        pages, fixed = [sum(t.cost for t in pool.values()) for pool in (q.pages, q.weights)]
        keys = sum(t.cost for name, t in q.pages.items() if name.startswith('scan.'))
        self.assertEqual(keys, scan_bytes(q.rank, q.card) if scan == 'cards' else 0)
        step = d.used[q.card]-pages-fixed
        reserve = keys + (PEER_RESERVE_BYTES+copies if q.card else
                          reserve_bytes(q.rank, LONG_CONTEXT, direct=True, width=8, kvfmt=True)+replica_bytes(1-q.rank))
        # Two steps, because the one that replaces another is built before that one is gone.
        self.assertLessEqual(pages+fixed+2*step+(32 << 20), reserve)
        d.used[q.card] = pages+fixed

    def test_plan_cache_keys(self):
        class StepStub:
            def __init__(self, engine, b, m, p):
                self.modes = engine.small_index, engine.scan4

            def close(self):
                pass
        e = engine(0)
        e.context = LONG_CONTEXT
        cache = PlanCache(e.storage)
        cache._sync = lambda: None
        cache._make_room = lambda key: None
        for pos in (157, 510, 1022, 2042, 2043, 2048, 2040, 262139, 262138, 1048570):
            e.small_index = pos+5 < 2048
            e.scan4 = pos+5 >= 262144
            step = cache.get(e, Executor.step_key(e, 6, True, short=e.small_index), StepStub)
            self.assertEqual(step.modes, (e.small_index, e.scan4))
            ctrl = controls(range(pos, pos+6), [0]*6, LONG_CONTEXT)
            for layer in (2, 20, 24):
                for r in plan(layer, 6).rows(ctrl):
                    self.assertEqual(r.selection is not None, r.visible > 512)
                    if e.small_index:
                        self.assertLessEqual(r.visible, 2048)
        self.assertEqual(len(cache.plans), 3)

    def test_a_missing_part_is_refused(self):
        e = engine(1)
        del e.storage.dev.pinned['blk.0.attn_q_b.weight'+parallel.SUFFIX]
        with patch('rapidtt.v41.executor.Graph', Census), self.assertRaisesRegex(ValueError, 'not divided over the cards'):
            Step(e, 6, 8, False)


class SplitTests(TestCase):
    def test_disjoint(self):
        """The parts of a matrix on the four cards are the matrix, and a card without a part gets nothing."""
        d = Resident.__new__(Resident)
        self.assertIsNone(parallel.partition('blk.3.indexer.attn_q_b.weight'))
        leaves = {'blk.14.engram_kv.weight': ((25600, 6144), (0, 400)*2)}       # computed while the layers before it run
        for role,((n,k),split) in (MATRICES | leaves).items():
            name = role if role in ('output.weight', *leaves) else 'blk.1.'+role
            self.assertEqual(parallel.partition(name), split)
            d.store = NS(tensors={name:NS(name=name,shape=(n,k))})
            stride = k//256 | 1
            pitch = 8704 if 'attn_' in role else 16384
            pins = []
            def pin(card,pages):
                pins.append((card,pages[:,0].copy()))
                return 16384
            d.pin = pin
            for rank in (0,1):
                lo,hi = sum(split[:rank*2])*stride,sum(split[:rank*2+2])*stride
                a = np.zeros((hi-lo,pitch//4),'I')
                a[:,0] = np.arange(lo,hi)
                d.tp_segments,d.pinned,d.pin_bytes = {name:a},{},[0,0]
                with patch('rapidtt.v41.card_weights.dense_pages.Store'):        # every matrix here is split
                    d._pin_projections(rank)
                self.assertEqual(d.pin_bytes,[w*stride*pitch for w in split[2*rank:2*rank+2]])
                self.assertEqual({key:v[:3] for key,v in d.pinned.items()},
                                 {name+parallel.SUFFIX*c:(c,split[2*rank+c]*32 if c else n,k) for c in (0,1) if split[2*rank+c]})
                del a
            self.assertEqual([c for c,_ in pins],[i%2 for i,part in enumerate(split) if part])
            np.testing.assert_array_equal(np.concatenate([ids for _,ids in pins]),np.arange(n//32*stride))

    def test_preload_frames(self):
        from rapidtt.v41.weight_shares import _exchange
        from tests.test_v41_fabric import Simulated
        frames=deque()
        for sender in (0,1):
            data=np.arange(12288*36,dtype='I').reshape(-1,4096)
            with patch('rapidtt.v41.fabric.host_u32',lambda tt,x:x):
                for rank in (sender,1-sender):
                    link=Simulated(rank,frames)
                    link.tt.distributed_context_barrier=lambda:None
                    actual=_exchange(link,sender,'test',data.size,lambda:data)
                    np.testing.assert_array_equal(actual.ravel(),data.ravel())
            self.assertFalse(frames)
