"""Several slots of keys and values: N slots of S positions each (kv_plan.configure). CPU only.

The places and the DRAM of layouts with fewer and with more than 1M positions, the controls of several slots, a fork, and the programs of
steps with eight slots on both ranks: every transfer is taken, and what they need fits into the reserve. One slot of 1M positions keeps
every page, define and reserve."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from rapidtt import serve_worker
from rapidtt.v41 import kv_plan
from rapidtt.v41.kv_plan import (BFP8_TILE, KEY_RING, LONG_CONTEXT, PEER_RESERVE_BYTES, RECORD_BYTES, SLOT_ALLOWANCE, configure, plan, replica_bytes,
                                 replica_pages, reserve_bytes, scan_bytes)

FROZEN_RESERVE = (1757413376, 1484783616)     # reserve_bytes(rank, 1M, direct=True, width=8, kv_formats=True)
FROZEN_REPLICA = (610828288, 409206784)
LAYOUTS = [(1, LONG_CONTEXT), (1, 131072), (8, 32768), (8, 131072), (8, 262144), (16, 131072), (16, 262144)]
MOVERS = ('v41_kv_delta', 'v41_index_blocks_keys', 'v41_index_score_io', 'v41_index_keys_io', 'v41_record_values_io', 'v41_compressor_io',
          'v41_rope_keys_io', 'v41_attention_heads_io')


class Layout:
    def __init__(self, n, s):
        self.n, self.s = n, s

    def __enter__(self):
        configure(self.n, self.s)

    def __exit__(self, *exc):
        configure(1)


def reserve(rank):
    return reserve_bytes(rank, LONG_CONTEXT, direct=True, width=8, kvfmt=True)


class Geometry(unittest.TestCase):
    def test_one_slot_of_all_positions(self):
        self.assertFalse(kv_plan.multi())
        self.assertEqual(kv_plan.slot_defines(), {})
        self.assertEqual((kv_plan.SLOTS, kv_plan.SLOT_CONTEXT, kv_plan.slot_count(LONG_CONTEXT)), (1, LONG_CONTEXT, 1))
        self.assertEqual(tuple(reserve(r) for r in (0, 1)), FROZEN_RESERVE)
        self.assertEqual(tuple(replica_bytes(r) for r in (0, 1)), FROZEN_REPLICA)
        for layer in range(40):
            spec = plan(layer, 8)
            self.assertFalse({'RAPIDTT_SLOTS', 'RAPIDTT_SLOT_CONTEXT'} & set(spec.config))
            self.assertEqual(spec.slot_capacity, spec.capacity)
            self.assertEqual(spec.key_rows, 0 if spec.source is None else KEY_RING)

    def test_planes_scale_with_slots_and_slot_context(self):
        for n, s in LAYOUTS:
            with self.subTest(n=n, s=s), Layout(n, s):
                multi = (n, s) != (1, LONG_CONTEXT)
                self.assertEqual((kv_plan.slot_count(LONG_CONTEXT), kv_plan.slot_count(2048)), (n, 32))
                for layer in (0, 2, 3, 20, 24):
                    spec = plan(layer, 4)
                    pages = spec.pages()
                    self.assertEqual(pages[f'attn.window.{layer}'], (n*160, 512))
                    self.assertEqual(spec.config.get('RAPIDTT_SLOTS'), str(n) if multi else None)
                    self.assertEqual(spec.config.get('RAPIDTT_SLOT_CONTEXT'), str(s) if multi else None)
                    if spec.source is None:
                        continue
                    cap = s//2 if spec.paired else s
                    self.assertEqual(spec.slot_capacity, cap)
                    self.assertEqual(pages[f'attn.global.{spec.source}'], (n*cap, RECORD_BYTES//4))
                    if spec.lookup:
                        self.assertEqual(pages[f'attn.keys.{spec.source}'], (n*KEY_RING, 128))
                        self.assertEqual(pages[f'attn.tiles.{spec.source}'], (n*cap//8, BFP8_TILE//4))
                        self.assertEqual(spec.tiles_shape, (n*cap//8, BFP8_TILE//4))
                        if spec.paired:
                            self.assertEqual(pages[f'attn.partial.{spec.source}'], (n*17, 1024))

    def test_reserve_follows_total_positions(self):
        key = BFP8_TILE*4//32
        frozen = (3*(LONG_CONTEXT//2)*(RECORD_BYTES+key), LONG_CONTEXT*(RECORD_BYTES+key))
        frozen_scan = [scan_bytes(r, c) for r in (0, 1) for c in (0, 1)]
        self.assertTrue(all(frozen_scan[1::2]))
        for n, s in LAYOUTS:
            with self.subTest(n=n, s=s), Layout(n, s):
                span = n*s
                planes = (3*(span//2)*(RECORD_BYTES+key), span*(RECORD_BYTES+key))
                records = (3*(span//2)*RECORD_BYTES, span*RECORD_BYTES)
                frozen_records = (3*(LONG_CONTEXT//2)*RECORD_BYTES, LONG_CONTEXT*RECORD_BYTES)
                for r in (0, 1):
                    extra = reserve(r) - FROZEN_RESERVE[r] - (planes[r] - frozen[r])
                    replica = replica_bytes(r) - FROZEN_REPLICA[r] - (records[r] - frozen_records[r])
                    # Up to eight slots the extra rings stay in the measured headroom; more slots are charged.
                    self.assertEqual((extra, replica) == (0, 0), n <= 8, (r, extra, replica))
                    self.assertGreaterEqual(min(extra, replica), 0)
                # Only the single 1M slot runs the quarter scan; its reserve stays (unused headroom elsewhere).
                self.assertEqual([scan_bytes(r, c) for r in (0, 1) for c in (0, 1)], frozen_scan)
                if (n, s) == (8, 131072):
                    # 8 x 128K holds 1M positions, too: the same reserve, hence the same places of the experts.
                    self.assertEqual(tuple(reserve(r) for r in (0, 1)), FROZEN_RESERVE)
                    self.assertEqual(tuple(replica_bytes(r) for r in (0, 1)), FROZEN_REPLICA)

    def test_kv_bytes_per_card(self):
        for n, s in LAYOUTS:
            with self.subTest(n=n, s=s), Layout(n, s):
                for r in (0, 1):
                    own = kv_plan.kv_bytes(r, 0)
                    peer = kv_plan.kv_bytes(r, 1)
                    self.assertGreater(own, peer)            # the producer card also holds the key ring and tiles
        with Layout(8, 131072):
            eight = [kv_plan.kv_bytes(r, c) for r in (0, 1) for c in (0, 1)]
        one = [kv_plan.kv_bytes(r, c) for r in (0, 1) for c in (0, 1)]
        # Same 1M positions: only the seven extra slots' rings (6.25..6.91 MiB per slot and term, two terms a card).
        for a, b in zip(eight, one):
            self.assertTrue(7*12 << 20 < a-b < 7*14 << 20, (a, b))

    def test_configuration_bounds(self):
        for bad in ((0, 131072), (33, 131072), (8, 1000), (8, 0), (8, 2 << 20), (8, 16384+8)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                configure(*bad)
        configure(1)
        with self.assertRaises(ValueError), Layout(8, 32768):
            reserve_bytes(0, LONG_CONTEXT, direct=True, width=8, kvfmt=False)
        self.addCleanup(configure, 1)
        for n, s in ((1, LONG_CONTEXT), (4, LONG_CONTEXT//4), (8, 131072), (3, 344064), (32, 32768)):
            configure(n)
            self.assertEqual((kv_plan.SLOTS, kv_plan.SLOT_CONTEXT), (n, s))       # S = 1M // N


class Controls(unittest.TestCase):
    def test_positions_end_at_the_slot_context(self):
        from rapidtt.v41.executor import controls
        with Layout(8, 32768):
            c = controls([32767, 5, 6, 0], [7, 0, 0, 3], LONG_CONTEXT)
            self.assertEqual(c[:, :4].tolist(), [[32767, 7, 0, 0], [5, 0, 0, 3], [6, 0, 2, 0], [0, 3, 0, 0]])
            for positions, slots in (([32768], [0]), ([0], [8]), ([5, 6, 5], [1, 1, 1])):
                with self.subTest(positions=positions), self.assertRaises(ValueError):
                    controls(positions, slots, LONG_CONTEXT)
            # The draft's own 1M+5 context and the 2048 graph keep their geometry.
            self.assertEqual(controls([31], [31], 2048)[0, :2].tolist(), [31, 31])
            self.assertEqual(controls([LONG_CONTEXT], [0], LONG_CONTEXT+5)[0, 0], LONG_CONTEXT)
        with self.assertRaises(ValueError):
            controls([0], [1], LONG_CONTEXT)


class Serving(unittest.TestCase):
    def test_requests_are_bounded_by_the_slot_context(self):
        from rapidtt.serve_engine import Driver
        from rapidtt.worker_proto import ProtocolError
        from tests.fake_engine import Fake
        d = Driver.__new__(Driver)
        header = {'id': 'r1', 'max_tokens': 32, 'mode': 'greedy'}
        with Layout(8, 32768):
            d.model = Fake()
            d._validate(dict(header), list(range(32768-31)))
            with self.assertRaisesRegex(ProtocolError, 'exceeds the 32768 context'):
                d._validate(dict(header), list(range(32768-30)))
            self.assertEqual(kv_plan.slot_count(LONG_CONTEXT), 8)   # serve_worker --batch 8 fits the slots
        d.model = Fake()
        d._validate(dict(header), list(range(40000)))                # the single slot of 1M positions


class ServeWorker(unittest.TestCase):
    """The KV slots that both ranks build for the options of serve_worker."""
    def setUp(self):
        self.addCleanup(configure, 1)

    def layout(self, *args):
        configure(1)
        with patch('sys.stderr', io.StringIO()):
            serve_worker.fix_slots(serve_worker._options(['--rank', '1', *args])[0])
        return kv_plan.SLOTS, kv_plan.SLOT_CONTEXT, kv_plan.PAGED_KV

    def test_layouts(self):
        for args, layout in (((), (1, LONG_CONTEXT, False)), (('--batch', '8'), (8, 131072, False)),
                             (('--batch', '4'), (4, 262144, False)), (('--batch', '16'), (16, 65536, False)),
                             (('--batch=8', '--slot-context=32768'), (8, 32768, False)),
                             (('--batch=8', '--slot-context=262144'), (8, 262144, False)),      # 2M positions
                             (('--slot-context', '131072'), (1, 131072, False)),
                             (('--kv-pool=2m', '--batch=4'), (8, LONG_CONTEXT, True)),
                             (('--kv-pool=256k', '--kv-slots=1'), (1, 262144, True))):
            with self.subTest(args=args):
                self.assertEqual(self.layout(*args), layout)
                self.assertEqual(kv_plan.multi(), bool(args))

    def test_pool_from_the_same_budget_as_the_experts(self):
        from rapidtt import run
        from types import SimpleNamespace
        args = SimpleNamespace(images=True, dspark=True, chunked=True)
        self.assertEqual(run.v41_pool(args, 8, 4 << 20, 0), 4 << 20)
        self.assertEqual(run.v41_pool(args, 8, 'auto', 0), LONG_CONTEXT)        # and no more: all else on the cards makes the experts faster
        with self.assertRaisesRegex(SystemExit, 'GB per card.*maximum is'):
            run.v41_pool(args, 8, 128 << 20, 0)

    def test_rejections(self):
        for args in (('--batch=0',), ('--batch=64',), ('--batch=8', '--slot-context=1000'), ('--kv-pool=1000',),
                     ('--kv-pool=1m', '--slot-context=65536'), ('--kv-pool=1m', '--kv-slots=2', '--batch=4')):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.layout(*args)


class Fork(unittest.TestCase):
    def test_prefix_fork_covers_every_card_and_plane(self):
        """run.generate folds a common prompt prefix with Executor.fork: every 1M plane of every card."""
        from types import SimpleNamespace
        from rapidtt.v41.kv_slot import fork_records

        def plane(rows, words):
            return SimpleNamespace(shape=(rows, words), buffer_page_size=lambda: words*4)
        with Layout(8, 131072):
            for rank in (0, 1):
                own, peer = {}, {}
                for layer in range(40):
                    for name, shape in plan(layer, 1).pages().items():
                        kind = name.split('.')[1]
                        if layer//20 == rank or kind in ('window', 'global', 'partial'):
                            own[name] = plane(*shape)
                        if kind in ('window', 'global', 'partial'):
                            peer[name] = plane(*shape)
                self.assertTrue(any(k.startswith('attn.tiles.') for k in own))      # the producer card
                self.assertFalse(any(k.split('.')[1] in ('keys', 'tiles') for k in peer))
                for n in (1, 100, 1025, 70001):
                    for card, pages in enumerate((own, peer)):
                        recs = {id(buf): (stride, live) for buf, stride, live in fork_records(pages, 8, n)}
                        for name, buf in pages.items():
                            kind, layer = name.split('.')[1], int(name.split('.')[2])
                            keys = n//2 if layer < 20 else n
                            want = {'window': min(160, n), 'global': keys, 'keys': min(256, keys),
                                    'tiles': (keys+31)//32*4, 'partial': 17 if n % 2 else 0}[kind]
                            self.assertEqual(recs.get(id(buf), (None, 0))[1], want, (rank, card, n, name))
                            if want:
                                self.assertEqual(recs[id(buf)][0], buf.shape[0]//8, name)


class EightSlots(unittest.TestCase):
    """TP4 steps of the 8 x 128K layout on both ranks: build, socket schedule, replay, census, defines."""

    def test_steps(self):
        from rapidtt.v41.executor import Step
        from tests.v41_graph import Census, engine
        from tests.v41_transfers import Addresses, check, programs
        graph = Addresses().of(Census)
        with Layout(8, 131072):
            engines = [engine(rank) for rank in (0, 1)]
            for e in engines:
                e.storage.slots = 8
            replica = sum(replica_bytes(i) for i in (0, 1))
            for b in (1, 2, 3, 6, 8):
                for predict in (True, False):
                    queues, hosts = {}, []
                    for rank, e in enumerate(engines):
                        with self.subTest(b=b, predict=predict, rank=rank), patch('rapidtt.v41.executor.Graph', graph):
                            step = Step(e, b, 8, predict)
                            self.check(e, step, rank, b, replica)
                            queues.update(programs(e, step.order, step.transfers))
                            hosts.append([list(names) for (side, _), names in step.transfers.names.items() if side == 'across'])
                            step.close()
                    self.assertEqual(hosts[0], hosts[1])
                    check([queues, queues])

    def check(self, e, step, rank, b, replica):
        d = e.storage.dev
        owner, peer = step.queues
        self.assertEqual({k: t.shape for k, t in peer.pages.items()}, replica_pages(0) | replica_pages(1))
        movers, gated = set(), set()
        for q in step.queues:
            for op, ts, desc in q.ops:
                if op is not d.tt.generic_op:
                    continue
                k = desc.kernels[0]
                stem, defs = Path(k.kernel_source).stem, {key: str(v) for key, v in k.defines}
                if stem in MOVERS:
                    movers.add(stem)
                    self.assertEqual((defs.get('RAPIDTT_SLOTS'), defs.get('RAPIDTT_SLOT_CONTEXT')), ('8', '131072'), stem)
                if stem == 'v41_index_score_io':
                    self.assertEqual(defs['RAPIDTT_SCORE_ROWS'], '1')
                    self.assertNotIn('RAPIDTT_QUARTER', defs)
                if stem == 'v41_index_keys_io':
                    args = next(iter(next(iter(k.runtime_args.values())).values()))
                    self.assertEqual(args[2], 8*b)                  # eight tasks per row (per-slot refresh)
                if 'RAPIDTT_INDEX_FIRST' in defs:
                    # The Indexer-query gate must see the slot count, or a slot-0 run at the end of a group skips
                    # the queries of every other row (kernels/v41_index_gate.hpp).
                    self.assertEqual(defs.get('RAPIDTT_SLOTS'), '8', stem)
                    gated.add(stem)
            pages, fixed = [sum(t.cost for t in pool.values()) for pool in (q.pages, q.weights)]
            transient = d.used[q.card]-pages-fixed
            limit = (PEER_RESERVE_BYTES+replica if q.card else
                     reserve_bytes(rank, LONG_CONTEXT, direct=True, width=8, kvfmt=True)+replica_bytes(1-rank))
            self.assertLessEqual(pages+fixed+2*transient+(32 << 20), limit + 2*SLOT_ALLOWANCE, (q.card, b))
            d.used[q.card] = pages+fixed
        want_movers = {'v41_kv_delta', 'v41_record_values_io', 'v41_attention_heads_io' if b >= 4 else 'v41_rope_keys_io'}
        self.assertTrue(want_movers <= movers, (movers, want_movers))
        if rank == 0:
            self.assertTrue(gated, 'no Indexer-gated program in the step')
        if rank == 0:
            self.assertTrue({'v41_index_score_io', 'v41_index_keys_io', 'v41_compressor_io'} <= movers, movers)


if __name__ == '__main__':
    unittest.main()
