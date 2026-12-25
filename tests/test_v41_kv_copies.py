"""Copies of the keys and values of a slot in the RAM of the host (kv_copies.py): their parts and pages, one copy for both cards, positions
behind an odd length, the same eviction on both ranks, the options, and a request of the BatchDriver that comes back into another slot. CPU
only."""
from collections import deque
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt import batch_driver, serve_worker, server_args
from rapidtt.host_pool import HostKVPool
from rapidtt.link import IDS, Link
from rapidtt.v41 import kv_plan, kv_copies
from rapidtt.v41.kv_slot import fork_records
from tests.fake_engine import Fake


class _MockBuf:
    def __init__(self, rows: int, words: int, addr: int, data: np.ndarray | None = None):
        self.shape = (rows, words)
        self._page_bytes = words * 4
        self._addr = addr
        self.data = np.zeros((rows, words), dtype=np.uint32) if data is None else data

    def buffer_page_size(self) -> int:
        return self._page_bytes

    def buffer_address(self) -> int:
        return self._addr


def _make_storage(rank: int, slots: int = 8, slot_context: int = 16384, seed: int = 1):
    rng = np.random.default_rng(seed + rank * 100)
    old = (kv_plan.SLOTS, kv_plan.SLOT_CONTEXT)
    kv_plan.configure(slots, slot_context)
    try:
        prod_spec = {}
        for l in range(20 * rank, 20 * rank + 20):
            sp = kv_plan.plan(l, 1)
            prod_spec.update(sp.pages())
        rep_spec = kv_plan.replica_pages(rank)
    finally:
        kv_plan.SLOTS, kv_plan.SLOT_CONTEXT = old

    # Keep small rows in offline mock (still exact shape multiples of slots for stride math & exact page sizes!).
    addr = 0x1000000
    pages0, pages1 = {}, {}
    scale = max(1, slot_context // 2048)
    for k, (rows, words) in sorted(prod_spec.items()):
        # Scale down only 'global' and huge 'tiles' for fast CPU unit tests while preserving exact page sizes.
        if '.global.' in k or ('.tiles.' in k and rows // slots > 256):
            stride = max(128, (rows // slots) // scale * 2)
            rows = stride * slots
        arr = rng.integers(0, 0xFFFFFFFF, size=(rows, words), dtype=np.uint32)
        pages0[k] = _MockBuf(rows, words, addr, arr)
        addr += rows * words * 4
        if k in rep_spec:
            pages1[k] = _MockBuf(rows, words, addr + 0x10000000, arr.copy())
            addr += rows * words * 4
    return SimpleNamespace(slots=slots, pages=[pages0, pages1], fixed=[{}, {}], dev=None)


def _sim_stage_rw(stage: bytearray, byte_off: int, data: bytes, write: bool) -> bytes:
    """Bit-accurate Python model of C++ stage_rw() splitting across 4096 B DRAM page boundaries."""
    out = bytearray()
    pos = 0
    rem = len(data)
    while rem > 0:
        page = byte_off >> 12
        off = byte_off & 4095
        take = min(4096 - off, rem)
        lin = page * 4096 + off
        if write:
            stage[lin:lin + take] = data[pos:pos + take]
        else:
            out.extend(stage[lin:lin + take])
        byte_off += take
        pos += take
        rem -= take
    return bytes(out)


class _MockKVBackend:
    """Simulates kv_pack_io pack (card 0 only) and unpack (card 0 + card 1 replicas) via 4 KiB stage_rw."""

    def __init__(self, storage, stage_bytes: int = 1 << 20):
        self.storage = storage
        self.stage_bytes = stage_bytes
        self.pack_calls = 0
        self.unpack_calls = 0
        self.cards_read = []
        self.cards_written = []
        self.closed = False

    def estimate_bytes(self, n: int) -> int:
        return kv_copies.estimate_bytes(self.storage, n)[0]

    def pack(self, slot: int, n: int):
        self.pack_calls += 1
        chunks, total_bytes, has_partial = kv_copies.plan_chunks(self.storage, n, self.stage_bytes)
        stage = bytearray(self.stage_bytes)
        payloads = []
        for chunk in chunks:
            for rec in chunk.records:
                self.cards_read.append(rec.card)
                buf = self.storage.pages[rec.card][rec.key]
                base_row = slot * rec.stride + rec.row_start
                for r in range(rec.row_count):
                    row_bytes = buf.data[base_row + r].tobytes()
                    _sim_stage_rw(stage, rec.stage_off + r * rec.page_bytes, row_bytes, write=True)
            payloads.append(bytes(stage[:chunk.byte_len]))
        return chunks, payloads, total_bytes, has_partial

    def unpack(self, chunks, payloads, dst_slot: int):
        self.unpack_calls += 1
        for chunk, data in zip(chunks, payloads, strict=True):
            stage = bytearray(self.stage_bytes)
            stage[:len(data)] = data
            for card, pmap in enumerate(self.storage.pages):
                for rec in chunk.records:
                    if rec.card == 0 and rec.key in pmap:
                        self.cards_written.append(card)
                    elif rec.card == card and rec.key in pmap:
                        self.cards_written.append(card)
                    else:
                        continue
                    buf = pmap[rec.key]
                    base_row = dst_slot * rec.stride + rec.row_start
                    for r in range(rec.row_count):
                        raw = _sim_stage_rw(stage, rec.stage_off + r * rec.page_bytes,
                                            bytes(rec.page_bytes), write=False)
                        buf.data[base_row + r] = np.frombuffer(raw, dtype=np.uint32)

    def close(self):
        self.closed = True


class _PairedLinks:
    def __init__(self):
        self.q = {0: deque(), 1: deque()}  # messages sent TO rank

    def link(self, rank: int):
        return _FakeLink(rank, self.q)


class _FakeLink:
    def __init__(self, rank: int, q):
        self.rank = rank
        self.q = q
        self.source = None
        self.sent = []

    def send(self, kind, layer, count, *buffers):
        payload = b''.join(buffers)
        self.sent.append((kind, layer, count, len(payload)))
        self.q[1 - self.rank].append((kind, layer, count, payload))

    def recv(self, kind, layer, count, size, minimum=None):
        got = self.q[self.rank].popleft()
        assert got[:3] == (kind, layer, count), f'mismatch {got[:3]} vs {(kind, layer, count)}'
        low = size if minimum is None else minimum
        assert low <= len(got[3]) <= size
        return got[3]

    both = Link.both


class TestKVOffloadPlanAndParity(unittest.TestCase):
    def test_zero_budget_is_noop(self):
        st = _make_storage(0)
        pool = HostKVPool(0, storage=st)
        self.assertFalse(pool.enabled)
        self.assertIsNone(pool.backend)
        pair = _PairedLinks()
        l0, l1 = pair.link(0), pair.link(1)
        self.assertIsNone(pool.sync_and_offload(l0, 0, list(range(1024)), 1024))
        # No extra IDS traffic when disabled and using BatchDriver default.
        self.assertEqual(l0.sent, [(IDS, 61, 6, 24)])

    def test_plan_chunks_fork_records_even_and_odd_and_tp4_dedup(self):
        st0 = _make_storage(0, slots=8, slot_context=16384)
        st1 = _make_storage(1, slots=8, slot_context=16384)
        for st, has_expected_partial in ((st0, True), (st1, False)):
            c_even, tot_even, p_even = kv_copies.plan_chunks(st, 512, stage_bytes=1 << 20)
            c_odd, tot_odd, p_odd = kv_copies.plan_chunks(st, 513, stage_bytes=1 << 20)
            self.assertFalse(p_even)
            self.assertEqual(p_odd, has_expected_partial)
            self.assertEqual(tot_even, kv_copies.estimate_bytes(st, 512)[0])
            self.assertEqual(tot_odd, kv_copies.estimate_bytes(st, 513)[0])
            self.assertTrue(all(ch.byte_len <= (1 << 20) for ch in c_even + c_odd))
            self.assertTrue(all(r.card == 0 for ch in c_even + c_odd for r in ch.records))
            self.assertTrue(all(r.stage_off % 64 == 0 for ch in c_even + c_odd for r in ch.records))

    def test_exact_slot_agnostic_restore_even_and_odd_both_cards(self):
        for rank in (0, 1):
            for n, src_slot, dst_slot in ((512, 0, 5), (513, 2, 7)):
                st = _make_storage(rank, slots=8, slot_context=16384, seed=10 + n)
                be = _MockKVBackend(st, stage_bytes=256 << 10)  # force multi-chunk + 4 KiB splits (384 B & 1088 B!)
                pool = HostKVPool(1 << 30, min_tokens=512, storage=st, backend=be)
                # Snapshot src_slot's exact live rows on card 0 and card 1.
                snap = {}
                for card in (0, 1):
                    for k, buf in st.pages[card].items():
                        for _, stride, live in fork_records({k: buf}, 8, n):
                            snap[card, k] = (stride, live, buf.data[src_slot * stride:src_slot * stride + live].copy())

                tokens = list(range(100, 100 + n))
                eid = pool.sync_and_offload(None, src_slot, tokens, hw=n)
                self.assertIsNotNone(eid)
                self.assertEqual(set(be.cards_read), {0})  # 1 copy/host dedup!

                # Clobber src_slot AND dst_slot on both cards.
                for card in (0, 1):
                    for k, buf in st.pages[card].items():
                        stride = buf.shape[0] // 8
                        buf.data[src_slot * stride:(src_slot + 1) * stride] = 0xDEADBEEF
                        buf.data[dst_slot * stride:(dst_slot + 1) * stride] = 0xCAFEBABE

                ring_inv = []
                draft = SimpleNamespace(invalidate_ring=lambda: ring_inv.append(1))
                pool.restore(eid, dst_slot, draft=draft)
                self.assertEqual(ring_inv, [1])
                self.assertEqual(set(be.cards_written), {0, 1})  # restored BOTH TP4 cards!

                for (card, k), (stride, live, expected) in snap.items():
                    got = st.pages[card][k].data[dst_slot * stride:dst_slot * stride + live]
                    np.testing.assert_array_equal(got, expected, err_msg=f'rank={rank} n={n} card={card} key={k}')

    def test_odd_rewind_guard(self):
        st = _make_storage(0, slots=8, slot_context=16384)
        be = _MockKVBackend(st, stage_bytes=1 << 20)
        pool = HostKVPool(1 << 30, min_tokens=512, rewind_limit=32, storage=st, backend=be)
        t_even = list(range(514))
        t_odd = list(range(1000, 1513))
        pool.sync_and_offload(None, 0, t_even, hw=514)
        pool.sync_and_offload(None, 1, t_odd, hw=513)

        # Even entry (514): matching 513 (< 514, odd) must step back to 512 (even)!
        eid, p, reason = pool.match(t_even[:513] + [99999])
        self.assertEqual((p, reason), (512, 'offload_rewind'))
        # Odd entry (513): exact match 513 stays 513 (has exact partial carry!).
        eid2, p2, reason2 = pool.match(t_odd + [88888])
        self.assertEqual((p2, reason2), (513, 'offload_hit'))
        # Odd entry (513): matching 511 (< 513, odd) must step back to 510 (even)!
        eid3, p3, reason3 = pool.match(t_odd[:511] + [77777])
        self.assertEqual((p3, reason3), (510, 'offload_rewind'))

    def test_rank_locked_lru_eviction_and_dedup(self):
        st0 = _make_storage(0, slots=8, slot_context=16384, seed=1)
        st1 = _make_storage(1, slots=8, slot_context=16384, seed=1)
        b0, b1 = _MockKVBackend(st0), _MockKVBackend(st1)
        one_sz = b0.estimate_bytes(512)
        cap = one_sz * 2 + 1024  # fits exactly 2 entries on Rank 0!
        p0 = HostKVPool(cap, min_tokens=512, storage=st0, backend=b0)
        p1 = HostKVPool(cap, min_tokens=512, storage=st1, backend=b1)
        pair = _PairedLinks()
        l0, l1 = pair.link(0), pair.link(1)

        t1 = list(range(1, 513))
        t2 = list(range(1001, 1513))
        t3 = list(range(2001, 2513))
        e1 = (p0.sync_and_offload(l0, 0, t1, 512), p1.sync_and_offload(l1, 0, t1, 512))
        self.assertEqual(e1[0], e1[1])
        e2 = (p0.sync_and_offload(l0, 1, t2, 512), p1.sync_and_offload(l1, 1, t2, 512))
        self.assertEqual(e2[0], e2[1])
        # Touch t1 (dedup hit -> makes t2 LRU!).
        d1 = (p0.sync_and_offload(l0, 2, t1, 512), p1.sync_and_offload(l1, 2, t1, 512))
        self.assertEqual(d1, e1)
        self.assertEqual((p0.stats_d['dedup_hits'], p1.stats_d['dedup_hits']), (1, 1))
        # Adding t3 must evict t2 on BOTH ranks in lockstep!
        e3 = (p0.sync_and_offload(l0, 3, t3, 512), p1.sync_and_offload(l1, 3, t3, 512))
        self.assertEqual(e3[0], e3[1])
        self.assertEqual(list(p0.entries.keys()), [e1[0], e3[0]])
        self.assertEqual(list(p1.entries.keys()), [e1[1], e3[1]])
        self.assertLessEqual(p0.used_bytes, cap)
        self.assertLessEqual(p1.used_bytes, cap)


class TestCLIAndBatchDriverIntegration(unittest.TestCase):
    def test_server_args_and_serve_worker_defaults(self):
        import argparse
        p = argparse.ArgumentParser()
        server_args.add_server_args(p)
        args = p.parse_args([])
        self.assertEqual(args.kv_offload_gb, 0.0)
        self.assertEqual(args.kv_offload_min_tokens, 512)
        ours, _, rest = serve_worker._options(
            ['--rank', '0', '--batch', '8', '--kv-offload-gb', '16', '--kv-offload-min-tokens', '1024', '--graph']
        )
        self.assertEqual(ours.kv_offload_gb, 16.0)
        self.assertEqual(ours.kv_offload_min_tokens, 1024)
        self.assertNotIn('--kv-offload-gb', rest)
        self.assertNotIn('--kv-offload-min-tokens', rest)

    def test_batch_driver_offload_clobber_restore_different_slot(self):
        old = (kv_plan.SLOTS, kv_plan.SLOT_CONTEXT)
        kv_plan.configure(8, 131072)
        try:
            st0 = _make_storage(0, slots=8, slot_context=16384, seed=7)
            st1 = _make_storage(1, slots=8, slot_context=16384, seed=7)
            b0, b1 = _MockKVBackend(st0), _MockKVBackend(st1)
            p0 = HostKVPool(1 << 30, min_tokens=512, storage=st0, backend=b0)
            p1 = HostKVPool(1 << 30, min_tokens=512, storage=st1, backend=b1)
            pair = _PairedLinks()

            def make_drv(rank, st, pool):
                class Model(Fake):
                    def reserve(self, seqs, *, preferred=None):
                        for s in seqs:
                            if s not in self.slots:
                                free = (i for i in (0, 3, 2, 1, 4, 5, 6, 7) if i not in self.slots.values())
                                self.slots[s] = preferred[s] if preferred else next(free)
                model = Model(slot_count=8, storage=st, draft=SimpleNamespace(invalidate_ring=lambda: None))
                drv = batch_driver.BatchDriver(
                    model, pair.link(rank), max_batch=8,
                    control=batch_driver.BatchControl(None), kv_offload=pool,
                )
                drv.emit1 = lambda *a, **kw: drv._events.append((a, kw))
                drv._events = []
                return drv

            d0, d1 = make_drv(0, st0, p0), make_drv(1, st1, p1)
            # Admit req A (512 tokens), commit into slot 0, retire (offloads!).
            prompt_a = list(range(10, 522))
            for d in (d0, d1):
                d.admit([({'id': 'a', 'max_tokens': 2, 'temperature': 0}, prompt_a, {})])
                ra = d.reqs['a']
                d.model.reserve([ra.live.seq])
                ra.live.seq.tokens = list(prompt_a)
                ra.live.generated = [999, 1000]
                ra.live.finish = 'length'
                d._slot_hw[0] = 512
                d._retire([ra])
            self.assertEqual((len(p0.entries), len(p1.entries)), (1, 1))
            # Evict VRAM slot 0 so restore must come from Host RAM into slot 3 != 0!
            for d in (d0, d1):
                d.prefix_pool.clear()
                # Also occupy slot 0 with another request B so free_slots excludes slot 0!
                d.model.reserve([type('_S', (), {'tokens': []})()])
                d.reqs['a'] = None
                d.reqs.pop('a')
            # Admit req A2 matching prompt_a -> must restore from Host RAM into slot 1 != 0 (lowest free slot)!
            for d in (d0, d1):
                d.admit([({'id': 'a2', 'max_tokens': 2, 'temperature': 0}, prompt_a + [777], {})])
            self.assertEqual(d0.model.slots[d0.reqs['a2'].live.seq], 1)
            self.assertEqual(d1.model.slots[d1.reqs['a2'].live.seq], 1)
            self.assertEqual(d0._events[-1][1]['reason'], 'offload_hit')
            self.assertEqual(d0._events[-1][1]['cached'], 512)
            self.assertEqual(d1._events[-1][1]['reason'], 'offload_hit')
            self.assertEqual(d0.reqs['a2'].mode, 'greedy')  # ensure 'mode' was NOT shadowed!
            # Clean shutdown closes backend.
            for d in (d0, d1):
                d.kv_offload.close()
            self.assertTrue(b0.closed and b1.closed)
        finally:
            kv_plan.SLOTS, kv_plan.SLOT_CONTEXT = old


if __name__ == '__main__':
    unittest.main()
