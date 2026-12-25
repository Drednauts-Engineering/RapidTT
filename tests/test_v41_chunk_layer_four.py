"""Chunks on four cards, as a model without a card: which programs share a launch without harm, where the n-gram rows of all cards lie, and
how much of the layers is recorded when the records turn out smaller than expected."""
import unittest
from types import SimpleNamespace as NS

import numpy as np


class Chunks(unittest.TestCase):
    def test_sums_beside_the_transfers(self):
        """The sums of the experts of a whole chunk share their launches with the transfers, and none reads what is still on its way."""
        from rapidtt.v41 import chunk_expert_products, chunk_layer_four

        class FakeBuf:
            def __init__(self, name, rows, width, pitch=None):
                self.name = name
                self.shape = (rows, width)
                self.dtype = 'u32'
                self._pitch = pitch or width * 4
                self._addr = abs(hash(name)) % (1 << 24) * 512

            def buffer_address(self):
                return self._addr

            def buffer_page_size(self):
                return self._pitch

        def span(t):
            base = getattr(t, 'backing', t)
            addr = t.buffer_address()
            sz = t.shape[0] * t.buffer_page_size()
            return (base.name, addr, addr + sz)

        for owner in (True, False):
            rank = 0 if owner else 1
            events = []
            co_combines = []
            standalone_combines = []
            allocated = []

            class MockEdges:
                def duplex_sparse(self, q, y, inv, pkt, *, co=None, defer=False):
                    events.append(('sparse', q.card, span(pkt), defer))
                    if 'sums_rank_100c' in str(co):
                        co_combines.append((q.card, co))
                    return [q.card, pkt], 'sp_desc'

                def duplex(self, q, tx, rx, *, pages, pipe=None, co=None):
                    events.append(('duplex', q.card, span(tx), span(rx), co is not None, pipe is not None))
                    if 'sums_rank_100c' in str(co):
                        co_combines.append((q.card, co))

            def mk_q(c):
                q = NS(card=c, rank=rank, layer=0,
                       tt=NS(uint32='u32', float32='f32', generic_op='gop',
                             ProgramDescriptor=lambda **kw: ('PD', kw)),
                       ops=[])
                q.empty = lambda r, w, c=c: allocated.append((c, r, w)) or FakeBuf(f'co_{c}_{r}_{w}', r, w)
                q.append = lambda fn, io, desc, c=c: standalone_combines.append((c, desc))
                return q

            qs = [mk_q(0), mk_q(1)]
            xs = [NS(q=qs[c],
                     y=FakeBuf(f'y{c}', 9216, 5120),
                     mid=FakeBuf(f'mid{c}', chunk_expert_products.caps(4096)[0] * 72, 512, 2048),
                     rotated=FakeBuf(f'rot{c}', 20480, 512, 2048),
                     route=FakeBuf(f'rt{c}', 4096, 32),
                     index=FakeBuf(f'idx{c}', 4096, 16),
                     common=FakeBuf(f'com{c}', 1024, 5120)) for c in (0, 1)]
            ts = [NS(packet=FakeBuf(f'pkt{c}', 20480, 512, 2048),
                     reply=FakeBuf(f'rep{c}', 10240, 512, 2048)) for c in (0, 1)]
            chunk = NS(base=qs)
            p = NS(layer=0, owner=owner, edges=MockEdges(), t=ts, chunk=chunk, rows=4096)

            orig_co = chunk_layer_four._partial_beside
            orig_prog = chunk_layer_four.program
            chunk_layer_four._partial_beside = lambda q, ts_list, r, own: (ts_list, ('sums_rank_100c', q.card, own, [span(t) for t in ts_list]))
            chunk_layer_four.program = lambda q, name, ts_list, **kw: standalone_combines.append((q.card, name, [span(t) for t in ts_list]))
            try:
                chunk_layer_four._retire_duplex(p, xs)
            finally:
                chunk_layer_four._partial_beside = orig_co
                chunk_layer_four.program = orig_prog

            # 1. t.packet must NEVER be written or touched anywhere in _retire_duplex (experts_fallback safe!)
            for ev in events:
                self.assertNotIn('pkt0', str(ev))
                self.assertNotIn('pkt1', str(ev))
            # 2. Exact combine counts:
            #    - owner: 7 co-issued (t=3..9) x 2 cards = 14 co-issued + 1 standalone (k=7) x 2 cards = 2 -> 16 total!
            #    - non-owner: 8 co-issued (t=1..8) x 2 cards = 16 co-issued + 0 standalone!
            if owner:
                self.assertEqual(len(co_combines), 14)
                self.assertEqual(len(standalone_combines), 2)
            else:
                self.assertEqual(len(co_combines), 16)
                self.assertEqual(len(standalone_combines), 0)
            self.assertEqual(allocated, [])     # every slot is a view of dead EP scratch

    def test_engram_rows(self):
        """The 800 columns of the values on all four cards, or on the two leaves: every column of a chunk is written once, and no buffer lies on another one."""
        from rapidtt.v41 import chunk_matrix, parallel, chunk_extras, engram_gates

        class FakeBuf:
            def __init__(self, name, rows, width, pitch=None):
                self.name = name
                self.shape = (rows, width)
                self.dtype = 'u32'
                self._pitch = pitch or width * 4
                self._addr = abs(hash(name)) % (1 << 20) * 512

            def buffer_address(self):
                return self._addr

            def buffer_page_size(self):
                return self._pitch

        for stripes in ((200, 200, 200, 200), (0, 400, 0, 400)):
            tilized = []
            denses = []
            scatters = []
            duplexes = []
            betweens = []
            engrams = []

            class MockEdges:
                def fan(self, g, b, owner, x0, x1):
                    pass

                def scatter_duplex(self, qs, planes, outs, scratch):
                    self.assert_ok = (len(planes) == 2 and all(p.shape[0] == 12800 for p in planes))
                    scatters.append(([p.shape for p in planes], [o.shape for o in outs]))

                def duplex(self, q, tx, rx):
                    duplexes.append((q.card, tx.shape, rx.shape))

                def between(self, a, b, x, y, key):
                    betweens.append((a.card, b.card, key, x.shape, y.shape))

            def mk_arena(c):
                y_rows = (160 << 20) // 20480 if c == 0 else (140 << 20) // 20480
                mid_rows = 452 * 72
                a = NS(buffers=[FakeBuf(f'y{c}', y_rows, 5120, 20480),
                                FakeBuf(f'mid{c}', mid_rows, 512, 2048)],
                       used=[0, 0], peak=0)
                a.rewind = lambda a=a: setattr(a, 'used', [0, 0])
                return a

            dev = NS(pinned={
                'blk.1.engram_kv.weight': (0, 6400, 6144, 0x1000),
                'blk.1.engram_kv.weight#tp1': (1, 6400 if stripes[0] else 12800, 6144, 0x2000),
            })

            def mk_q(c):
                q = NS(card=c, rank=0, layer=1, dev=dev, weights={}, tt=NS(uint32='u32', bfloat16='bf16'))
                q.weight_width = lambda ptr: 4
                q.op = lambda name, io, *a, **kw: tilized.append((name, io[0].buffer_address()))
                return q

            qs = [mk_q(0), mk_q(1)]
            arena = [mk_arena(0), mk_arena(1)]
            p = NS(layer=1, owner=True, short=False, ep=qs, arena=arena, edges=MockEdges(),
                   chunk=NS(table=FakeBuf('table', 4096, 3072, 12288)),
                   t=[NS(h=FakeBuf(f'h{c}', 1024, 20480)) for c in (0, 1)],
                   make=lambda c, b, ar=None: mk_q(c))

            sv = (parallel.partition, chunk_matrix.dense, engram_gates.engram)
            parallel.partition = lambda name: stripes
            chunk_matrix.dense = lambda q, dims, xs, ys, ptr: denses.append((q.card, dims, len(xs), len(ys)))
            engram_gates.engram = lambda q, h, kv, *, kv_b=None: engrams.append(
                (q.card, h.first, h.shape, kv.shape if kv_b is None else (kv.shape, kv_b.shape)))
            try:
                chunk_extras.engram(p)
            finally:
                parallel.partition, chunk_matrix.dense, engram_gates.engram = sv

            # Exactly 16 unique 256-row table chunks tilized (all 4096 rows covered once!)
            self.assertEqual(len(tilized), 16)
            self.assertEqual(len({addr for _, addr in tilized}), 16)
            # All 4 (card, half) 512-row engram_gates blocks ran on rank 0 (c=0 half=0,1; c=1 half=0,1)!
            self.assertEqual(sorted((c, first) for c, first, _, _ in engrams), [(0, 0), (0, 512), (1, 0), (1, 512)])
            if stripes == (200, 200, 200, 200):
                self.assertEqual(len(scatters), 4)
                self.assertEqual(len(denses), 16)
                self.assertLessEqual(arena[1].used[0], 140 << 20)
            else:
                self.assertEqual(len(duplexes), 4)
                self.assertEqual(len(betweens), 4)  # 2 halves x 2 25 MiB halves (0 local hops for c1 blocks!)
                self.assertEqual(len(denses), 8)
                self.assertLessEqual(arena[1].used[0], 140 << 20)

    def test_small_records(self):
        """Records that take less than expected: the estimate follows, and later layers are recorded whole. The floor stays free."""
        from rapidtt.v41 import chunk_prime
        from rapidtt.v41.step_commands import Commands

        def make_desc(src, addr, val, cb_size=4096):
            cfg = NS(processor='RISCV_0', noc='NOC_0', noc_mode='DM_DEDICATED_NOC',
                     math_fidelity='', fp32_dest_acc_en=None, dst_full_sync_en=None,
                     math_approx_mode=None, unpack_to_dest_mode=())
            k = NS(kernel_source=src, core_ranges={(0, 0)}, compile_time_args=(1,),
                   common_runtime_args=(), defines=[('A', '1')], config=cfg,
                   runtime_args={0: {0: [addr, val]}})
            cb = NS(total_size=cb_size, core_ranges={(0, 0)},
                    format_descriptors=[NS(buffer_index=0, data_format='uint32', page_size=64, tile=None)])
            return NS(kernels=[k], cbs=[cb], semaphores=[])

        def make_t(addr):
            return NS(buffer_address=lambda a=addr: a, shape=(64, 16), buffer_page_size=lambda: 64, dtype='uint32')

        # Records take 35 % less than expected on rank 0.
        mb = 1 << 20
        free = [int((m - 33.25) * mb) + chunk_prime.TRACE_FLOOR for m in (176.5, 201.4)]   # as measured above the floor of then
        next_tid = [1]
        live = {}

        class MockTT:
            def synchronize_device(self, dev): pass
            def execute_trace(self, dev, tid, blocking=False): pass
            def release_trace(self, dev, tid):
                _, cost = live.pop((dev, tid))
                free[dev] += cost

        tt = MockTT()

        def mk_q(c):
            q = NS(card=c, rank=0, device=c, tt=tt, ops=[])
            def record(ops):
                cost = sum(op[2].cbs[0].total_size for op in ops)
                tid = next_tid[0]; next_tid[0] += 1
                live[(c, tid)] = (list(ops), cost)
                free[c] -= cost
                return tid
            q.record = record
            return q

        chunk = NS(base=[mk_q(0), mk_q(1)], _shared_traces=[{}, {}],
                   _blk_bytes=[int(0.50 * mb), int(0.50 * mb)], _ep_tail_bytes=[int(0.18 * mb)] * 2,
                   _heavy_scale=[1.0, 1.0], cache={})
        e = NS(link=NS(rank=0))
        saved_pools = chunk_prime.log.pools
        chunk_prime.log.pools = lambda _e: [free[0], 100 << 20, free[1], 100 << 20]
        try:
            scale = 0.65
            fol_ks = [[], []]
            cmds = []
            for l in range(39):         # the last layer has hardly any programs (chunk_layer_four.Rows)
                qs = [mk_q(0), mk_q(1)]
                order = []
                is_h = l in chunk_prime.TRACE_HEAVY
                pre_c = int(0.14 * mb)
                blk_c = [int(0.32 * mb), int(0.32 * mb)] if not is_h else [
                    max(int(0.22 * mb), int((chunk_prime._est_prefix_bytes(l, 0, c) * scale - pre_c) / 8)) for c in (0, 1)
                ]
                fn = lambda io, d: None
                fn.__name__ = 'generic_op'
                for c in (0, 1):
                    qs[c].ops.append((fn, [make_t(0x1000 + l * 8 + c)], make_desc('k', l, c, cb_size=pre_c)))
                    order.append((qs[c], len(qs[c].ops) - 1))
                blocks = []
                for b in range(8):
                    b0 = len(order)
                    for c in (0, 1):
                        qs[c].ops.append((fn, [make_t(0x20000 + l * 64 + b * 4 + c)], make_desc('k', l, b, cb_size=blk_c[c])))
                        order.append((qs[c], len(qs[c].ops) - 1))
                    blocks.append((b0, len(order)))
                for c in (0, 1):
                    sp = 0x80000 + ((l % 2) if c == 0 else 0) * 8 + c
                    qs[c].ops.append((fn, [make_t(sp)], make_desc('p', sp, c, cb_size=int(0.45 * mb))))
                    order.append((qs[c], len(qs[c].ops) - 1))
                boundary = len(order)
                p = NS(order=order, boundary=boundary, blocks=blocks,
                       commands=Commands(qs, order[:boundary]), tail=Commands(qs, []))
                cmds.append(p)
                free[0] -= int(0.16 * mb); free[1] -= int(0.16 * mb)
                ks, _ = chunk_prime._capture_front_cards(e, chunk, p, l)
                if not is_h:
                    fol_ks[0].append(ks[0]); fol_ks[1].append(ks[1])
            self.assertLess(chunk._heavy_scale[0], 0.80)
            self.assertEqual(fol_ks[0][-1], 8)
            self.assertEqual(fol_ks[1][-1], 8)
            self.assertGreaterEqual(free[0], chunk_prime.TRACE_FLOOR)
            self.assertGreaterEqual(free[1], chunk_prime.TRACE_FLOOR)
            for p in cmds:
                p.commands.close()
            for c, pool in enumerate(chunk._shared_traces):
                for tid in pool.values():
                    chunk.base[c].tt.release_trace(c, tid)
                pool.clear()
            self.assertEqual(live, {})
        finally:
            chunk_prime.log.pools = saved_pools


if __name__ == '__main__':
    unittest.main()
