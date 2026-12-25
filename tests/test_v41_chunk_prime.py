"""Which programs of a chunk share a launch with the wires, and what chunk_prime.py records of 40 layers in the room that there is. CPU only."""
import unittest
from types import SimpleNamespace as NS


class Chunks(unittest.TestCase):
    def test_shared_expert_rides_with_the_gathers(self):
        """gather() puts all four programs of the shared expert, in order, into the launches of two gathers."""
        from rapidtt.v41 import chunk_layer_four

        calls = []

        class DuplexEdges:
            def allgather_duplex(self, qs, planes, co):
                calls.append(co)

        q0 = NS(rank=0, card=0, tt=NS(generic_op='gop'), wf_shared=[('io', f's0_{i}') for i in range(4)],
                appended=[], ops=[])
        q1 = NS(rank=0, card=1, tt=NS(generic_op='gop'), wf_shared=[('io', f's1_{i}') for i in range(4)],
                appended=[], ops=[])
        q0.append = lambda fn, io, desc: q0.appended.append((fn, io, desc))
        q1.append = lambda fn, io, desc: q1.appended.append((fn, io, desc))
        edges = DuplexEdges()
        chunk_layer_four.gather(edges, [q0, q1], ['x0', 'x1'])
        chunk_layer_four.gather(edges, [q0, q1], ['p0', 'p1'], shared=True)
        chunk_layer_four.gather(edges, [q0, q1], ['m0', 'm1'], shared=True)

        self.assertEqual(calls, [None, *([{0: ('io', f's0_{i}'), 1: ('io', f's1_{i}')} for i in pair] for pair in ((0, 1), (2, 3)))])
        # Nothing is left to run by itself.
        self.assertEqual(q0.wf_shared, [])
        self.assertEqual(q1.wf_shared, [])
        self.assertEqual(q0.appended, [])
        self.assertEqual(q1.appended, [])

    def test_what_is_recorded(self):
        """Layers share a recorded part only if everything in it is the same. What does not fit is run program by program, in the same order. Every trace is released."""
        from rapidtt.v41 import chunk_prime
        from rapidtt.v41.step_commands import Commands

        def make_desc(src, addr, val, cb_size=4096, defs=(('A', '1'),), cta=(1,)):
            cfg = NS(processor='RISCV_0', noc='NOC_0', noc_mode='DM_DEDICATED_NOC',
                     math_fidelity='', fp32_dest_acc_en=None, dst_full_sync_en=None,
                     math_approx_mode=None, unpack_to_dest_mode=())
            k = NS(kernel_source=src, core_ranges={(0, 0)}, compile_time_args=cta,
                   common_runtime_args=(), defines=list(defs), config=cfg,
                   runtime_args={0: {0: [addr, val]}})
            cb = NS(total_size=cb_size, core_ranges={(0, 0)},
                    format_descriptors=[NS(buffer_index=0, data_format='uint32', page_size=64, tile=None)])
            return NS(kernels=[k], cbs=[cb], semaphores=[])

        def make_t(addr):
            return NS(buffer_address=lambda a=addr: a, shape=(64, 16), buffer_page_size=lambda: 64, dtype='uint32')

        def gop(io, desc):
            pass

        # 1. Any difference makes another part.
        base_op = (gop, [make_t(0x1000)], make_desc('k.cpp', 0x1000, 7))
        s0 = chunk_prime._section_sig([base_op])
        self.assertIsNotNone(s0)
        self.assertEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1000)], make_desc('k.cpp', 0x1000, 7))]))
        self.assertNotEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1040)], make_desc('k.cpp', 0x1000, 7))]))
        self.assertNotEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1000)], make_desc('k.cpp', 0x1000, 8))]))
        self.assertNotEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1000)], make_desc('k2.cpp', 0x1000, 7))]))
        self.assertNotEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1000)], make_desc('k.cpp', 0x1000, 7, cb_size=8192))]))
        self.assertNotEqual(s0, chunk_prime._section_sig([(gop, [make_t(0x1000)], make_desc('k.cpp', 0x1000, 7, defs=(('A', '2'),)))]))
        self.assertIsNone(chunk_prime._section_sig([(None, lambda: None, ())]))

        # 2. All 40 layers with the room that the cards of both ranks have (MiB).
        mb = 1 << 20
        for rank, start_mb in ((0, [176.48, 201.38]), (1, [173.80, 200.88])):
            # the room above the floor that these pools had when they were measured, with a floor of 33.25 MiB
            free = [int((m - 33.25) * mb) + chunk_prime.TRACE_FLOOR for m in start_mb]
            next_tid = [1]
            live_traces = {}  # (card, tid) -> (ops, cost)
            exec_log = []

            class MockTT:
                def synchronize_device(self, dev):
                    pass

                def execute_trace(self, dev, tid, blocking=False):
                    ops, _ = live_traces[(dev, tid)]
                    exec_log.append(('trace', dev, tid, len(ops)))
                    for fn, io, desc in ops:
                        fn(io, desc)

                def release_trace(self, dev, tid):
                    assert (dev, tid) in live_traces, f'double-free of trace {(dev, tid)}!'
                    _, cost = live_traces.pop((dev, tid))
                    free[dev] += cost

            tt = MockTT()

            def mk_q(c):
                q = NS(card=c, rank=rank, device=c, tt=tt, ops=[])
                def record(ops):
                    # As measured on cards: a block of ten programs takes 0.50 MiB, the four behind the blocks 0.48 MiB.
                    cost = sum(op[2].cbs[0].total_size for op in ops)
                    tid = next_tid[0]; next_tid[0] += 1
                    live_traces[(c, tid)] = (list(ops), cost)
                    free[c] -= cost
                    return tid
                q.record = record
                return q

            chunk = NS(base=[mk_q(0), mk_q(1)], _shared_traces=[{}, {}],
                       _blk_bytes=[int(0.50 * mb), int(0.50 * mb)], _ep_tail_bytes=[int(0.18 * mb)] * 2,
                       _heavy_scale=[1.0, 1.0], cache={})
            e = NS(link=NS(rank=rank))
            saved_pools = chunk_prime.log.pools
            chunk_prime.log.pools = lambda _e: [free[0], 100 << 20, free[1], 100 << 20]
            try:
                post_hits_total = [0, 0]
                tail_hits_total = [0, 0]
                min_fol_k = [8, 8]
                all_cmds = []
                submitted_ids = {0: [], 1: []}
                for l in range(40):
                    qs = [mk_q(0), mk_q(1)]
                    order = []
                    # Cost scaling for heavy vs follower layers matching silicon E2E
                    is_h = l in chunk_prime.TRACE_HEAVY
                    pre_cost = int(0.22 * mb)
                    last = l == 39      # it has neither attention nor experts, so nothing behind its blocks (chunk_layer_four.Rows)
                    if last:
                        pre_cost, blk_cost_c = int(0.10 * mb), [4096] * 2
                    elif is_h:
                        blk_cost_c = [
                            max(int(0.35 * mb),
                                (int(chunk_prime._est_prefix_bytes(l, rank, c) * (1.33 if chunk_prime._is_own_lookup_c0(l, rank, c) else 1.0)) - pre_cost) // 8)
                            for c in (0, 1)
                        ]
                    else:
                        blk_cost_c = [int((0.50 if l < 20 else 0.48) * mb)] * 2
                    post_cost = int(0.50 * mb)
                    tail_cost = int(0.14 * mb)

                    def make_rec_op(c, tag_id, cost, sig_key):
                        def run_fn(io, desc, c=c, tag_id=tag_id):
                            submitted_ids[c].append(tag_id)
                        run_fn.__name__ = 'generic_op'
                        return (run_fn, [make_t(sig_key)], make_desc(f'k_{c}.cpp', sig_key, sig_key & 0xff, cb_size=cost))

                    # in front of the blocks: every layer has its own
                    for c in (0, 1):
                        qs[c].ops.append(make_rec_op(c, ('pre', l, c), pre_cost, 0x10000 + l * 64 + c))
                        order.append((qs[c], len(qs[c].ops) - 1))
                    # eight blocks, its own, too
                    blocks = []
                    for b in range(8):
                        b0 = len(order)
                        for c in (0, 1):
                            qs[c].ops.append(make_rec_op(c, ('blk', l, b, c), blk_cost_c[c], 0x20000 + l * 1024 + b * 16 + c))
                            order.append((qs[c], len(qs[c].ops) - 1))
                        blocks.append((b0, len(order)))
                    # behind the blocks: card 0 has one for even layers and one for odd ones, card 1 the same for all
                    for c in () if last else (0, 1):
                        sig_post = 0x80000 + ((l % 2) if c == 0 else 0) * 16 + c
                        qs[c].ops.append(make_rec_op(c, ('post', sig_post, c), post_cost, sig_post))
                        order.append((qs[c], len(qs[c].ops) - 1))
                    boundary = len(order)
                    # behind the experts: one for even layers and one for odd ones, except for the layers 0 and 13
                    tail_order = []
                    for c in () if last else (0, 1):
                        sig_tail = 0x90000 + (l if l in (0, 13) else (l % 2)) * 16 + c
                        qs[c].ops.append(make_rec_op(c, ('tail', sig_tail, c), tail_cost, sig_tail))
                        tail_order.append((qs[c], len(qs[c].ops) - 1))

                    p = NS(order=order, boundary=boundary, blocks=blocks,
                           commands=Commands(qs, order[:boundary]), tail=Commands(qs, tail_order))
                    all_cmds.append(p)
                    # The experts of a layer take 0.24 MiB.
                    if not last:
                        free[0] -= int(0.24 * mb); free[1] -= int(0.24 * mb)
                    th = chunk_prime._capture_tail_shared(e, chunk, p)
                    ks, ph = chunk_prime._capture_front_cards(e, chunk, p, l)
                    for c in (0, 1):
                        post_hits_total[c] += int(ph[c])
                        tail_hits_total[c] += int(th[c])
                        if not is_h:
                            min_fol_k[c] = min(min_fol_k[c], ks[c])
                        else:
                            want_h = 6 if chunk_prime._is_own_lookup_c0(l, rank, c) else 8
                            self.assertGreaterEqual(ks[c], want_h, f'rank={rank} heavy L{l} c{c} got k={ks[c]}')

                    # Every card runs its programs in their order, recorded or not.
                    submitted_ids[0].clear(); submitted_ids[1].clear()
                    p.commands.submit()
                    for c in (0, 1):
                        sig_post = 0x80000 + ((l % 2) if c == 0 else 0) * 16 + c
                        expect = [('pre', l, c)] + [('blk', l, b, c) for b in range(8)] + [('post', sig_post, c)] * (not last)
                        self.assertEqual(submitted_ids[c], expect, (rank, l, c))

                # All of the 39 layers share their ends but those that have one for the first time.
                self.assertGreaterEqual(post_hits_total[0], 37)
                self.assertGreaterEqual(post_hits_total[1], 38)
                self.assertGreaterEqual(tail_hits_total[0], 35)
                self.assertGreaterEqual(tail_hits_total[1], 35)
                # So many of the eight blocks are recorded in a layer without records of its own.
                self.assertGreaterEqual(min_fol_k[0], 4, f'rank={rank} c0 min_fol_k={min_fol_k[0]}')
                self.assertGreaterEqual(min_fol_k[1], 6, f'rank={rank} c1 min_fol_k={min_fol_k[1]}')
                self.assertGreaterEqual(free[0], chunk_prime.TRACE_FLOOR)
                self.assertGreaterEqual(free[1], chunk_prime.TRACE_FLOOR)

                # Every trace is released, once.
                for p in all_cmds:
                    p.commands.close()
                    p.tail.close()
                for c, pool in enumerate(chunk._shared_traces):
                    q = chunk.base[c]
                    for tid in pool.values():
                        q.tt.release_trace(q.device, tid)
                    pool.clear()
                self.assertEqual(live_traces, {}, f'Leaked traces: {live_traces}')
            finally:
                chunk_prime.log.pools = saved_pools


if __name__ == '__main__':
    unittest.main()
