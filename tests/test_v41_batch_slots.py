"""Several requests on the host: their places in slots of a shorter context, what the draft model and its wires have for each slot, and
which kind of step comes next. CPU only."""
import unittest
from types import SimpleNamespace as NS

from rapidtt import batch_driver, batch_sched, serve_engine
from rapidtt.v41 import draft_attention, draft_wire, kv_plan, executor, kv_slot, draft_tree_commit, draft_tree
from rapidtt.v41.reference_model import Sequence
from rapidtt.worker_proto import ProtocolError
from tests.fake_engine import Fake
from tests.test_v41_block_times import fake_tt, tensor


class Layout:
    def __init__(self, n, s):
        self.n, self.s = n, s

    def __enter__(self):
        kv_plan.configure(self.n, self.s)

    def __exit__(self, *exc):
        kv_plan.configure(1)


class Slots(unittest.TestCase):
    def test_controls_end_with_the_slot(self):
        comb = draft_tree.chain([10, 11, 12, 13, 14])
        with Layout(8, 32768):
            c = executor.controls([32767, 5, 6], [7, 0, 0], kv_plan.LONG_CONTEXT)
            self.assertEqual(c[:, :2].tolist(), [[32767, 7], [5, 0], [6, 0]])
            with self.assertRaises(ValueError):
                executor.controls([32768], [0], kv_plan.LONG_CONTEXT)
            tc = draft_tree.controls(32762, comb, 5, kv_plan.LONG_CONTEXT)
            self.assertEqual(tc[:, 1].tolist(), [5] * 6)
            self.assertEqual(draft_tree.check_controls(tc, kv_plan.LONG_CONTEXT), list(range(32762, 32768)))
            with self.assertRaises(ValueError):
                draft_tree.controls(32763, comb, 5, kv_plan.LONG_CONTEXT)
            bad = tc.copy()
            bad[5, 0] = 32768
            with self.assertRaises(ValueError):
                draft_tree.check_controls(bad, kv_plan.LONG_CONTEXT)
        # One slot has them all.
        tc1 = draft_tree.controls(40000, comb, 0, kv_plan.LONG_CONTEXT)
        self.assertEqual(tc1[0, 0], 40000)

    def test_a_request_ends_with_its_slot(self):
        drv = serve_engine.Driver.__new__(serve_engine.Driver)
        with Layout(8, 32768):
            drv.model = Fake()
            drv._validate({'id': 'r1', 'max_tokens': 32, 'mode': 'greedy'}, list(range(32768 - 31)))
            with self.assertRaisesRegex(ProtocolError, 'exceeds the 32768 context'):
                drv._validate({'id': 'r1', 'max_tokens': 32, 'mode': 'greedy'}, list(range(32768 - 30)))

    def test_what_a_fork_copies(self):
        def plane(rows, words):
            return NS(shape=(rows, words), buffer_page_size=lambda: words * 4)

        with Layout(8, 131072):
            own = {'attn.window.2': plane(8 * 160, 512), 'attn.global.2': plane(8 * 65536, 96),
                   'attn.keys.2': plane(8 * 256, 128), 'attn.tiles.2': plane(8 * 65536 // 8, 272),
                   'attn.partial.2': plane(8 * 17, 1024)}
            recs = {id(b): (stride, live) for b, stride, live in kv_slot.fork_records(own, 8, 101)}
            self.assertEqual(recs[id(own['attn.window.2'])], (160, 101))
            self.assertEqual(recs[id(own['attn.global.2'])], (65536, 50))
            self.assertEqual(recs[id(own['attn.keys.2'])], (256, 50))
            self.assertEqual(recs[id(own['attn.tiles.2'])], (8192, 8))
            self.assertEqual(recs[id(own['attn.partial.2'])], (17, 17))
            recs_even = {id(b): live for b, _, live in kv_slot.fork_records(own, 8, 100)}
            self.assertNotIn(id(own['attn.partial.2']), recs_even)


class DraftOfEverySlot(unittest.TestCase):
    def test_window_of_the_draft_model(self):
        made = {}

        def _cache(name, r, c):
            made[name] = (r, c)
            return tensor(0x1000, (r, c))

        for n in (1, 8, 16):
            g = NS(slots=n, batch=5, ctrl=tensor(0x2000, (5, 256)), cache=_cache)
            draft_attention.window(g, 0)
            self.assertEqual(made['draft.kv.0'], (n * 160, 512))

    def test_ring_of_the_draft_model(self):
        tt = fake_tt()
        tt.uint32 = 'u32'
        tt.SocketEndpoint = NS(SENDER='S', RECEIVER='R')
        tt.FabricConfig = NS(FABRIC_2D='2D')
        tt.get_fabric_config = lambda dev: '2D'
        tt.get_tt_fabric_max_payload_size_bytes = lambda: 4096
        tt.get_fabric_kernel_defines = lambda dev, mode: []
        tt.DataMovementConfigDescriptor = lambda p, n: (p, n)
        tt.DataMovementProcessor = NS(RISCV_0='r0', RISCV_1='r1')
        tt.NOC = NS(NOC_0='n0', NOC_1='n1')
        tt.TensorAccessorArgs = lambda t: NS(get_compile_time_args=lambda: [0], get_common_runtime_args=lambda: [])
        tt.setup_fabric_connection = lambda dev, a, b, i, sem, cc: [1, 2, 3]
        tt.ProgramDescriptor = lambda **kw: NS(**{'semaphores': [], **kw})

        def make_sock(xy):
            active = [NS(core_coord=NS(x=x, y=y), device_coord=(0, 0)) for x, y in xy]
            return NS(get_active_cores=lambda: active, get_connection_config=lambda: [0, 1],
                      get_fabric_node_id=lambda who, dc: who, get_config_buffer_address=lambda: 0x100)

        edges = NS(local={(0, 2048): (make_sock(draft_wire.CORES[0]), make_sock(draft_wire.CORES[0]))})
        for slots, expect_def in ((1, False), (8, True)):
            ops = []
            g = NS(tt=tt, batch=5, rank=1, card=0, slots=slots, device='d', ops=ops,
                   temp=lambda n, r, c: tensor(0x3000, (r, c)),
                   append=lambda fn, ts, d: ops.append((fn, ts, d)))
            win = tensor(0x4000, (slots * 160, 512))
            win.buffer_page_size = lambda: 2048
            ctrl = tensor(0x5000, (8, 256))
            ctrl.buffer_page_size = lambda: 1024
            draft_wire.append(g, edges, draft_wire.RING, win, ring_sync=ctrl, ring_ctrl_off=896, ring_ctrl_row=6)
            defs = dict(ops[-1][2].kernels[0].defines)
            self.assertEqual('DRAFT_RING_SLOTS' in defs, expect_def)
            if expect_def:
                self.assertEqual(defs['DRAFT_RING_SLOTS'], '8')

    def test_relocation_in_a_slot(self):
        uploaded = []
        rel = draft_tree_commit.Relocator(NS(slots=8), NS(slots=8))
        rel.forks = {
            (0, 'attn.window.0'): (NS(tt=None, device=None), None, None, (lambda d, p: None, None, None),
                                   ('attn.window.2', 'draft.kv.0')),
            (0, 'attn.global.20'): (NS(tt=None, device=None), None, None, (lambda d, p: None, None, None),
                                    ('attn.global.20',)),
        }
        rel._fork_strides = {(0, 'attn.window.0'): 160, (0, 'attn.global.20'): 131072}
        rel.tiles = {20: (NS(tt=None, device=None), [])}
        rel._upload_fork = lambda key, s, d: uploaded.append(('fork', key[1], s, d))
        rel._upload_tile = lambda src, pos, slot=0: uploaded.append(('tile', src, pos, slot))
        rel(10, 8, slot=3)
        self.assertIn(('fork', 'attn.window.0', 3 * 160 + 10, 3 * 160 + 8), uploaded)
        self.assertIn(('fork', 'attn.global.20', 3 * 131072 + 10, 3 * 131072 + 8), uploaded)
        self.assertIn(('tile', 20, 8, 3), uploaded)


class Modes(unittest.TestCase):
    def test_select_mode(self):
        seq = Sequence()
        seq.tokens.extend(range(10))
        req_g = NS(sampled=False)
        req_s = NS(sampled=True)
        l_g = batch_sched.Live(req_g, list(range(10)), 16, seq)
        l_g.generated.append(99)
        self.assertEqual(batch_sched.select_mode([l_g], dspark_ready=True, backlog=0), batch_sched.MODE_SOLO_DSPARK)
        self.assertEqual(batch_sched.select_mode([l_g], dspark_ready=True, backlog=1), batch_sched.MODE_BATCH_DECODE)
        self.assertEqual(batch_sched.select_mode([l_g], dspark_ready=False, backlog=0), batch_sched.MODE_BATCH_DECODE)
        l_s = batch_sched.Live(req_s, list(range(10)), 16, Sequence())
        l_s.seq.tokens.extend(range(10))
        l_s.generated.append(77)
        # A single request whose tokens are sampled is drafted, too, in a mode of its own.
        self.assertEqual(batch_sched.select_mode([l_s], dspark_ready=True, backlog=0),
                         batch_sched.MODE_SOLO_DSPARK_SAMPLED)
        self.assertEqual(batch_sched.select_mode([l_s], dspark_ready=True, backlog=1), batch_sched.MODE_BATCH_DECODE)
        self.assertEqual(batch_sched.select_mode([l_s], dspark_ready=False, backlog=0), batch_sched.MODE_BATCH_DECODE)
        l_p = batch_sched.Live(req_g, list(range(30)), 16, Sequence())
        self.assertEqual(batch_sched.select_mode([l_g, l_p], dspark_ready=True), batch_sched.MODE_MIXED_PD)
        # Prefix pool: hit/extend/rewind/unsafe
        pool = batch_sched.SlotPrefixPool(limit=32)
        pool.record(2, list(range(100, 140)), hw=50)
        self.assertEqual(pool.match(list(range(100, 145)), [0, 2, 5]), (2, 40, 'slot_extend'))
        self.assertEqual(pool.match(list(range(100, 141)), [2]), (2, 40, 'slot_hit'))
        self.assertEqual(pool.match(list(range(100, 125)) + [999], [2]), (2, 25, 'slot_rewind'))
        self.assertEqual(pool.match(list(range(100, 117)) + [999], [2]), (None, 0, 'batch'))  # hw-17=33 > 32
        self.assertEqual(batch_sched.draft_width(l_g, 1), 5)


class Driver(unittest.TestCase):
    def test_one_request_and_then_two(self):
        events = []

        class MockModel(Fake):
            def __init__(self):
                super().__init__(draft_block=5)
                self.draft_calls = []
                self.ahead_calls = []
                self.run_widths = []
                self.discards = 0

            def discard_drafts(self):
                self.discards += 1

            def reserve(self, seqs, *, preferred=None):
                for s in seqs:
                    if s not in self.slots:
                        used = set(self.slots.values())
                        want = preferred.get(s) if preferred else None
                        if want is not None and want not in used:
                            self.slots[s] = want
                        else:
                            # Put first sequence intentionally in slot 3!
                            cand = 3 if (not used and not self.draft_calls) else next(i for i in range(8) if i not in used)
                            self.slots[s] = cand

            def retire(self, seqs):
                self.discard_drafts()
                super().retire(seqs)

            def draft_proposal(self, pos, tok, limit, slot=0):
                self.draft_calls.append((pos, tok, limit, slot))
                return [10, 11, 12, 13, 14][:limit]

            def draft_ahead(self, pos, hist, slot=None):
                self.ahead_calls.append((pos, list(hist), slot))

            def run(self, seqs, chunks, predict, full=False, *, group=0, tree=None, short=None):
                self.run_widths.append((len(seqs), sum(len(c) for c in chunks), [self.slots[s] for s in seqs]))
                out = []
                for s, c in zip(seqs, chunks):
                    s.tokens.extend(c)
                    for i, _ in enumerate(c):
                        # Accept draft tokens 10, 11, 12 then diverge to 99
                        out.append([10, 11, 12, 99, 0, 0][i] if len(c) == 6 else 50)
                self.last_ids = out
                return out

        with Layout(8, 131072):
            m = MockModel()
            sent = []
            link = NS(rank=1, source=None, send=lambda *a: sent.append(a), recv=lambda *a: b'')
            import io
            buf = io.StringIO()
            drv = batch_driver.BatchDriver(m, link, max_batch=8, lookahead=5, chunk=8, out=buf)
            drv.rank = 1
            drv.admit([({'id': 'r1', 'max_tokens': 20, 'mode': 'greedy'}, [1, 2, 3, 4], {})])
            # Tick 1: prefill prompt [1,2,3,4] -> yields first generated token 50
            drv.tick()
            self.assertEqual(drv.solo_blocks, 0)
            self.assertEqual(drv.reqs['r1'].live.pending, 1)
            # Tick 2: Mode 0 SOLO_DSPARK in slot 3!
            drv.tick()
            self.assertEqual(drv.solo_blocks, 1)
            self.assertEqual(m.draft_calls[0], (4, 50, 5, 3))
            self.assertEqual(m.run_widths[-1], (1, 6, [3]))
            self.assertEqual(drv.reqs['r1'].live.generated, [50, 10, 11, 12, 99])
            self.assertEqual(m.ahead_calls[-1][2], 3)
            # Admit r2 -> next tick switches cleanly to Mode 1 (flushes solo, discards pending draft)
            disc_before = m.discards
            drv.admit([({'id': 'r2', 'max_tokens': 10, 'mode': 'greedy'}, [20, 21], {})])
            drv.tick()
            self.assertEqual(drv._mode, batch_sched.MODE_MIXED_PD)
            self.assertGreater(m.discards, disc_before)
            self.assertEqual(m.run_widths[-1][0], 2)


if __name__ == '__main__':
    unittest.main()
