from types import SimpleNamespace as NS
from unittest import TestCase

from rapidtt.v41.plan_cache import PlanCache
from rapidtt.v41.step_commands import Commands


class PlanCacheTests(TestCase):
    # Different trace and DRAM charges on the projection and expert cards (MiB).
    costs = {(1, True): ((48, 16), (64, 8)), (8, False): ((72, 60), (76, 12)),
             (8, True): ((80, 72), (76, 12))}

    def setUp(self):
        self.events, self.limit = [], {}
        self.serial = 0
        self.capacity = 2
        # Include persistent allocations, e.g. control traces on card zero.
        self.used = {(0, 'trace'): 2, (1, 'trace'): 0,
                     (0, 'dram'): 32000, (1, 'dram'): 32340}
        tt = NS(BufferType=NS(TRACE='trace', DRAM='dram'), get_memory_view=self.view,
                synchronize_device=lambda card: self.events.append(('sync', card)),
                execute_trace=lambda card, tid, blocking: self.events.append(('run', card, tid, blocking)),
                release_trace=self.release)
        self.device = NS(cards=[0, 1], tt=tt)
        self.engine = NS(micro=8)
        self.cache = PlanCache(NS(dev=self.device))

    def view(self, card, kind):
        self.events.append(('view', card, kind))
        used = self.used[card, kind]
        total = 256 if kind == 'trace' else 32768
        largest = min(total-used, self.limit.get((card, kind), total))
        return NS(num_banks=8, total_bytes_per_bank=total << 17,
                  total_bytes_allocated_per_bank=used << 17,
                  total_bytes_free_per_bank=(total-used) << 17,
                  largest_contiguous_bytes_free_per_bank=largest << 17)

    def release(self, card, tid):
        self.events.append(('release', card, tid))
        self.used[card, 'trace'] -= self.costs[tid[1]][card][0]

    def build(self, engine, batch, micro, predict):
        self.assertLess(len(self.cache.plans), self.capacity)
        self.serial += 1
        key = batch, predict
        tid = self.serial, key
        self.events.append(('build', tid))
        queues = []
        for card, (trace, dram) in enumerate(self.costs[key]):
            self.used[card, 'dram'] += dram
            def record(ops, card=card, trace=trace):
                self.used[card, 'trace'] += trace
                return tid
            queues.append(NS(device=card, card=card, tt=self.device.tt, record=record,
                             ops=[(lambda *_: None, None, None)]))
        cmds = Commands(queues, [(q, 0) for q in queues])

        def close():
            cmds.close()
            for card, (_, dram) in enumerate(self.costs[key]):
                self.used[card, 'dram'] -= dram
        return NS(commands=cmds, batch=batch, close=close, tid=tid)

    def run_step(self, batch, predict, *scan):
        step = self.cache.get(self.engine, (batch, predict, *scan), self.build)
        if step.commands.submit():
            step.commands.capture()
        return step

    def test_alternating_shapes_replay_both_cards_without_sync_or_probes(self):
        initial = self.used.copy()
        cold = self.run_step(1, True)
        prompt = self.run_step(8, False)
        self.assertFalse(cold.commands.segments)
        decode = self.run_step(1, True)
        self.events.clear()
        for _ in range(3):
            self.assertIs(self.run_step(8, False), prompt)
            self.assertIs(self.run_step(1, True), decode)
        self.assertEqual(self.events, [('run', c, step.tid, False) for _ in range(3)
                                      for step in (prompt, decode) for c in (0, 1)])      # the hub first
        self.cache.close()
        self.cache.close()
        self.assertEqual(self.used, initial)

    def test_a_session_reuses_only_measured_keys_and_rechecks_each_card(self):
        self.capacity = 8
        initial = self.used.copy()
        self.costs = {(n, head): ((10, 8*n), (6, 6)) for n, head in
                      [(8, False), (7, False), (7, True), (6, True), (1, True)]}
        for key in self.costs:
            self.run_step(*key)
            self.assertEqual(list(self.cache.plans), [key])  # unseen heads run alone
        for key in self.costs:
            self.run_step(*key)
        self.assertEqual(len(self.cache.plans), 5)
        self.events.clear()
        for key in self.costs:
            self.run_step(*key)
        self.assertEqual([e[:2] for e in self.events], [('run', 0), ('run', 1)]*5)
        # A new shape as wide as the prefill flushes all five. Even an already
        # measured key cannot borrow the workspace on a single fragmented peer.
        self.costs[8, True] = ((9, 36), (6, 6))
        self.run_step(8, True)
        self.assertEqual(list(self.cache.plans), [(8, True)])
        self.run_step(8, False)
        self.run_step(1, True)
        self.limit[1, 'dram'] = 261
        self.run_step(7, True)
        self.assertEqual(list(self.cache.plans), [(7, True)])
        self.cache.close()
        self.assertEqual(self.used, initial)

    def test_live_descriptors_are_limited_even_with_room(self):
        self.capacity = 8
        keys = [(8, False)] + [(n, True) for n in range(1, 9)]
        self.costs = dict.fromkeys(keys, ((10, 32), (6, 6)))
        for key in keys:
            self.run_step(*key)
        hot = self.run_step(1, True)
        for key in keys:
            self.run_step(*key)
        self.assertEqual(len(self.cache.plans), 8)
        self.assertIs(self.run_step(1, True), hot)
        self.cache.close()

    def test_wide_steps_run_alone_without_disabling_small_pairs(self):
        self.costs = {**self.costs, (9, False): ((84, 80), (80, 16)),
                      (32, True): ((96, 256), (88, 20))}
        for key in ((9, False), (32, True)):
            self.run_step(1, True)
            prompt = self.run_step(8, False)
            decode = self.run_step(1, True)
            self.assertIs(self.run_step(8, False), prompt)
            self.assertIs(self.run_step(1, True), decode)
            wide = self.run_step(*key)
            self.assertFalse(prompt.commands.segments or decode.commands.segments)
            self.assertIs(self.run_step(*key), wide)
            self.run_step(1, True)
            self.assertFalse(wide.commands.segments)
            self.assertEqual(len(self.cache.plans), 1)
            self.cache.close()

    def test_distinct_heads_and_hot_decode_survives_a_cold_tail(self):
        self.costs = {**self.costs, (8, True): ((110, 72), (76, 12))}       # two of the three fit
        self.run_step(1, True)
        prefill = self.run_step(8, False)
        self.run_step(8, True)
        # Don't size an unseen rank-one vocabulary projection from a status trace.
        self.assertFalse(prefill.commands.segments)
        hot = self.run_step(1, True)
        for _ in range(3):
            self.run_step(1, True)
        self.run_step(8, False)
        self.run_step(8, True)
        self.assertIs(self.run_step(1, True), hot)

    def test_each_pool_needs_a_contiguous_extent_on_each_card(self):
        for pool, limit in (((0, 'trace'), 47), ((1, 'trace'), 63),
                            ((0, 'dram'), 271), ((1, 'dram'), 263)):
            with self.subTest(pool=pool):
                self.run_step(1, True)
                prompt = self.run_step(8, False)
                self.limit[pool] = limit
                self.run_step(1, True)
                self.assertFalse(prompt.commands.segments)
                self.limit.clear()
                self.cache.close()

    def test_a_plan_that_never_ran_is_not_kept(self):
        self.run_step(1, True)
        pending = self.cache.get(self.engine, (8, False), self.build)
        self.run_step(1, True)
        self.assertNotIn(pending, self.cache.plans.values())

    def test_a_failed_build_leaves_no_current_plan(self):
        prompt = self.run_step(8, False)
        def check(*args):
            self.assertFalse(prompt.commands.segments)
            self.assertIsNone(self.cache.current)
            raise RuntimeError('construction failed')
        with self.assertRaisesRegex(RuntimeError, 'construction failed'):
            self.cache.get(self.engine, (16, True), check)
        self.assertIsNone(self.cache.current)

    def test_stale_allocation_count_does_not_teach_a_zero_cost(self):
        self.run_step(1, True)
        stale = self.view(1, 'dram')
        self.device.tt.get_memory_view = lambda c, k: stale if (c, k) == (1, 'dram') else self.view(c, k)
        prompt = self.run_step(8, False)
        self.device.tt.get_memory_view = self.view
        self.run_step(1, True)
        self.assertFalse(prompt.commands.segments)

    def test_unknown_or_aliased_accounting_keeps_one_plan(self):
        def unsupported(*args):
            raise RuntimeError('no trace stats')
        for probe in (unsupported, lambda *args: NS(num_banks=8),
                      lambda card, kind: self.view(card, 'dram')):
            with self.subTest(probe=probe):
                self.run_step(1, True)
                prompt = self.run_step(8, False)
                self.device.tt.get_memory_view = probe
                self.run_step(1, True)
                self.assertFalse(prompt.commands.segments)
                self.device.tt.get_memory_view = self.view
                self.cache.close()
