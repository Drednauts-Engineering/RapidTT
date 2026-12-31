"""Regression tests for Issue #3: KV page allocation guards around draft_multi and draft_multi_ahead."""
import random
import unittest

try:
    from tests import test_nn_driver
except ValueError:
    test_nn_driver = None


@unittest.skipIf(test_nn_driver is None, "requires default v4.1 toy driver spec")
class DraftPageBoundaryTests(unittest.TestCase):
    def _done(self, r, rid):
        for rank in (0, 1):
            ev = next((e for e in r.events(rid, rank=rank) if e.get("ev") in ("done", "error")), None)
            if ev is not None:
                return ev
        return None

    def test_issue3_4096_boundary_always_has_pages_for_recorded_depth(self):
        class DeepToy(test_nn_driver.Toy):
            block = 7
            rounds = True

        r = test_nn_driver.ranks(net=DeepToy, pages=4, slots=1, max_batch=1)
        checked_sync = []
        checked_ahead = []
        oob = []

        def wrap_engine(e):
            orig_dm = e.draft_multi
            orig_dma = e.draft_multi_ahead

            def check(entries, depth, bucket):
                key = e.drafts(len(entries), depth)
                if key is None:
                    oob.append(("no_key", depth))
                    return
                rec_depth = key[2]
                for slot, pos, _ in entries:
                    need = e.paged_kv.needed_pages(pos + rec_depth)
                    have = len(e.paged_kv.pages_of(slot))
                    bucket.append((pos, depth, rec_depth, need, have))
                    if need > have:
                        oob.append((pos, depth, rec_depth, need, have))

            e.draft_multi = lambda entries, depth: (check(entries, depth, checked_sync), orig_dm(entries, depth))[1]
            e.draft_multi_ahead = lambda entries, depth: (check(entries, depth, checked_ahead), orig_dma(entries, depth))[1]

        for x in r.r:
            wrap_engine(x.model)
        r.wait_barrier(1)
        prompt = test_nn_driver.text(random.Random(7), 4088)
        r.barrier_send(test_nn_driver.request("b4k", 40, temperature=0, ignore_eos=True), prompt)
        r.wait_barrier(2)
        done = self._done(r, "b4k")
        r.shutdown(2)
        self.assertIsNotNone(done)
        self.assertEqual(done["n"], 40)
        self.assertTrue(checked_sync or checked_ahead)
        self.assertEqual(oob, [], f"OOB draft calls: {oob[:3]}")

    def test_issue3_near_limit_steps_down_draft_depth(self):
        class DeepToy(test_nn_driver.Toy):
            block = 7
            rounds = True

        r = test_nn_driver.ranks(net=DeepToy, pages=2, slots=1, max_batch=1)
        checked = []
        oob = []

        def wrap_engine(e):
            orig_dm = e.draft_multi
            orig_dma = e.draft_multi_ahead

            def check(entries, depth):
                key = e.drafts(len(entries), depth)
                rec_depth = key[2]
                for slot, pos, _ in entries:
                    need = e.paged_kv.needed_pages(pos + rec_depth)
                    have = len(e.paged_kv.pages_of(slot))
                    if pos + rec_depth > e.slot_positions or need > have:
                        oob.append((pos, depth, rec_depth, need, have, e.slot_positions))
                    checked.append((pos, depth, rec_depth))

            e.draft_multi = lambda entries, depth: (check(entries, depth), orig_dm(entries, depth))[1]
            e.draft_multi_ahead = lambda entries, depth: (check(entries, depth), orig_dma(entries, depth))[1]

        for x in r.r:
            wrap_engine(x.model)
        r.wait_barrier(1)
        prompt = test_nn_driver.text(random.Random(13), 8184)
        r.barrier_send(test_nn_driver.request("lim", 8, temperature=0, ignore_eos=True), prompt)
        r.wait_barrier(2)
        done = self._done(r, "lim")
        r.shutdown(2)
        self.assertIsNotNone(done)
        self.assertEqual(done["n"], 8)
        self.assertEqual(oob, [], f"OOB near limit: {oob[:3]}")


if __name__ == "__main__":
    unittest.main()
