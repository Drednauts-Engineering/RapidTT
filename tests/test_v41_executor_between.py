"""The host between two steps: rows of logits without a copy, the page of the draft, and the relocation of a leaf."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from rapidtt import lookup
from rapidtt.v41 import draft_tree_commit, draft_tree


class Host(unittest.TestCase):
    def test_lookup_outputs_zero_copy_contiguous(self):
        logits = np.arange(6 * 16, dtype=np.float32).reshape(6, 16)
        out = lookup._outputs([10, 20, 30], logits, rows=(0, 1, 4))
        self.assertEqual(len(out), 3)
        for (rows_i, toks_i, arr), r, t in zip(out, (0, 1, 4), (10, 20, 30)):
            self.assertEqual((rows_i, toks_i), ([0], [t]))
            self.assertEqual(arr.shape, (1, 16))
            self.assertTrue(arr.flags.c_contiguous)
            self.assertTrue(np.shares_memory(arr, logits))
            np.testing.assert_array_equal(arr, logits[[r]])

    def test_parse_pairs_and_build_exact(self):
        rng = np.random.default_rng(77)
        s = draft_tree.settings()
        if not s.enabled:
            self.skipTest('draft_tree disabled')
        for _ in range(50):
            page = np.zeros((1 + 4 * 5) * 32, np.uint32)
            props = rng.integers(2, 129280, size=5, dtype=np.uint32)
            page[:5] = props
            for j in range(5):
                base = 32 * (1 + 4 * j)
                sc = rng.standard_normal(4).astype(np.float32)
                sc[0] = max(sc) + 1.0
                ids = [int(props[j]), int(rng.integers(2, 129280)), int(rng.integers(2, 129280)), int(rng.integers(2, 129280))]
                for k in range(4):
                    page[base + 32 * k] = sc[k].view(np.uint32)
                    page[base + 32 * k + 1] = ids[k]
            p, r, m = draft_tree.parse_pairs(page)
            self.assertEqual(p, props.tolist())
            comb = draft_tree.build(s.model, int(rng.integers(10, 500)), p, r, m)
            comb.check()

    def test_relocator_trace_capture_and_release(self):
        captured, executed, released = [], [], []
        tid_counter = [100]

        def begin(dev):
            tid_counter[0] += 1
            return tid_counter[0]

        def end(dev, tid):
            captured.append((dev, tid))

        def exe(dev, tid, blocking=False):
            executed.append((dev, tid))

        def rel(dev, tid):
            released.append((dev, tid))

        tt = NS(
            copy_host_to_device_tensor=lambda h, t: None,
            synchronize_device=lambda dev: None,
            begin_trace_capture=begin,
            end_trace_capture=end,
            execute_trace=exe,
            release_trace=rel,
        )

        class FakeG:
            def __init__(self, storage, card, batch, order):
                self.tt, self.card, self.device = tt, card, f'dev{card}'
                self.ctrl = 'ctrl'
                self.ops = []
                self.closed = False

            def empty(self, *s):
                return 'desc'

            def op(self, name, tensors, **kw):
                self.ops.append((lambda d, p: None, tensors, name))

            def close(self):
                self.closed = True

        buf = NS(buffer_address=lambda: 0x1000, buffer_page_size=lambda: 2048)
        storage = NS(pages=[{'attn.window.0': buf, 'attn.global.20': buf, 'attn.keys.20': buf, 'attn.tiles.20': buf},
                            {'attn.window.0': buf}])
        from unittest import mock
        with mock.patch.object(draft_tree_commit, 'Graph', FakeG), \
                mock.patch('rapidtt.v41.weight_stream.host_u32', lambda _tt, data: data), \
                mock.patch('rapidtt.v41.index_keys.append', lambda g, *a: g.ops.append((lambda d, p: None, a, 'tiles'))):
            r = draft_tree_commit.Relocator(storage)
            r.warm()
            self.assertGreater(len(captured), 0)
            r(4005, 4003)
            self.assertGreater(len(executed), 0)
            r.close()
            self.assertEqual(set(captured), set(released))


if __name__ == '__main__':
    unittest.main()
