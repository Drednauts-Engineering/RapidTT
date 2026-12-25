from dataclasses import FrozenInstanceError
from types import SimpleNamespace
import unittest

from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import controls
from rapidtt.v41.kv_plan import LONG_CONTEXT as N, plan


S = 131072          # positions of a slot when there are eight


class DSAPlanTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)
        kv_plan.configure(8, S)

    def test_all_layers_use_latest_local_producers(self):
        ctrl = controls([0, S-1], [0, 7], N)
        for start in (0, 20):
            source = selector = None
            for layer in range(start, start+20):
                with self.subTest(layer=layer):
                    if layer in (2, 8, 14, 20):
                        source = layer
                    if layer in (2, 8, 14, 20, 24, 28, 32, 36):
                        selector = layer
                    p = plan(layer, 2)
                    capacity = {None: 0, 2: N//2, 8: N//2, 14: N//2, 20: N}[source]
                    self.assertEqual((p.source, p.selector, p.capacity), (source, selector, capacity))
                    self.assertIs(p.lookup, layer == selector)
                    self.assertIs(p.paired, capacity == N//2)
                    self.assertEqual(p.config, {'RAPIDTT_ATTN_CONTEXT': str(N), 'RAPIDTT_ATTN_PREFIX': str(capacity),
                                                'RAPIDTT_KVFMT': '1', 'RAPIDTT_SLOT_CONTEXT': str(S), 'RAPIDTT_SLOTS': '8'})
                    expected = {f'attn.window.{layer}': (8*160, 512)}
                    if source is not None:                          # an eighth of the prefix for each slot
                        expected[f'attn.global.{source}'] = (capacity, 96)
                    if layer == selector:
                        expected[f'attn.keys.{source}'] = (8*256, 128)
                        expected[f'attn.tiles.{source}'] = (capacity//8, 272)
                    if layer in (2, 8, 14):
                        expected[f'attn.partial.{layer}'] = (8*17, 1024)
                    self.assertEqual(p.pages(), expected)
                    first, last = p.rows(ctrl)
                    self.assertIsNone(first.selection)
                    self.assertEqual(last.selection, None if selector is None else (selector, 1))
                    self.assertIs(last.append is not None, layer == source)
                    if layer != source:
                        self.assertIsNone(first.write_partial)
                        self.assertIsNone(last.read_partial)

    def test_visibility_and_first_ranked_row(self):
        positions = [0, 1, 126, 127, 128, 510, 511, 512, 1022, 1023, 1024, 1025, 2047]
        kv_plan.configure(len(positions))
        ctrl = controls(positions, range(len(positions)), N)
        local = [1, 2, 127] + [128]*10
        for layer, visible, length, selected in (
            (1, [0]*13, local, [None]*13),
            (7, [0, 1, 63, 64, 64, 255, 256, 256, 511, 512, 512, 513, 1024],
             [1, 3, 190, 192, 192, 383, 384, 384, 639, 640, 640, 640, 640],
             [None]*11 + [(2, 11), (2, 12)]),
            (25, [1, 2, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 1026, 2048],
             [2, 4, 254, 256, 257, 639] + [640]*7,
             [None]*7 + [(24, i) for i in range(7, 13)]),
        ):
            with self.subTest(layer=layer):
                rows = plan(layer, len(positions)).rows(ctrl)
                self.assertEqual([r.local for r in rows], local)
                self.assertEqual([r.visible for r in rows], visible)
                self.assertEqual([r.n for r in rows], length)
                self.assertEqual([r.selection for r in rows], selected)

    def test_pair_origin_key_warmup_and_mixed_slots(self):
        positions = [0, 1, 2, 1, 2, 3, S-1]
        ctrl = controls(positions, [2, 2, 2, 0, 0, 0, 7], N)
        rows = plan(8, 7).rows(ctrl)
        self.assertEqual([r.append for r in rows], [None, S, None, 0, None, 1, 4*S-1])
        self.assertEqual([r.origin for r in rows], [None, 0, None, 0, None, 2, S-2])
        self.assertEqual([r.previous for r in rows], [None, 0, None, None, None, 4, None])
        self.assertEqual([r.read_partial for r in rows], [None, None, None, 0, None, None, 7*17 + (S//2-1)%17])
        self.assertEqual([r.write_partial for r in rows], [34, None, 35, None, 1, None, None])
        rows = plan(20, 7).rows(ctrl)
        self.assertEqual([r.append for r in rows], [2*S, 2*S+1, 2*S+2, 1, 2, 3, 8*S-1])
        self.assertEqual([r.origin for r in rows], positions)
        for row in rows:
            self.assertEqual((row.previous, row.read_partial, row.write_partial), (None, None, None))

    def test_full_group_write_ahead_preserves_first_window_and_old_carry(self):
        rows = plan(14, 32).rows(controls(range(159, 191), [0]*32, N))
        self.assertEqual(rows[0].window, 159)
        self.assertEqual([r.window for r in rows[1:]], list(range(31)))
        self.assertEqual(rows[0].read_partial, 11)
        self.assertEqual({r.write_partial for r in rows[1::2]}, set(range(17)) - {11})
        self.assertEqual([r.previous for r in rows[2::2]], list(range(1, 31, 2)))

    def test_single_slot_million_context_tail(self):
        kv_plan.configure()
        prefill = controls([N-3, N-2], [0, 0], N)
        decode = controls([N-1], [0], N)
        carry = plan(2, 2).rows(prefill)[-1].write_partial
        self.assertIsNotNone(carry)
        pair = plan(2, 1).rows(decode)[0]
        self.assertEqual((pair.read_partial, pair.origin, pair.append), (carry, N-2, N//2-1))
        direct = plan(20, 1)
        self.assertEqual(direct.pages()['attn.global.20'], (N, 96))
        self.assertEqual(direct.rows(decode)[0].append, N-1)
        for pos, slot in ((N, 0), (0, 1)):
            with self.assertRaises(ValueError):
                controls([pos], [slot], N)

    def test_check_static_pages_and_group_workspace(self):
        kv_plan.configure(2, S)
        p = plan(2, 3)
        pages = {'attn.window.2': SimpleNamespace(shape=(320, 512)),
                 'attn.global.2': SimpleNamespace(shape=(S, 96)),
                 'attn.keys.2': SimpleNamespace(shape=(512, 128)),
                 'attn.tiles.2': SimpleNamespace(shape=(S//8, 272)),
                 'attn.partial.2': SimpleNamespace(shape=(34, 1024))}
        temps = {'attn.selected': SimpleNamespace(shape=(3, 512))}
        p.check_pages(pages, temps)
        for key, shape in (('attn.keys.2', (512, 64)), ('attn.global.2', (S, 512)), ('attn.tiles.2', (S//4, 272)),
                           ('attn.window.2', (256, 512)), ('attn.partial.2', (32, 1024))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.check_pages({**pages, key: SimpleNamespace(shape=shape)}, temps)
        with self.assertRaises(ValueError):
            p.check_pages({}, temps)
        for invalid in ({}, {'attn.selected': SimpleNamespace(shape=(2, 512))}):
            with self.assertRaises(ValueError):
                p.check_pages(pages, invalid)

    def test_immutable_plan_and_invalid_geometry(self):
        p = plan(39, 1)
        with self.assertRaises(FrozenInstanceError):
            p.layer = 0
        p.config.clear()
        self.assertEqual(p.config['RAPIDTT_ATTN_PREFIX'], str(N))
        for args in ((-1, 1), (40, 1), (1, 0), (2, 33), (2, 1.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)

    def test_reject_invalid_controls_and_links_before_submission(self):
        kv_plan.configure(2, S)
        p = plan(2, 3)
        ctrl = controls([510, 511, S-1], [0, 0, 1], N)
        p.rows(ctrl)
        for invalid in (ctrl[:, :255], ctrl[:2], ctrl.astype('float32')):
            with self.assertRaises(ValueError):
                p.rows(invalid)
        for i, field, value in ((0, 3, 0), (1, 2, 0), (1, 0, 512), (2, 2, 2),
                                (2, 3, 4), (2, 1, 2), (2, 0, S)):
            broken = ctrl.copy()
            broken[i, field] = value
            with self.subTest(row=i, field=field), self.assertRaises(ValueError):
                p.rows(broken)
