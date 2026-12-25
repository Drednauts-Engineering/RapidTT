"""Copies of slots and of KV pages (nn/copies.py) on cards: what is copied is the same, and nothing else has changed. They look at the bytes of
the buffers, so it does not matter which formats the planes have."""
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import copies
from rapidtt.nn.engine import State
from rapidtt.nn.vault import Vault
from rapidtt.spec.state import LATEST, PAGES, RING, Plane, State as Kept
from tests.on_cards import cards

SLOTS, KV_PAGES = 3, 5


class Bytes(unittest.TestCase):
    def setUp(self):
        self.cards = mesh = cards()
        self.addCleanup(mesh.close)
        tt, rng = mesh.tt, np.random.default_rng(1)
        rows = dict(layout=tt.ROW_MAJOR_LAYOUT)
        self.state = state = State(mesh, SLOTS, KV_PAGES, 1 << 16)
        # Every card has other numbers, as with the heads of an attention. The pages of a slot do not begin in the first bank.
        for name, shape, format, more in (
                ('keys.0', (KV_PAGES, 2*mesh.n, 96, 64), tt.bfloat8_b, {}), ('keys.1', (SLOTS, mesh.n, 96, 96), tt.bfloat16, {}),
                ('matrix.2', (SLOTS, 4*mesh.n, 64, 64), tt.float32, {}), ('conv.2', (SLOTS*5, 100*mesh.n), tt.uint32, rows),
                ('matrix.3', (SLOTS*3, 40020*mesh.n), tt.uint32, rows)):            # pages of 160 KB, as those of nn/delta.py
            numbers = rng.integers(0, 1 << 32, shape, np.uint32) if format == tt.uint32 else rng.standard_normal(shape, np.float32)
            state.keep(name, mesh.put(numbers, format, split=1, **more))
        self.kinds = Kept({n: Plane(n, PAGES if n == 'keys.0' else RING if n == 'keys.1' else LATEST) for n in state.planes})

    def units(self):
        """{(plane, slot or KV page): the numbers there, one array for each card of this host}"""
        found = {}
        for name, x in self.state.planes.items():
            n = KV_PAGES if name == 'keys.0' else SLOTS
            for card, a in enumerate(self.cards.read(x.tensor)):
                found.update({(name, unit, card): part for unit, part in enumerate(np.split(a, n))})
        return found

    def same(self, want):
        """want: the units that have others' numbers now -> whose. All others are as they were."""
        for (name, unit, card), now in self.units().items():
            before = self.before[name, want.get((name, unit), unit), card]
            self.assertEqual(now.tobytes(), before.tobytes(), (name, unit, card))

    def test_copies(self):
        own = 'keys.1', 'matrix.2', 'conv.2', 'matrix.3'
        # A stage that is too small for them, so that a copy goes in several parts, and a table that is too short.
        for stage, stages, moves in (512, 16, 512), (128, 2, 3):
            with (self.subTest(stage=stage), patch.object(copies, 'STAGE', stage), patch.object(copies, 'STAGES', stages),
                  patch.object(copies, 'MOVES', moves)):
                c = copies.Copies(self.cards, self.state, self.kinds)
                self.before = self.units()
                c.compile()
                self.same({})
                saved = c.save(1, [4, 2])
                self.same({})
                if c.vault:                             # what others save and forget meanwhile takes other blocks
                    for slot in range(SLOTS):
                        c.save(slot, range(KV_PAGES))
                c.fork(0, 1)
                self.same({(name, 1): 0 for name in own})
                c.restore(saved, 2, [0, 3])
                self.same({**{(name, 1): 0 for name in own}, **{(name, 2): 1 for name in own}, ('keys.0', 0): 4, ('keys.0', 3): 2})

    def test_clear(self):
        """Zeros in two planes, and all others are as they were."""
        c, some = copies.Copies(self.cards, self.state, self.kinds), ('keys.0', 'matrix.3')
        before = self.units()
        c.clear([self.state.planes[name] for name in some])
        for (name, *of), now in self.units().items():
            want = before[name, *of]
            self.assertEqual(now.tobytes(), (np.zeros_like(want) if name in some else want).tobytes(), (name, *of))

    def test_planes_that_do_not_divide(self):
        tt = self.cards.tt
        self.state.keep('index.3', self.cards.put(np.zeros((SLOTS*2+1, 64), 'u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
        with self.assertRaisesRegex(ValueError, 'index.3'):
            copies.Copies(self.cards, self.state, Kept({**self.kinds.planes, 'index.3': Plane('index.3', LATEST)}))


class Memory(unittest.TestCase):
    def test_nobody_waits_for_it(self):
        """To pin a segment takes long. It is there before the copies of a long prompt need it, and what nobody has any more is used again."""
        def pin(bytes):
            time.sleep(.2)
            if len(pinned) == most:
                raise OSError('no memory')
            pinned.append(bytes)
            return [], [len(pinned) << 32]*2
        pinned, most = [], None
        memory = Vault(SimpleNamespace(pin=pin, cards=SimpleNamespace(tt=SimpleNamespace(uint32=0, ROW_MAJOR_LAYOUT=0), per_host=2, put=lambda *_, **__: None)))
        self.addCleanup(memory.close)
        kept, counts = [memory._take(1)], (30, 30, 30, 55, 90, 90, 90)      # of a prompt, and of three slots that have to go
        for _ in range(3):
            time.sleep(1.2)                             # until the next prompt
            begin = time.monotonic()
            kept += [memory._take(count) for count in counts]
            self.assertLess(time.monotonic()-begin, .1)
        blocks = [block for room in kept for block in room.blocks]
        self.assertEqual(len({*blocks, *memory.free}), len(blocks)+len(memory.free))
        self.assertEqual(len({*memory.at[0].tolist()}), memory.at.shape[1])
        time.sleep(1.2)
        there = len(pinned)
        for _ in range(20):
            del kept[-len(counts):]
            kept += [memory._take(count) for count in counts]
        time.sleep(1.2)
        self.assertLessEqual(len(pinned), there+1)
        most = len(pinned)                              # from now on the host has no more. That is only an error for who needs it
        while memory.free:
            kept.append(memory._take(min(50, len(memory.free))))
        time.sleep(.3)
        with self.assertRaisesRegex(OSError, 'no memory'):
            memory._take(1)


class Rows(unittest.TestCase):
    """A copy for a position has what a text needs that goes on from there, and nothing else in the other slot has changed."""
    def test_some(self):
        self.cards = mesh = cards()
        self.addCleanup(mesh.close)
        tt, rng, page, ring, reads = mesh.tt, np.random.default_rng(3), copies.PAGE_TOKENS, 128, 64
        state = State(mesh, SLOTS, KV_PAGES, 1 << 16)
        for name, shape, format in (('keys.0', (KV_PAGES, mesh.n, page, 64), tt.bfloat16), ('keys.1', (SLOTS, 2*mesh.n, ring, 96), tt.bfloat8_b),
                                    ('matrix.2', (SLOTS, mesh.n, 64, 64), tt.float32)):
            state.keep(name, mesh.put(rng.standard_normal(shape, np.float32), format, split=1))
        c = copies.Copies(mesh, state, Kept({'keys.0': Plane('keys.0', PAGES), 'keys.1': Plane('keys.1', RING, rows=ring, reads=reads),
                                             'matrix.2': Plane('matrix.2', LATEST)}))
        c.compile()

        def look():
            return {name: [a.copy() for a in mesh.read(x.tensor)] for name, x in state.planes.items()}
        whole = c.size(1)
        for n, back in (5, 0), (64, 0), (100, 0), (128, 0), (200, 0), (page+40, 0), (3*page, 0), (100, copies.ANY), (90, 20), (page-1, 32):
            with self.subTest(n=n, back=back):
                before, saved = look(), c.save(1, [4], n, back)
                self.assertEqual({k: [x.tobytes() for x in a] for k, a in look().items()}, {k: [x.tobytes() for x in a] for k, a in before.items()})
                c.restore(saved, 2, [0], n, back)
                after = look()
                need = {(p % ring) for p in range(max(0, n-back-reads, n-ring), n)}
                tiles = {p//32 for p in need}
                full = range((n-1) % page//32*32+32)                                    # rows of the page, in whole tiles
                for card, (now, was) in enumerate(zip(after['keys.1'], before['keys.1'])):
                    for row in range(ring):
                        self.assertEqual(now[2, :, row].tobytes(), was[1 if row//32 in tiles else 2, :, row].tobytes(), (card, row))
                    np.testing.assert_array_equal(now[:2], was[:2])
                for now, was in zip(after['keys.0'], before['keys.0']):
                    np.testing.assert_array_equal(now[0, :, full], was[4, :, full])
                    np.testing.assert_array_equal(now[0, :, len(full):], was[0, :, len(full):])
                    np.testing.assert_array_equal(now[1:], was[1:])
                for now, was in zip(after['matrix.2'], before['matrix.2']):
                    np.testing.assert_array_equal(now[2], was[1])
                size = mesh.per_host*(2*3*1088*len(tiles)+2*2048*len(full)//32+4*4096)
                self.assertEqual(c.size(1, n, back), size)
                self.assertLessEqual(size, whole)


class Time(unittest.TestCase):
    """How long a slot of the size of those of the models takes. Only on real cards does it say anything."""
    def test_time(self):
        mesh = cards()
        self.addCleanup(mesh.close)
        state = State(mesh, 4, 1, 1 << 16)
        for i in range(36):                             # 1 MB for each head of 16, in FP32: 36 layers of Mistral 5 Nano or Qwen4
            state.keep(f'matrix.{i}', mesh.tt.zeros(mesh.tt.Shape((4, 16//mesh.n, 256, 128)), mesh.tt.float32, mesh.tt.TILE_LAYOUT, mesh.mesh,
                                                    mesh.tt.DRAM_MEMORY_CONFIG))
        c = copies.Copies(mesh, state, Kept({n: Plane(n, LATEST) for n in state.planes}))
        c.compile()
        for name, run in (('fork', lambda: c.fork(0, 1)), ('save', lambda: c.save(0)), ('restore', lambda s=c.save(0): c.restore(s, 2))):
            times = []
            for _ in range(8):
                begin = time.monotonic()
                run()
                mesh.tt.synchronize_device(mesh.mesh)
                times.append(1e3*(time.monotonic()-begin))
            print(f'{name}: {c.size()/1e6:.0f} MB on {mesh.per_host} card(s) of this host, ms: {np.round(times, 2)}', flush=True)


if __name__ == '__main__':
    unittest.main()
