"""The free room of a card (rapidtt.v41.room): by hand, and as the allocator of TT-Metal has it (tools/sim 0 -m unittest tests.test_v41_room)."""
import random
from types import SimpleNamespace as NS
import unittest

from rapidtt.v41 import room
from tests.on_cards import cards


def view(*blocks):
    return NS(block_table=[dict(address=str(at), size=str(size), allocated=used) for at, size, used in blocks])


class Room(unittest.TestCase):
    def test_read(self):
        used, holes = room.read(view((0, 64, 'yes'), (64, 192, 'no'), (256, 64, 'yes'), (320, 0, 'no')))
        self.assertEqual((used, holes), ({0: 64, 256: 64}, [[64, 256]]))

    def test_buffers_that_go_join_the_holes_beside_them(self):
        holes = [[64, 128], [512, 1024]]
        self.assertEqual(room.without(holes, {128: 64, 448: 64}), [[64, 192], [448, 1024]])
        self.assertEqual(room.without(holes, {128: 384}), [[64, 1024]])
        self.assertEqual(holes, [[64, 128], [512, 1024]])

    def test_buffers_fit_one_by_one(self):
        holes = [[0, 100], [200, 500], [600, 1000]]
        self.assertTrue(room.fits(holes, [300, 100, 400]))
        self.assertFalse(room.fits(holes, [300, 101, 400]))         # 800 are free, but in no hole of its own is room for the last one
        self.assertFalse(room.fits(holes, [50, 100, 300, 400]))     # the 100 go where 300 are free: this is the first hole for them
        self.assertEqual((room.fits([], []), room.fits([], [1])), (True, False))


class OnCards(unittest.TestCase):
    def setUp(self):
        self.cards = cards()
        self.addCleanup(self.cards.close)

    def test_the_runtime_takes_the_first_hole_from_below(self):
        """Buffers of random sizes come and go. Each new one lies where room.fits() counts on it."""
        tt, rng, page, live = self.cards.tt, random.Random(1), 4096, []
        look = lambda: room.read(tt.get_memory_view(self.cards.mesh, tt.BufferType.DRAM))
        for _ in range(300):
            if len(live) > 20 and rng.random() < .5:
                buffer, own = live.pop(rng.randrange(len(live)))
                holes = look()[1]
                tt.deallocate(buffer)
                self.assertEqual(look()[1], room.without(holes, own))
                continue
            pages = rng.choice((1, 3, 20, 100, 900))*rng.randrange(1, 9)
            used, holes = look()
            buffer = tt.empty([8*pages, page//4], dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, device=self.cards.mesh)
            now, _ = look()
            own = {at: size for at, size in now.items() if at not in used}
            self.assertEqual(own, {next(a for a, b in holes if b-a >= pages*page): pages*page})
            live.append((buffer, own))


if __name__ == '__main__':
    unittest.main()
