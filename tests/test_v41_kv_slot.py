"""What is copied when the state of a sequence goes to another slot, to host RAM or into a snapshot."""
import unittest
from types import SimpleNamespace as NS

from rapidtt.spec import HUB, LAYOUT, STATE
from rapidtt.v41 import kv_plan
from rapidtt.v41.kv_copies import collect_boundary_records, plan_chunks_paged
from rapidtt.v41.kv_plan import PAGE_TOKENS, plan, plane_shape, replica_pages
from rapidtt.v41.kv_slot import fork_records, planes, slot_planes, snapshot_bytes


def buffers(shapes):
    return {name: NS(shape=shape, buffer_page_size=lambda words=shape[1]: 4*words) for name, shape in shapes.items()}


def cards(rank):
    """The planes of both cards of a serving rank, the draft's rings included."""
    shared = replica_pages(0) | replica_pages(1)
    hub = dict(shared)
    for layer in LAYOUT.layers(rank):
        hub.update(plan(layer, 1).pages())
    if rank == LAYOUT.draft_rank:
        hub.update({p.name: plane_shape(p, kv_plan.SLOTS) for p in STATE if p.layer is None})
    return [buffers(hub), buffers(shared)]


class SlotCopyTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(kv_plan.configure)

    def live(self, pages, slots, n):
        size = {id(buf): name for name, buf in pages.items()}
        return {size[id(buf)]: (stride, live) for buf, stride, live in fork_records(pages, slots, n)}

    def test_a_card_has_the_planes_that_the_layout_gives_it(self):
        kv_plan.configure_paged(8, '2m')
        for rank in range(LAYOUT.ranks):
            for card, pages in enumerate(cards(rank)):
                self.assertEqual(set(planes(pages)), {p.name for p in STATE if LAYOUT.has_plane(rank, card, p)})
                self.assertEqual(set(pages) - set(planes(pages)), {'attn.page_table'})

    def test_a_snapshot_is_charged_at_least_its_size_and_the_same_on_both_ranks(self):
        kv_plan.configure_paged(8, '2m')
        self.assertEqual(snapshot_bytes(), 16 << 20)
        sizes = [collect_boundary_records(NS(slots=8, pages=cards(rank)), 16*PAGE_TOKENS)[1] for rank in (0, 1)]
        self.assertEqual(sizes, [13500416, 14221312])

    def test_host_copies_come_from_the_hub_once(self):
        kv_plan.configure_paged(8, '2m')
        n = 2*PAGE_TOKENS+67
        for rank in range(LAYOUT.ranks):
            chunks, total, partial = plan_chunks_paged(NS(slots=8, pages=cards(rank)), n, [5, 3, 9])
            records = [r for c in chunks for r in c.records]
            self.assertEqual(total, sum(p.live(n)*p.words*4 for p in STATE if LAYOUT.has_plane(rank, HUB, p)))
            self.assertEqual({r.card for r in records}, {HUB})
            self.assertTrue(partial)            # rank 1 has a copy of the carries of rank 0's layers, too

    def test_slots_share_pages_and_nothing_else(self):
        kv_plan.configure_paged(8, '2m')
        hub, _ = cards(1)
        rings = slot_planes(hub)
        self.assertEqual({name.split('.')[1] for name in rings}, {'window', 'partial', 'keys', 'kv'})
        self.assertEqual(self.live(rings, 8, 4096)['draft.kv.1'], (160, 160))
        self.assertNotIn('attn.partial.2', self.live(rings, 8, 4096))
        with self.assertRaisesRegex(ValueError, 'physical page'):
            fork_records(hub, 8, 4096)

    def test_a_kv_plane_must_be_declared(self):
        pages = buffers({'attn.window.0': (160, 512), 'engram.rows': (64, 1536), ('panel.cache', 3): (1, 672)})
        self.assertEqual(set(planes(pages)), {'attn.window.0'})
        with self.assertRaisesRegex(ValueError, 'attn.memory.0'):
            planes({**pages, **buffers({'attn.memory.0': (8, 512)})})

    def test_live_rows_of_a_short_prefix(self):
        self.assertEqual(self.live(buffers(plan(8, 1).pages()), 1, 1501), {
            'attn.window.8': (160, 160), 'attn.global.8': (1 << 19, 750), 'attn.keys.8': (256, 256),
            'attn.tiles.8': (1 << 16, 96), 'attn.partial.8': (17, 17)})
        self.assertEqual(self.live(buffers(plan(20, 1).pages()), 1, 100), {
            'attn.window.20': (160, 100), 'attn.global.20': (1 << 20, 100), 'attn.keys.20': (256, 100),
            'attn.tiles.20': (1 << 17, 16)})


if __name__ == '__main__':
    unittest.main()
