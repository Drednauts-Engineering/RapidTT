"""What Launch.gather() makes of the cores of a program (nn/launch.py), with descriptors like those of TT-NN: no cards, no simulator."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.nn.launch import Apart, Launch, corners, numbers, rectangles

WIDE, HIGH = 11, 10


class Ranges:
    def __init__(self, ranges):
        self.ranges = lambda: ranges


class TT:
    """What Launch needs of TT-NN here"""
    def __init__(self, **names):
        vars(self).update(names)


NAMES = dict(CoreCoord=lambda x, y: NS(x=x, y=y), CoreRange=lambda start, end: NS(start=start, end=end), CoreRangeSet=Ranges, bfloat16='bf16', float32='fp32', uint32='uint32',
             CBFormatDescriptor=lambda index, format, page, tile: NS(buffer_index=index), TileDescriptor=lambda *size: None, BufferType=NS(L1='L1'),
             CBDescriptor=lambda size, ranges, formats: NS(total_size=size, core_ranges=ranges, format_descriptors=formats, has_buffer=lambda: False),
             SemaphoreDescriptor=lambda id, core_ranges, initial_value: NS(id=id, core_ranges=core_ranges))


def pairs(cores):
    return frozenset((i % WIDE, i//WIDE) for i in cores)


class Gather(unittest.TestCase):
    def launch(self, free=0):
        """free: bytes of L1 that nobody has"""
        tt = TT(**NAMES, get_memory_view=lambda mesh, type: NS(largest_contiguous_bytes_free_per_bank=free))
        return Launch(NS(tt=tt, mesh=None, grid=NS(x=WIDE, y=HIGH)))

    def kernels(self, p, *groups):
        p.kernels += [NS(core_ranges=p.cores(cores)) for cores in groups]

    def where(self, p):
        return [numbers(corners(b.core_ranges)) for b in p.buffers]

    def test_rectangles(self):
        """Every core is in one of them, and none of them could be part of the one above it: so TT-Metal makes the same ones (CoreRangeSet)."""
        rng = np.random.default_rng(0)
        for density in (.05, .3, .6, .9, 1.)*40:
            some = pairs(np.flatnonzero(rng.random(WIDE*HIGH) < density))
            found = rectangles(some)
            self.assertEqual(sum(len(numbers((r,))) for r in found), len(some))
            self.assertEqual(numbers(found), some)
            for left, top, right, bottom in found:
                self.assertFalse(any(a == left and c == right and d == top-1 for a, _, c, d in found))
                for x in (left-1, right+1):             # as wide as the cores of each of its rows beside each other
                    self.assertFalse(any((x, y) in some for y in range(top, bottom+1)))

    def test_one_rectangle_for_all(self):
        """Buffers and semaphores on 96, 97 and 110 cores, as in the sum over the cards: the kernels are on all of them, and so are these behind it."""
        p = self.launch()
        self.kernels(p, range(110), range(110))
        p.buffer(0, range(96), 'bf16', 4), p.buffer(1, range(97), 'fp32', 1), p.buffer(2, range(110), 'uint32', 2, page=64)
        p.semaphore(cores=range(12)), p.semaphore()
        p.gather()
        self.assertEqual({corners(x.core_ranges) for x in (*p.buffers, *p.semaphores)}, {((0, 0, 10, 9),)})

    def test_groups(self):
        """A buffer goes to the rectangles of the groups that it touches, and to no others. A core without kernels needs none."""
        p = self.launch(1 << 20)
        self.kernels(p, range(96), [96], range(97, 103))
        p.buffer(0, range(90), 'bf16', 4), p.buffer(1, range(110), 'bf16', 1), p.buffer(2, [98], 'bf16', 1), p.buffer(3, [109], 'bf16', 1)
        p.semaphore()
        p.gather()
        first, root, more = ((0, 0, 10, 7), (0, 8, 7, 8)), ((8, 8, 8, 8),), ((0, 9, 3, 9), (9, 8, 10, 8))
        self.assertEqual([set(corners(b.core_ranges)) for b in p.buffers], [{*first}, {*first, *root, *more}, {(9, 8, 10, 8)}, {(10, 9, 10, 9)}])
        self.assertEqual(set(corners(p.semaphores[0].core_ranges)), {*first, *root, *more})

    def test_a_number_that_stands_for_two(self):
        p = self.launch(1 << 20)
        self.kernels(p, range(22))
        p.buffer(0, range(11), 'bf16', 4), p.buffer(0, range(11, 22), 'bf16', 2), p.buffer(1, range(3), 'bf16', 2)
        before = self.where(p)
        p.gather()
        self.assertEqual(self.where(p), before)

    def test_room(self):
        """Buffers that stood side by side stand above each other then. That is how it goes if there is room."""
        for free, more in (0, False), (3*2048-1, False), (3*2048, True):
            p = self.launch(free)
            self.kernels(p, range(22))
            p.buffer(0, range(11), 'bf16', 2), p.buffer(1, range(11, 22), 'bf16', 1)
            before = self.where(p)
            self.assertEqual(p.height([corners(b.core_ranges) for b in p.buffers]), 2*2048)
            p.gather()
            self.assertEqual(self.where(p) != before, more)
            self.assertEqual(p.height([corners(b.core_ranges) for b in p.buffers]), (3 if more else 2)*2048)

    def test_filled(self):
        """So many cores that they are one rectangle, whatever their share of a row."""
        for count, others in (48, 0), (66, 0), (22, 48), (24, 48), (56, 48), (6, 0):
            apart = Apart.beside(count, others, 110, WIDE) if others else Apart.block(count, 110, WIDE)
            n = apart.filled(count)
            self.assertTrue(count <= n < count+apart.share and n <= len(apart.cores))
            self.assertEqual(len(rectangles(pairs(apart.cores[:n]))), 1)


if __name__ == '__main__':
    unittest.main()
