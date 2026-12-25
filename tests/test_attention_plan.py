"""Which core of the attention of images computes what, and that no core waits for another one forever: rapid_attention() of native/patches.cpp."""
from collections import deque
import unittest

import numpy as np

from rapidtt.nn import patches

NONE = 0xffffffff


def pieces(page):
    """The passes of a core: [[(head, row, rows, keys, zero, source, start, stride, again, takers, ranges)]]"""
    passes, at, out = page[0], 2, []
    for _ in range(passes):
        n, at, some = page[at], at+1, []
        for _ in range(n):
            *one, count = page[at:at+11]
            some.append((*one, [tuple(page[at+11+3*r:at+14+3*r]) for r in range(count)]))
            at += 11+3*count
        out.append(some)
    return out


def order(ranges):
    """The tiles of keys as nn_patch_attend_rows.cpp takes them."""
    (a, b, _), *others = ranges
    return [*range(a, b), *(k for i in range(0, max((b-a for a, b, _ in others), default=0), patches.KEYS)
                            for a, b, _ in others for k in range(a+i, min(b, a+i+patches.KEYS)))]


def blocks(keys):
    return -(-keys//patches.KEYS)


def commands(core, times):
    """(pass, time, place among its pieces, round) in the order of the kernel"""
    return [(p, t, i, b) for p, some in enumerate(core) for t in range(times) for b in range(max((blocks(one[3]) for one in some), default=0))
            for i, one in enumerate(some) if b < blocks(one[3])]


class Plan(unittest.TestCase):
    def check(self, heads, cores, entries, hidden=0, parts=1, times=1):
        """Returns the work of the busiest core, of the average one, and the blocks from GDDR beside those that there are."""
        page = cores+2
        out = patches.plans([(hidden, entries)], heads, [cores]*parts, page, times=times)[0]
        ends = sorted({end for end, *_ in entries})
        ranges = {end: [(a, b, who) for e, a, b, who in entries if e == end] for end in ends}
        seen, loaded, most, all = np.zeros((heads, ends[-1] if ends else 0), int), 0, 0, 0
        for part in range(parts):
            plan = [pieces(row.tolist()) for row in out[part*page:part*page+cores]]
            self.assertFalse(out[part*page+cores:(part+1)*page].any())
            for core in plan:
                work = 0
                for some in core:
                    self.assertLessEqual(sum(one[2] for one in some), patches.MOST)
                    for head, row, rows, keys, zero, source, *_, mine in some:
                        end = next(e for e in ends if e > row)
                        self.assertLessEqual(row+rows, end)             # one window
                        self.assertEqual(mine, ranges[end])
                        self.assertEqual(keys, sum(b-a for a, b, _ in mine))
                        tiles = order(mine)
                        self.assertEqual(sorted(tiles), sorted(k for a, b, _ in mine for k in range(a, b)))
                        self.assertEqual(zero, tiles.index(0) if 0 in tiles else NONE)
                        seen[head, row:row+rows] += 1
                        work += rows*keys
                        loaded += 0 if source else blocks(keys)
                most, all = max(most, work), all+work
            self.run_all(plan, times)
        self.assertTrue((seen == 1).all())
        passes = out[:, 0].max() if out.size else 0
        there = heads*passes*parts*sum(blocks(sum(b-a for a, b, _ in some)) for some in ranges.values())
        return most, all/cores/parts, loaded, there

    def run_all(self, plan, times):
        """The readers of all cores as slowly as they can be: each has room for two blocks, and gives one up when it has the next but one, for a core
        computes a block only when it needs the place of it."""
        core = [dict(commands=commands(some, times), done=0, taken=[0, 0], wanted=[0, 0]) for some in plan]
        waiting = deque(range(len(core)))
        idle = 0
        while waiting:
            self.assertLessEqual(idle, len(waiting), 'the cores wait for each other')
            i = waiting.popleft()
            c = core[i]
            if c['done'] == len(c['commands']):
                if c['taken'] == c['wanted']:
                    idle = 0
                else:
                    waiting.append(i)
                    idle += 1
                continue
            p, t, which, b = c['commands'][c['done']]
            head, row, _, keys, _, source, start, stride, again, takers, ranges = plan[i][p][which]
            self.assertLessEqual(takers, 2)
            place = c['done'] % 2
            ready = c['taken'][place] == c['wanted'][place]
            if ready and source:
                theirs = start+t*again+b*stride
                other = core[source-1]
                # It is the same block of the same keys, and still there.
                q, time, their, round = other['commands'][theirs]
                one = plan[source-1][q][their]
                self.assertEqual((one[0], one[3], one[-1], round, time, q), (head, keys, ranges, b, t, p))
                ready = other['done'] > theirs
                if ready:
                    self.assertLessEqual(other['done'], theirs+2)
                    other['taken'][theirs % 2] += 1
            if ready:
                c['wanted'][place] += takers
                c['done'] += 1
                idle = 0
            else:
                idle += 1
            waiting.append(i)

    def test_whole(self):
        """Images whose patches all see all, on one card, two and four: nobody has more to do than there is a row too much, and each key is read once."""
        for heads, keys, rows in ((16, 128, 128), (16, 172, 172), (16, 172, 86), (16, 172, 43), (16, 128, 32), (16, 120, 7), (16, 40, 1), (16, 2048, 2048),
                                  (16, 288, 288), (16, 2048, 512)):
            for cores in 110, 101:
                most, mean, loaded, there = self.check(heads, cores, [(rows, 0, keys, 0)])
                self.assertLess(most, mean+2*keys, (keys, rows))
                self.assertLessEqual(loaded, there*1.02, (keys, rows))

    def test_windows(self):
        for some in (4, 32, 32, 32, 32, 10, 10, 10, 10), (4, 32, 32, 10, 10), (4, 32, 10), (32,)*16, (1,), (2,)*256, (4, *(32,)*15, *(12,)*8):
            ends = np.cumsum(some).tolist()
            most, mean, loaded, there = self.check(16, 110, [(b, a, b, 0) for a, b in zip([0, *ends], ends)], 28)
            self.assertLess(most, max(1.25*mean, 1100), some)
            self.assertLessEqual(loaded, there, some)

    def test_ranges(self):
        """The keys of other cards, and a card with no patches or few."""
        self.check(16, 101, [(43, 0, 43, 0), (43, 86, 129, 3), (43, 43, 86, 2), (43, 129, 170, 4)], 5)
        self.check(16, 101, [(2, 129, 131, 0), (2, 43, 86, 2), (2, 0, 43, 1), (2, 86, 129, 3)], 5)
        self.check(16, 110, [])

    def test_parts(self):
        self.check(16, 110, [(700, 0, 700, 0)], parts=3)
        self.check(4, 3, [(11, 0, 11, 0), (43, 11, 43, 0)], 3, parts=3)

    def test_any(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            heads, more, parts, rows, keys = rng.integers(1, (17, 40, 3, 200, 200)).tolist()
            ends = np.cumsum(rng.integers(1, 33, rng.integers(1, 12))).tolist()
            self.check(heads, heads+more, [(b, a, b, 0) for a, b in zip([0, *ends], ends)], parts=parts, times=1+rows % 2)
            self.check(heads, heads+more, [(rows, 0, keys, 0)], times=1+rows % 2)


if __name__ == '__main__':
    unittest.main()
