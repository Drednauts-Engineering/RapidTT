"""Where the kernels of a trace stand (native/places.cpp): tools/sim 1 -m unittest tests.test_nn_places. The first class needs no cards."""
import ctypes
import gzip
import json
import os
from pathlib import Path
import unittest

import numpy as np

from rapidtt import ops
from rapidtt.nn.cards import Recording
from rapidtt.nn.launch import Launch
from rapidtt.nn.rows import everywhere
from tests.on_cards import cards

QUEUED = 7                          # so many programs a core can know of beside the one that runs
FILE = Path(__file__).parent/'fixtures/places.json.gz'


def ours(kernels, rest, big, ring):
    """The places of native/places.cpp: for each program those of its arguments and of its kernels, -1 if they are there."""
    count, at = len(kernels), np.zeros((len(kernels), 2), np.int64)
    lib = ops.backend()
    lib.rapid_kernel_places_try.restype = ctypes.c_int64
    arrays = [np.asarray(a, t) for a, t in ((kernels, np.int32), (rest, np.uint32), (big, np.uint32))]
    late = lib.rapid_kernel_places_try(count, *(a.ctypes.data_as(ctypes.c_void_p) for a in arrays), ctypes.c_uint32(ring), at.ctypes.data_as(ctypes.c_void_p))
    return late, at


class Theirs:
    """allocate_region() of TT-Metal 0.84.0 (tt_metal/impl/dispatch/simple_trace_allocator.cpp), as it is. It has given the places of the library itself in 42 traces of 339 programs, all of them."""
    def __init__(self, size, following):
        """following: for each program the next one with its kernels, or None"""
        self.size, self.following, self.where, self.regions = size, following, {}, {}         # place -> [index, whether kernels, bytes, which]

    def allocate(self, size, index, kernels, which, down):
        single, best, order = np.float32, (np.inf, None), sorted(self.regions)
        old = set()

        def evaluate(at):
            nonlocal best
            cost, last = single(0), None
            for a in order:
                mine = self.regions[a]
                if a >= at+size:
                    break
                if a+mine[2] <= at:
                    continue
                if mine[0] == index:
                    return False
                following = self.following[mine[0]] if mine[1] else None
                if following is not None:
                    cost = single(cost+(single(1e9) if following == index else single(mine[2])/single(following-index)))
                elif index-mine[0] > 8:
                    old.add(a)
                last = max(-1 if last is None else last, mine[0])
            if last is not None and index-last < 7:
                cost = single(cost+single(1e8)*single(1 << (7-(index-last))))
            if cost < best[0]:
                best = cost, at
            return cost == 0
        if down:
            places = [self.size-size, *(a-size for a in reversed(order) if a >= size and a != self.size)]
        else:
            places = [a for a in (0, *(a+self.regions[a][2] for a in order)) if a+size <= self.size]
        for at in places:
            if evaluate(at):
                break
        for a in old:
            self._gone(a)
        return best[1]

    def _gone(self, a):
        if self.regions[a][1]:
            self.where.pop(self.regions[a][3], None)
        del self.regions[a]

    def put(self, at, size, index, kernels, which):
        for a in [a for a, mine in self.regions.items() if a < at+size and at < a+mine[2]]:
            self._gone(a)
        self.regions[at] = [index, kernels, size, which]
        if kernels:
            self.where[which] = at


def theirs(kernels, rest, big, ring):
    following, seen = [None]*len(kernels), {}
    for i in reversed(range(len(kernels))):
        following[i], seen[kernels[i]] = seen.get(kernels[i]), i
    ring, found = Theirs(ring, following), []
    for i, which in enumerate(kernels):
        at = ring.allocate(rest[i], i, False, which, True)
        ring.put(at, rest[i], i, False, which)
        if which in ring.where:
            ring.regions[ring.where[which]][0] = i
            found.append((at, -1))
            continue
        there = ring.allocate(big[i], i, True, which, following[i] is None)
        if there is None:                               # with an empty ring
            ring.where.clear(), ring.regions.clear()
            at = ring.allocate(rest[i], i, False, which, True)
            ring.put(at, rest[i], i, False, which)
            there = ring.allocate(big[i], i, True, which, following[i] is None)
        ring.put(there, big[i], i, True, which)
        found.append((at, there))
    return found


class Books:
    """What TT-Metal notes about the places, and whom a program waits for by that (allocate_trace_programs_on_subdevice). put(): as in native/places.cpp"""
    def __init__(self):
        self.regions, self.where, self.last = {}, {}, -1

    def put(self, at, size, index, which=None):
        last = -1
        for a in [a for a, (_, bytes, _) in self.regions.items() if a < at+size and at < a+bytes]:
            old, _, kernels = self.regions.pop(a)
            self.where.pop(kernels, None)
            last = max(last, old)
        self.regions[at] = index, size, which
        if which is not None:
            self.where[which] = at
        return last

    def add(self, i, rest, big):
        """rest, big: whom the two places wait for. Returns up to which program all have ended before anything is sent, and before the kernels are"""
        before, big = self.last, max(big, i-QUEUED)
        if rest > self.last or big > self.last:
            first, self.last = rest > self.last, max(rest, big, self.last)
            return self.last if first else before, self.last
        return before, before


class Waits(unittest.TestCase):
    def sequences(self):
        """The programs of steps of the four models, with one row and with eight, on one, two and four cards: which kernels they have, and how many bytes. In the order in which they run."""
        for case in json.loads(gzip.decompress(FILE.read_bytes())):
            yield case['name'], case['kernels'], *([case[what][k] for k in case['kernels']] for what in ('rest', 'big')), case['ring']

    def check(self, name, kernels, rest, big, ring, places):
        """Nobody gets a place that a program still uses. This looks at each 16 bytes for itself, and not at the books of TT-Metal."""
        owner, books, there, last = np.full(ring//16, -1), Books(), {}, {}                    # there: of the kernels, their place. last: and who has used them
        for i, (which, (at, kernel)) in enumerate(zip(kernels, places)):
            where = slice(at//16, (at+rest[i])//16)
            self.assertTrue(0 <= at <= ring-rest[i] and not at % 16, (name, i))
            used, sent = owner[where].max(), None
            waits = books.put(at, rest[i], i), -1
            owner[where] = i
            if kernel < 0:                              # they have to be there, as they were
                self.assertIn(which, there, (name, i))
                mine = slice(there[which]//16, (there[which]+big[i])//16)
                self.assertTrue((owner[mine] == last[which]).all(), (name, i, 'somebody has been there'))
                self.assertEqual(books.where[which], there[which])
                books.regions[there[which]] = i, big[i], which
                owner[mine] = last[which] = i
            else:
                self.assertTrue(0 <= kernel <= ring-big[i] and not kernel % 16, (name, i))
                mine = slice(kernel//16, (kernel+big[i])//16)
                sent = owner[mine].max()
                self.assertLess(sent, i, (name, i, 'its own arguments'))
                waits = waits[0], books.put(kernel, big[i], i, which)
                owner[mine], there[which], last[which] = i, kernel, i
            first, then = books.add(i, *waits)
            self.assertLessEqual(used, first, (name, i, 'its arguments come before somebody has ended'))
            if sent is not None:
                self.assertLessEqual(sent, then, (name, i, 'its kernels come before somebody has ended'))
            self.assertGreaterEqual(then, i-QUEUED)

    def test_nobody_is_overwritten(self):
        for name, *case in self.sequences():
            late, places = ours(*case)
            self.assertGreaterEqual(late, 0)
            self.check(name, *case, places)
            self.check(name, *case, theirs(*case))

    def test_random_programs(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            some, count = int(rng.integers(2, 30)), int(rng.integers(2, 200))
            sizes = 16*rng.integers(1, 4000, some)
            kernels, rest = rng.integers(0, some, count).tolist(), (16*rng.integers(1, 60, count)).tolist()
            case = kernels, rest, sizes[kernels].tolist(), 16*8000
            late, places = ours(*case)
            self.assertGreaterEqual(late, 0)
            self.check('random', *case, places)
            self.check('random', *case, theirs(*case))

    def test_a_program_that_does_not_fit(self):
        late, _ = ours([0, 1], [160, 160], [1600, 16*8000], 16*8000)
        self.assertEqual(late, -1)


class Traces(unittest.TestCase):
    def test_numbers(self):
        """Programs that depend on each other, with the kernels of the first layers of Qwen4: a trace gives the numbers that it has to, also when it runs again, with places from here and with those
        of TT-Metal."""
        if os.environ.get('RAPIDTT_KERNEL_PLACES') == '0':
            self.skipTest('TT-Metal finds the places itself')
        mesh = cards(trace_bytes=16 << 20, ring=64 << 10)
        self.addCleanup(mesh.close)
        lib, rng, wide = ops.backend(), np.random.default_rng(1), mesh.grid.x*mesh.grid.y
        numbers, case = everywhere(mesh, 16), next(c for c in json.loads(gzip.decompress(FILE.read_bytes())) if c['name'] == 'qwen4-35b-a3b, 4 cards, 8 rows')
        which = case['kernels'][:100]
        pads = [max(0, bytes//2-400)//4 for bytes in case['big']]                       # words for each of two movers. The largest ones are half of the ring
        more = rng.integers(0, 1 << 20, (len(which), 2)).tolist()
        want = [[0, 0], [0, 0]]
        for on in 1, 0:
            before = lib.rapid_kernel_places(on)

            def programs():
                for i, k in enumerate(which):
                    p = Launch(mesh)
                    for side in range(2):
                        p.move('../../tests/nn_places', range(wide), side, common=[numbers.buffer_address(), more[i][side], 2000*(k % 5 == 1), *[0]*(k % 3), i], which=k, side=side, pad=pads[k])
                    p.run(numbers, numbers)

            def right(times):
                for _ in range(times):
                    for i, k in enumerate(which):
                        for side in range(2):
                            x = want[side][0]*31+k
                            want[side] = [(x*17+more[i][side]+i) & 0xffffffff, want[side][1]+1]
                for got in mesh.read(numbers):
                    got = got.reshape(wide, 16)
                    for side in range(2):
                        np.testing.assert_array_equal(got[:, 8*side:8*side+2], np.broadcast_to(np.array(want[side], got.dtype), (wide, 2)))
            programs()
            right(1)
            trace = Recording(mesh, programs)
            self.addCleanup(trace.close)
            self.assertEqual(lib.rapid_kernel_places(on) > before, bool(on))        # one for each card of this host
            for _ in range(3):
                trace.run(blocking=True)
                right(1)
        lib.rapid_kernel_places(1)


if __name__ == '__main__':
    unittest.main()
