"""The routed experts of the draft model: which card has them, and the data movers of the kernels around them on the host."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from rapidtt.kernel_files import KERNELS
from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import draft_experts
from rapidtt.v41.draft_experts import EXPERTS, LEAF_EXPERTS, REMOTE, TOP, owned

NONE = 0xffffffff
HIDDEN, STREAMS = MODEL.hidden, MODEL.hc.streams


class Mover:
    """One data mover of a kernel with v41_graph.hpp, compiled for the host (tests/sim/graph_io.cpp)."""
    def __init__(self, folder, name, side=0, **defines):
        api = Path(folder)/'api/dataflow/dataflow_api.h'
        api.parent.mkdir(parents=True, exist_ok=True)
        api.touch()
        lib = Path(folder)/f'{name}_{side}_{"_".join(map(str, defines.values()))}.so'
        subprocess.run(['c++', '-std=c++20', '-O1', '-shared', '-fPIC', '-I', folder, '-I', KERNELS, f'-DKERNEL="{name}.cpp"',
                        f'-DGRAPH_SIDE={side}', *(f'-D{k}={v}' for k, v in defines.items()),
                        Path(__file__).parent/'sim/graph_io.cpp', '-o', lib], check=True)
        self.run = ctypes.CDLL(str(lib)).run

    def __call__(self, *tensors, pages, tasks=1, first=0, stride=1):
        """The tensors [pages, words] change in place, and so do pages, those of the circular buffer."""
        assert all(t.flags.c_contiguous and t.ndim == 2 for t in (*tensors, pages))
        table = np.array([(t.ctypes.data, len(t), 4*t.shape[1]) for t in tensors], np.uint64)
        args = np.array([first, stride, tasks, *(64*(i+1) for i in range(len(tensors)))], np.uint32)
        error = self.run(table.ctypes.data_as(ctypes.c_void_p), args.ctypes.data_as(ctypes.c_void_p), len(args),
                         pages.ctypes.data_as(ctypes.c_void_p), 4*pages.shape[1], len(pages))
        assert not error, f'error {error}'


def routing(rng, rows, experts):
    """The packets of expert_router for the rows: the IDs of the experts in ascending order, their weights, and whether it failed."""
    routes = np.zeros((rows, 32), np.uint32)
    for r in routes:
        r[:TOP] = np.sort(rng.choice(experts, TOP, replace=False))
        r[TOP:2*TOP] = rng.uniform(.1, 1, TOP).astype('f').view('I')
    routes[:, 2*TOP] = rng.random(rows) < .1
    return routes


def expected(routes, bank):
    """(jobs, inverse map) of a card, from the routes of all rows."""
    rows = len(routes)
    jobs, inverse, slot = [], np.full((rows, 16), NONE, np.uint32), 0
    live = routes[:, 2*TOP] == 0
    for e in np.unique(routes[live, :TOP]):
        users = [int(r) for r in range(rows) if live[r] and e in routes[r, :TOP]]
        remote = bank[e, 3] == REMOTE
        for i, r in enumerate(users):
            inverse[r, list(routes[r, :TOP]).index(e)] = slot + i + remote*rows*TOP
        if not remote:
            job = np.zeros(80, np.uint32)
            job[:5] = *bank[e, :3], slot, len(users)
            for r in users:
                job[5+r] = routes[r, TOP+list(routes[r, :TOP]).index(e)]
            job[13:16] = sum(1 << r for r in users), slot, len(users)       # the native EP: which rows, and its window
            job[37:37+len(users)] = users
            job[69:71] = bank[e, 3] & 255, bank[e, 3] >> 8
            job[74:77] = 64*3, 64*4, 64*5                                   # the addresses of x, the middle and y
            jobs.append(job)
        slot += len(users)
    jobs = np.array(jobs or [np.zeros(80, np.uint32)])
    jobs[0, 77] = 0 if not jobs[0, 4] else len(jobs)
    if jobs[0, 4]:
        jobs[0, 13] = np.bitwise_or.reduce(jobs[:, 13])                     # of the first job: the rows of all
    return jobs, inverse


class OwnerTest(unittest.TestCase):
    def test_every_expert_is_on_one_card(self):
        self.assertEqual(LEAF_EXPERTS, 0 if LAYOUT.cards == 1 else 56)
        self.assertEqual([len(owned(card)) for card in (HUB, LEAF)], [EXPERTS-LEAF_EXPERTS, LEAF_EXPERTS])
        self.assertEqual(owned(LEAF, EXPERTS//2), [*range(1, EXPERTS, 2)])
        for n in (0, 1, 43, 56, 64, EXPERTS-1):
            leaf = owned(LEAF, n)
            self.assertEqual(sorted(leaf+owned(HUB, n)), [*range(EXPERTS)])
            gaps = np.diff([-1, *leaf, EXPERTS])
            self.assertLessEqual(gaps.max(), -(-EXPERTS//n)+1 if n else EXPERTS+1)      # spread over the IDs
        for n in (-1, EXPERTS):
            with self.assertRaises(ValueError):
                owned(LEAF, n)


@unittest.skipUnless(shutil.which('c++'), 'needs a C++ compiler')
class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = cls.enterClassContext(tempfile.TemporaryDirectory())

    def test_jobs(self):
        """All cards give every slot the same number, and each has jobs for its own experts only: all of them without a leaf."""
        rng = np.random.default_rng(1214)
        formats = np.array([2 | 2 << 8, 4 | 2 << 8])
        for rows in range(2, 9):
            slots = rows*TOP
            run = Mover(self.folder, 'v41_draft_expert_jobs', DRAFT_ROWS=rows, DRAFT_BANK=draft_experts.BANK, DRAFT_SPLIT=slots)
            for trial in range(40):
                routes = routing(rng, rows, rng.choice([3, 8, EXPERTS]))
                if not trial:
                    routes[:, 2*TOP] = 1                                    # no row has a route
                for card, leaf in ((HUB, 0), (HUB, rng.integers(1, EXPERTS)), (LEAF, rng.integers(1, EXPERTS))):
                    bank = np.zeros((EXPERTS, draft_experts.BANK), np.uint32)
                    bank[:, 3] = REMOTE
                    for e in owned(card, leaf):
                        bank[e] = *(4096*(3*e+i+1) for i in range(3)), rng.choice(formats)
                    jobs, inverse = np.full((slots, 80), 0xabababab, np.uint32), np.zeros((rows, 16), np.uint32)
                    words = 16 + draft_experts.BANK*EXPERTS + rows*(32+16) + slots*80
                    run(routes, bank.reshape(1, -1), *(np.zeros((1, 16), np.uint32) for _ in range(3)), jobs, inverse,
                        pages=np.zeros((0, words), np.uint32))
                    want, where = expected(routes, bank)
                    np.testing.assert_array_equal(jobs[:len(want)], want)
                    self.assertTrue((jobs[len(want):] == 0xabababab).all())
                    np.testing.assert_array_equal(inverse, where)

    def fold(self, mode, tensors, compute, rows, columns, **defines):
        """Both data movers of v41_draft_fold with the tiles that compute(tile words) makes of the reader's."""
        reader, writer = (Mover(self.folder, 'v41_draft_fold_io', side, DRAFT_FOLD=mode, DRAFT_COLS=columns, **defines)
                          for side in (0, 1))
        tasks, workers = rows*HIDDEN//columns, 3
        for first in range(workers):
            n = len(range(first, tasks, workers))
            tiles = np.zeros((n, 512 if mode == 'Embed' else 1024), np.uint32)
            reader(*tensors, pages=tiles, tasks=tasks, first=first, stride=workers)
            writer(*tensors, pages=np.ascontiguousarray([compute(t) for t in tiles]), tasks=tasks, first=first, stride=workers)

    def test_embed(self):
        """The first row is the last token's, the others the noise token's, in all residual streams."""
        rows = MODEL.draft.block
        table = np.random.default_rng(1).integers(0, 1 << 16, (2, HIDDEN), np.uint16)
        h, gates = np.zeros((rows, STREAMS*HIDDEN), np.uint32), np.zeros((rows, 32), np.uint32)
        self.fold('Embed', [np.zeros((1, 16), np.uint32), table.view(np.uint32), h, gates],
                  lambda tile: tile.view(np.uint16).astype(np.uint32) << 16, rows, 1024)
        np.testing.assert_array_equal(h, np.tile(table[[0]+[1]*(rows-1)].astype(np.uint32) << 16, STREAMS))
        np.testing.assert_array_equal(gates.view('f'), np.eye(1, 32).repeat(rows, 0))

    def test_mean(self):
        rows = 3
        h = np.random.default_rng(2).standard_normal((rows, STREAMS*HIDDEN), 'f')
        mean = np.zeros((rows, HIDDEN), np.uint16)

        def compute(tile):
            out = np.zeros(1024, np.uint32)
            out.view(np.uint16)[:128] = tile.view('f')[:STREAMS*128].reshape(STREAMS, 128).sum(0).view(np.uint32) >> 16
            return out
        self.fold('Mean', [h.view(np.uint32), mean.view(np.uint32)], compute, rows, 128)
        np.testing.assert_array_equal(mean, h.reshape(rows, STREAMS, HIDDEN).sum(1).view(np.uint32) >> 16)

    def test_experts(self):
        """Three routed experts in the order of their IDs, from this card or the other, then the shared one."""
        rng, rows = np.random.default_rng(3), MODEL.draft.block
        slots = rows*TOP

        def compute(tile):
            a, b, c, common = tile.view('f')[:4*128].reshape(4, 128)
            out = np.zeros(1024, 'f')
            out[:128] = a+b+c+common if tile[4*128] else np.nan
            return out.view(np.uint32)
        for trial in range(12):
            routed = (rng.standard_normal((2*slots, HIDDEN))*rng.choice([1e-3, 1, 1e3], (2*slots, 1))).astype('f')
            common, y = rng.standard_normal((rows, HIDDEN), 'f'), np.zeros((rows, HIDDEN), 'f')
            places = np.full((rows, 16), NONE, np.uint32)
            places[:, :TOP] = rng.permutation(slots).reshape(rows, TOP) + slots*rng.integers(0, 2, (rows, TOP))
            if trial % 4 == 3:
                places[2, :TOP] = NONE                      # the row had no valid route
                places[4, 1] = 2*slots                      # no card has this slot
            with np.errstate(invalid='ignore'):
                want = np.array([routed[p[0]]+routed[p[1]]+routed[p[2]]+common[r] if (p[:TOP] < 2*slots).all() else [np.nan]*HIDDEN
                                 for r, p in enumerate(places)], 'f')
            unread = np.ones(2*slots, bool)
            unread[places[places < 2*slots]] = False
            routed[unread] = np.nan
            self.fold('Experts', [places, *(t.view(np.uint32) for t in (routed[:slots], common, y)),
                                  routed[slots:].view(np.uint32).reshape(-1, 512)], compute, rows, 128, DRAFT_SPLIT=slots)
            np.testing.assert_array_equal(y, want)


if __name__ == '__main__':
    unittest.main()
