"""Who has which place in the L1 of a core: every card, steps of 1, 6, 7 and 8 rows, and the programs of the draft model. CPU only.

Descriptors, kernels, cores and sizes of circular buffers come from the functions that the engine uses, with every scan of the index and
with the scales of the norms on card 0 as l1_gammas.install puts them there. On each core the buffers are stacked in the order of the
descriptors, as TT-Metal does it from the bottom of L1. No two descriptors may use the same number on a core.

The buffers of a program end at 1,133,248 B on card 0 and at 1,199,680 B on card 1 at most, and with everything that stays in L1 the sum is
below the 1,460,288 B that TT-Metal can give (1,572,864 B less 112,576 B for the system). l1_gammas.install checks the places on the cards
again, and so does TT-Metal for every program that is captured."""
import collections
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from rapidtt.v41 import l1_gammas, weight_stream, expert_products, l1_slab, fpu_products
from tests.test_v41_step_transfers import engine, w

BANK = 1536*1024
SYSTEM = 112576
ALLOCATABLE = BANK - SYSTEM                     # 1,460,288
CAP = (1133248, 1199680)                        # Blueprint 3 transient CB caps, c0 / c1
SOCKETS = (51840, 17664)                        # fabric sockets / edges, reserved on every worker (hardware log)
MODES = tuple(w.MODES)


def persistent(rank, card):
    """What stays in the L1 of each core of a card: every buffer that can be there, and on both cards if it is not said that one has it."""
    inv = {'sockets': SOCKETS[card],
           'ep.box (weight_stream.allocate_expert_mailbox)': weight_stream.MAILBOX_WORDS*4,
           'ep.mid (expert_products.allocate_mid)': expert_products.MID_SHARD,
           'tp4.l1 (parallel._slab)': 48*4096,
           'fpu.scratch': 2096*4,
           'vector.mailbox': 16*4,
           'slab.l1': l1_slab.STRIDE,
           'ngram14.cast': 512,
           'heads.sync': 64,
           'u2a.cast (chunk_matrix.mailbox)': 320*4}
    if rank == 1:
        inv['draft_graph.box (draft_graph.reserve_l1)'] = weight_stream.MAILBOX_WORDS*4
    size = l1_gammas.layout(rank, card)[1]
    if size:
        inv['gammas.bank'] = size
    return inv


def ranges(rects):
    workers = set()
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 <= x1 < 11 and 0 <= y0 <= y1 < 10
        add = {y*11+x for x in range(x0, x1+1) for y in range(y0, y1+1)}
        assert not workers & add
        workers |= add
    return frozenset(workers)


def track(tt):
    tt.CoreCoord = lambda x, y: NS(x=x, y=y)
    tt.CoreRange = lambda a, z: (a.x, a.y, z.x, z.y)
    tt.CoreRangeSet = ranges
    tt.CBFormatDescriptor = lambda i, d, p, *a: (i, p)
    tt.CBDescriptor = lambda size, cores, formats: (int(size), cores, tuple(formats))


@lru_cache(None)
def stack(cbs):
    """Per-worker end of the CB arena (bytes above the system area). Fails on an aliased ID across descriptors."""
    end = [0]*110
    ids = collections.defaultdict(set)
    for size, workers, formats in cbs:
        assert workers and formats and size > 0 and size % 16 == 0, (size, formats)
        for i, pitch in formats:
            assert 0 <= i < 64 and pitch > 0 and size % pitch == 0, (i, pitch, size)
            assert not ids[i] & workers, ('CB id aliased across descriptors', i)
            ids[i].update(workers)
        top = max(end[k] for k in workers)
        for k in workers:
            end[k] = top+size
    return tuple(end)


def label(desc):
    return Path(desc.kernels[0].kernel_source).stem


def hot_engine(rank, mode):
    e = engine(rank, mode)
    d = e.storage.dev
    track(d.tt)
    if getattr(e, 'draft', None) is not None:
        try:
            track(e.draft.storage.dev.tt)
        except AttributeError:
            pass
    if not all(getattr(d.expert_set, 'mid', (0, 0))):
        d.expert_set.mid = [0x100000, 0x100000]
    # as l1_gammas.install does it
    slots, size = l1_gammas.layout(rank, 0)
    gs = e.storage.fixed[0]
    gs['gammas.bank'] = NS(buffer_address=lambda: 0x140000)
    gs['gammas.codes'] = {k: s.code(0x140000) for k, s in slots.items()}
    return e


class Audit(unittest.TestCase):
    peaks = collections.defaultdict(int)
    where = {}

    def record(self, rank, card, desc, kind):
        cbs = tuple(desc.cbs)
        if not cbs:
            return
        self.assertIsInstance(cbs[0], tuple)
        peak = max(stack(cbs))
        key = (rank, card)
        if peak > Audit.peaks[key]:
            Audit.peaks[key] = peak
            Audit.where[key] = (kind, label(desc))
        self.assertLessEqual(peak, CAP[card], (rank, card, kind, label(desc)))
        self.assertLessEqual(peak + sum(persistent(rank, card).values()), ALLOCATABLE, (rank, card, kind, label(desc)))

    def test_persistent_inventory(self):
        for rank in (0, 1):
            for card in (0, 1):
                inv = persistent(rank, card)
                total = sum(inv.values())
                self.assertLessEqual(total + CAP[card], ALLOCATABLE, (rank, card, inv))
        self.assertEqual(l1_gammas.layout(0, 0)[1], 16384)
        self.assertEqual(l1_gammas.layout(1, 0)[1], 16384)
        self.assertEqual(l1_gammas.layout(0, 1)[1], 0)
        self.assertEqual(expert_products.MID_SHARD, 20*1024)

    def test_decode_every_width(self):
        seen = collections.Counter()
        for mode in MODES:
            for rank in (0, 1):
                e = hot_engine(rank, mode)
                for b in (1, 6, 7, 8):
                    s = w.v.build_step(e, b, True)
                    try:
                        for q in s.queues:
                            card = getattr(q, 'card', None)
                            self.assertIn(card, (0, 1))
                            kind = 'target' if q in (s.groups[0].g, s.groups[0].peer) else 'draft/aux'
                            for fn, _, desc in q.ops:
                                if fn is not q.tt.generic_op:
                                    continue
                                self.record(rank, card, desc, kind)
                                seen[label(desc), b if kind == 'target' else 'aux'] += 1
                    finally:
                        s.close()
        self.assertTrue(all(seen['v41_expert_shared_io', rows] for rows in (1, 6, 8)))
        self.assertTrue(any(k[0] == 'v41_expert_products_io' for k in seen))


if __name__ == '__main__':
    unittest.main()
