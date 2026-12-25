"""The rows of a leaf's experts arrive in the packet of the hub (expert_fold.py, kernels/v41_expert_reply_wire.cpp), and no others.

    tools/sim 4 -m unittest tests.test_small_return             # both hosts of 2x2
    bin/rapidtt python -m tests.on_cards tests.test_small_return --cards 2                           # config/active.json: compact, "layout": "1x2"

Down is not here: tests/sim/return_wire.py has it on the host, and every step of the engine on the cards."""
import os
import unittest

import numpy as np

from rapidtt.spec import LAYOUT, MODEL
from rapidtt.v41 import expert_fold, parallel
from tests import v41_small

SIMULATED = os.getenv('RAPIDTT_SIMULATED')
HIDDEN, SLOTS = MODEL.hidden, MODEL.moe.top_k
UNTOUCHED = 0x5a5a5a5a


class Returns(v41_small.Programs):
    """On every rank the packet for a layer of its own, with the shared expert, and that for a layer of the other one."""
    def append(self, group):
        g, p = parallel.cards(group)
        direct = group.edges.direct
        group.parts = []
        for owner in True, False:
            maps, shared = p.empty(self.rows, 16), p.empty(self.rows, HIDDEN) if owner else None
            expert_fold.prepare_return(p, maps, shared)
            packet = expert_fold.local_return(direct, p, g)
            expert_fold.send_return(direct, p, packet, 'links')
            p.ep_tx = None
            direct.wait(g, packet)
            group.parts.append((owner, maps, shared, packet.source.tensor, packet.target.tensor))


def words(rng, *shape):
    return rng.integers(1 << 32, size=shape, dtype='I')


@unittest.skipUnless(LAYOUT.cards == 2 and (SIMULATED == str(LAYOUT.shards) or not SIMULATED and 'RAPIDTT_TTNN' in os.environ and LAYOUT.ranks == 1),
                     f'tools/sim {LAYOUT.shards}, or the two cards of a host')
class Return(unittest.TestCase):
    def test_rows(self):
        rng = np.random.default_rng(25)
        with v41_small.ranks(()) as engines:
            for rows in (6, 1, 8, 16) if SIMULATED else (6, 1, 2, 3, 4, 5, 7, 8, 9, 16):
                steps = Returns(engines, rows)
                try:
                    for turn, live in enumerate((.25, 0, 1, .1, .5)[:2 if SIMULATED and rows != 6 else 5]):
                        want = [self.fill(rng, rows, live, *part) for group in steps.groups for part in group.parts]
                        steps.run()
                        for (packet, there), part in zip(want, [part for group in steps.groups for part in group.parts]):
                            got = v41_small.read(part[-1])
                            with self.subTest(rows=rows, live=live, owner=part[0], turn=turn):
                                np.testing.assert_array_equal(got[0, :16*rows], packet[0, :16*rows])
                                np.testing.assert_array_equal(got[1:], np.where(there[1:, None], packet[1:], UNTOUCHED))
                finally:
                    steps.close()

    def fill(self, rng, rows, live, owner, maps, shared, source, target):
        """New numbers in the buffers of the leaf. Returns the packet, and which of its pages have to come."""
        slots = SLOTS+owner
        here = rng.random((rows, SLOTS)) < live
        index = np.where(rng.random(here.shape) < .5, 0xffffffff, SLOTS*rows).astype('I')
        index[here] = rng.permutation(here.sum())
        table = np.full((rows, 16), 0xffffffff, 'I')
        table[:, :SLOTS] = index
        packet = words(rng, *source.shape)
        v41_small.write(source, packet)                     # its first page and the rows of the shared expert are those of an earlier step
        v41_small.write(maps, table)
        v41_small.write(target, np.full(target.shape, UNTOUCHED, 'I'))
        packet[0, :16*rows] = table.reshape(-1)
        there = np.zeros((rows, slots, 10), bool)
        there[:, :SLOTS] = here[..., None]
        if owner:
            own = words(rng, rows, HIDDEN)
            v41_small.write(shared, own)
            packet[1:].reshape(rows, slots, 10, 512)[:, SLOTS] = own.reshape(rows, 10, 512)
            there[:, SLOTS] = True
        return packet, np.concatenate([[True], there.reshape(-1)])


if __name__ == '__main__':
    unittest.main()
