"""A direct transfer writes into the memory of another card without asking (rapidtt/v41/direct_wire.py). Here is the proof that its place is always free,
that no card waits for ever, and that both hosts mean the same transfers. For every number of rows, and for steps one after the other."""
import unittest
from unittest.mock import patch

from rapidtt.spec import HUB, LAYOUT
from rapidtt.v41 import executor
from rapidtt.v41.direct_wire import ACROSS, BESIDE, KINDS, LANES
from tests.test_v41_parallel import SCANS
from tests.v41_graph import Census, engine
from tests.v41_transfers import Addresses, check, programs


class Steps:
    """The steps of both ranks, built once each."""
    def __init__(self, scan):
        self.engines, self.built, self.graph = [], {}, Addresses().of(Census)
        for rank in range(LAYOUT.ranks):
            e = engine(rank)
            vars(e).update(SCANS[scan])
            self.engines.append(e)

    def get(self, rows, predict):
        if (rows, predict) not in self.built:
            with patch.object(executor, 'Graph', self.graph):
                steps = [executor.Step(e, rows, 8, predict) for e in self.engines]
            queues = {}
            for e, step in zip(self.engines, steps):
                queues.update(programs(e, step.order, step.transfers))
            self.built[rows, predict] = steps, queues
        return self.built[rows, predict]


class DirectOrder(unittest.TestCase):
    def names(self, steps):
        def name(flag):
            shard, kind = flag
            rank, card = divmod(shard, LAYOUT.cards)
            return f'{steps[rank].transfers.name((rank, card), ACROSS if kind < KINDS else BESIDE, kind % KINDS)!r}'
        return name

    def check(self, scan, widths):
        made, last = Steps(scan), None
        for rows in widths:
            for predict in True, False:
                with self.subTest(scan=scan, rows=rows, predict=predict):
                    steps, queues = made.get(rows, predict)
                    for shard in range(LAYOUT.shards if LAYOUT.ranks > 1 else 0):       # what one host sends is what the other one waits for
                        card = divmod(shard, LAYOUT.cards)
                        self.assertEqual(*(list(s.transfers.names.get((card, ACROSS), ())) for s in steps))
                        self.assertEqual(*(s.transfers.sum(card) for s in steps))
                    again = check([queues, queues], self.names(steps))
                    self.assertGreater(again, 100)
                    if last:                        # the flags belong to all steps
                        check([last, queues, last], self.names(steps))
                    last = queues
                    if predict:
                        self.forward(steps, queues)

    def forward(self, steps, queues):
        """A card with a fault tells the next one, up to the hub whose IDs the host reads. So whoever waits before the IDs sends something later."""
        for rank, step in enumerate(steps):
            behind = step.gather.order if step.gather else []           # the logits
            for card in range(LAYOUT.cards):
                shard = LAYOUT.shard(rank, card)
                programs = queues[shard][:len(queues[shard])-sum(q.card == card for q, _ in behind)]
                waits = [i for i, p in enumerate(programs) if p.takes]
                sends = [i for i, p in enumerate(programs) if p.puts]
                if waits and (rank, card) != (LAYOUT.head_rank, HUB):
                    self.assertGreater(sends[-1], waits[-1], f'card {shard} waits last')

    def test_the_place_is_free(self):
        self.check('hub', (6, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 32))

    def test_short(self):
        self.check('short', (6, 1, 8, 16))

    @unittest.skipUnless(LAYOUT.shards == 4, 'fewer cards leave the keys on the hub')
    def test_keys_on_all_cards(self):
        self.check('cards', (6, 1, 4, 8, 16))

    @unittest.skipUnless(LAYOUT.name == '2x1', 'one hub on each host')
    def test_sharing(self):
        """An exchange of misses for every layer and two replies (the map and all individual terms) even if they are empty."""
        from collections import Counter
        from types import SimpleNamespace
        from rapidtt.v41 import expert_jobs, expert_packets
        from tests import test_v41_step_l1 as audit, test_v41_weight_prefetch
        made = Steps('short')
        n = expert_packets.matrix_bytes(expert_packets.TI)
        for rank, e in enumerate(made.engines):
            dev = e.storage.dev
            audit.track(dev.tt)
            dev.helper, dev.panel_cache = 0, True
            dev.fetch = SimpleNamespace(queue=64, arrivals=128, places=[(12,4)])
            dev.expert_set.warm_layers = {(0,i) for i in range(40)}
            dev.expert_set.wire_parts = lambda layer, eid: (n, n, n)
            dev.panel_slots = {i: [(rank+2, 512, 768, 1024)] for i in range(40)}
            dev.offered = {(i, 3) for i in range(40)}
            for i in range(40):
                for expert in range(rank+2, 4):
                    dev.ram[i, expert] = 0, 0
                    dev.plan.bank[i, expert] = (0x1f1, 0, n, 2*n)
        last = None
        for rows in (8, 1, 6, 9, 2, 3, 4, 5, 7, 32):
            for predict in (True,False):
                steps, queues = made.get(rows,predict)
                names = self.names(steps)
                early = []
                for rank, (e, step) in enumerate(zip(made.engines, steps)):
                    card = (rank,HUB)
                    self.assertEqual(*(list(s.transfers.names.get((card,ACROSS),())) for s in steps))
                    for q in step.queues:
                        test_v41_weight_prefetch.Steps().check(q, Counter(), ('short',rank,q.card,rows))
                    if step.early:
                        early.extend(p for ps in programs(e,step.early.order,step.transfers).values() for p in ps)
                self.assertEqual(sorted(x[:2] for p in early for x in p.puts),sorted(x[:2] for p in early for x in p.takes))
                if rows <= 8:
                    counts = Counter(names((c,k)) for ps in queues.values() for p in ps for c,k,_ in p.puts)
                    self.assertEqual([counts[repr(k)] for k in ('misses','reply.map','reply.rows')], [80,40,40])
                    self.assertEqual(counts[repr('v41_expert_guess')], 8 if expert_jobs.GUESSING and rows >= 7 else 0)
                check([queues,queues], names)
                if last:
                    check([last,queues,last], names)
                last = queues
                made.built.clear()

    def test_the_lanes_are_apart(self):
        cores = [xy for way in LANES.values() for xy in way]
        self.assertEqual(len(set(cores)), 8)
        self.assertNotIn((0, 0), cores)
        self.assertTrue(all(11*y+x < 18 for x, y in cores), 'the programs beside them begin at core 18')


if __name__ == '__main__':
    unittest.main()
