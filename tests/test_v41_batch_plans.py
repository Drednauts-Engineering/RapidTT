"""Which recorded steps a server keeps (rapidtt.v41.batch_plans), with cards that have only an allocator."""
import socket
import threading
from types import SimpleNamespace as NS
import unittest

from rapidtt.link import Link
from rapidtt.v41 import batch_plans, kv_plan
from tests.fake_engine import Fake
from tests.v41_graph import PacketPlan, engine

MIB, SHORT = batch_plans.MIB, 'tp4.2048'


class Pool:
    """A pool of a card, for one bank: a buffer goes into the first hole from below that is large enough, as TT-Metal does it."""
    def __init__(self, size):
        self.size, self.used = size, {}

    def holes(self):
        ends = [0, *(at+size for at, size in sorted(self.used.items()))]
        return [(a, b) for a, b in zip(ends, [*sorted(self.used), self.size]) if a < b]

    def take(self, size):
        at = next(a for a, b in self.holes() if b-a >= size)
        self.used[at] = size
        return at

    def view(self):
        blocks = sorted([(at, size, 'yes') for at, size in self.used.items()] + [(a, b-a, 'no') for a, b in self.holes()])
        return NS(num_banks=8, total_bytes_per_bank=self.size, total_bytes_allocated_per_bank=sum(self.used.values()),
                  largest_contiguous_bytes_free_per_bank=max((b-a for a, b in self.holes()), default=0),
                  block_table=[dict(address=str(at), size=str(size), allocated=used) for at, size, used in blocks])


class Cards:
    """The runtime of a rank with two cards. room: MiB of DRAM on each beside the 256 that stay free."""
    BufferType = NS(TRACE='trace', DRAM='dram')

    def __init__(self, room=(400, 400)):
        self.cards = [0, 1]
        self.pools = {(card, kind): Pool(size) for card, left in enumerate(room) for kind, size in (
            ('trace', 256*MIB), ('dram', left*MIB+sum(batch_plans.KEEP[1])))}
        self.tt = self

    def get_memory_view(self, card, kind):
        return self.pools[card, kind].view()

    def synchronize_device(self, card):
        pass


class Plan:
    """A recorded step: 7 MiB of traces a card, and on the first card most of the DRAM."""
    def __init__(self, cards, dram):
        self.batch, self.commands, self.own = 8, NS(segments=[1]), []
        for card, pieces in enumerate((dram, [1*MIB, 2*MIB])):
            self.own += [(p := cards.pools[card, 'dram'], p.take(size)) for size in pieces]
            self.own += [(p := cards.pools[card, 'trace'], p.take(size)) for size in (2*MIB, 5*MIB)]

    def close(self):
        for pool, at in self.own:
            del pool.used[at]


def near(rows):
    """The buffers of a step near the beginning of the texts: 20 MiB."""
    return [1*MIB, 4*MIB, 2*MIB]*2+[MIB//2]*12


def far(rows):
    """Beyond: 40 MiB."""
    return near(rows)+[3*MIB, 1*MIB]*5


class Tests(unittest.TestCase):
    def cache(self, room=(400, 400)):
        self.cards = Cards(room)
        self.storage = NS(dev=self.cards, pages=[{}, {}], fixed=[{}, {}], shared=[{}, {}])
        self.engine = Fake()
        return batch_plans.BatchPlanCache(self.storage)

    def step(self, cache, key, engine=None, build=None):
        """As Executor.run: the plan of a shape, and at first what it takes."""
        new = key not in cache.plans
        plan = cache.get(engine or self.engine, key, build or (lambda *_: Plan(self.cards, (near if SHORT in key else far)(key[0]))))
        if new:
            cache.settle()
        return plan

    def test_a_shape_costs_the_buffers_that_it_has(self):
        cache = self.cache()
        self.step(cache, (1, True, SHORT))
        self.assertEqual(cache.costs, {})                   # with the first one the engine may have taken buffers of its own
        self.step(cache, (6, True))
        self.assertEqual(cache.costs, {(6, True): [[2*MIB, 5*MIB], far(6), [2*MIB, 5*MIB], [1*MIB, 2*MIB]]})

    def test_what_the_engine_keeps_belongs_to_no_shape(self):
        """The first step with a new index makes planes that stay when its plan goes. Counted, they once made every later build look too
        large for the room, and it cost all other plans."""
        cache = self.cache()

        def build(*_):
            self.cards.pools[0, 'dram'].take(100*MIB)
            self.storage.pages[0]['attn.global.20'] = NS(shape=(100 << 8, 1024), buffer_page_size=lambda: 4096)
            return Plan(self.cards, far(6))
        self.step(cache, (1, True, SHORT))
        self.step(cache, (6, True), build=build)
        self.assertEqual(cache.costs[6, True][1], far(6))

    def test_plans_that_went_leave_room_in_many_places(self):
        """As in a measured load: shapes for short texts, then for long ones. After plans have gone the largest hole is no larger, for
        what stays lies between them. Then every new shape cost all other plans."""
        cache = self.cache(room=(230, 400))
        shapes = [(rows, True, SHORT) for rows in range(1, 11)]
        for key in shapes:
            self.step(cache, key)
            self.cards.pools[0, 'dram'].take(MIB//4)        # something else that stays
        self.assertEqual(len(cache.plans), 10)
        dropped, largest = [], []
        for rows in range(4, 9):
            before = sum(cache.drops.values())
            self.step(cache, (rows, True))
            dropped.append(sum(cache.drops.values())-before)
            largest.append(self.cards.pools[0, 'dram'].view().largest_contiguous_bytes_free_per_bank//MIB)
        self.assertEqual(dropped, [0, 3, 2, 2, 2])          # 20 MiB each make room for 40. The first was expected to be smaller
        self.assertEqual(list(cache.drops), shapes[:9])     # the oldest first
        self.assertEqual(len(set(largest)), 1)

    def test_the_one_that_was_not_used_for_the_longest_time_goes(self):
        cache = self.cache(room=(90, 400))
        a, b, c = ((rows, True) for rows in (5, 6, 7))
        for key in (a, b, a):
            self.step(cache, key)
        self.step(cache, c)
        self.assertEqual(list(cache.plans), [a, c])

    def test_with_room_for_all_a_shape_is_recorded_once(self):
        cache = self.cache(room=(900, 400))
        shapes = [(rows, True, *index) for index in ((SHORT,), ()) for rows in range(1, 11)]
        for _ in range(3):
            for key in shapes:
                self.step(cache, key)
        self.assertEqual((set(cache.builds.values()), dict(cache.drops)), ({1}, {}))

    def test_a_new_shape_is_expected_to_be_like_a_known_one(self):
        cache = self.cache()
        for key in ((1, True, SHORT), (6, True, SHORT), (6, True), (8, True)):
            self.step(cache, key, build=lambda *_, key=key: Plan(self.cards, [key[0]*MIB+len(key)]))
        first = lambda key: cache._cost(key)[1]
        self.assertEqual(first((5, True, SHORT)), [6*MIB+3])
        self.assertEqual(first((7, True)), [8*MIB+2])       # the next with more rows, ...
        self.assertEqual(first((8, True, SHORT)), [6*MIB+3])        # ... or that with the most

    def test_the_first_plan_can_go_like_the_others(self):
        """Its buffers are known when it has gone."""
        cache = self.cache(room=(50, 400))
        for key in ((6, True), (7, True), (6, True)):
            self.step(cache, key)
        self.assertEqual((list(cache.plans), dict(cache.drops)), ([(6, True)], {(6, True): 1, (7, True): 1}))
        self.assertEqual(sorted(cache.costs[6, True][1]), sorted(far(6)))

    def test_both_ranks_drop_the_same(self):
        """Rank 0 has room, rank 1 has not."""
        a, b = socket.socketpair()
        links = [Link(rank, s.makefile('rb'), s.makefile('wb')) for rank, s in enumerate((a, b))]
        for s in (a, b):
            s.settimeout(5)
            self.addCleanup(s.close)
        kept = {}

        def rank(link, room):
            cards = Cards((room, 400))
            cache = batch_plans.BatchPlanCache(NS(dev=cards, pages=[{}, {}], fixed=[{}, {}], shared=[{}, {}]))
            for rows in (5, 6, 7, 5):
                if (rows, True) not in cache.plans:
                    cache.get(Fake(link=link), (rows, True), lambda *_: Plan(cards, far(rows)))
                    cache.settle()
            kept[link.rank] = list(cache.plans), dict(cache.drops)
        other = threading.Thread(target=rank, args=(links[1], 90))
        other.start()
        rank(links[0], 900)
        other.join(5)
        self.assertEqual(kept[0], kept[1])
        self.assertEqual(kept[0][1], {(5, True): 1, (6, True): 1})

    def warm(self, room, **options):
        """warm_buckets() of a server for eight. (the cache, the rows of drafts and of moved rows that were recorded)"""
        cache, others = self.cache(room), []
        old = kv_plan.SLOTS, kv_plan.SLOT_CONTEXT
        kv_plan.SLOTS, kv_plan.SLOT_CONTEXT = 8, 131072
        self.addCleanup(lambda: (setattr(kv_plan, 'SLOTS', old[0]), setattr(kv_plan, 'SLOT_CONTEXT', old[1])))
        engine = self.engine = Fake(short_limit=2048, draft_block=5, tree=True, warm_relocation=lambda: others.append('moved'),
                                    draft_multi=lambda entries, depth: others.append((len(entries), depth)) or [[0]*depth]*len(entries))
        engine.run = lambda seqs, chunks, predict, group=0, short=None: self.step(
            cache, engine.step_key(sum(map(len, chunks)), predict, len(seqs), group, bool(short)))
        cache.warm_buckets(engine, max_batch=8, **options)
        return cache, others

    USUAL = [(1, True), (6, True, 'solo'), (8, True, 'grp', 4), (8, True), (7, True), (6, True), (5, True)]

    def test_a_server_starts_with_the_usual_shapes(self):
        cache, others = self.warm((1000, 400))
        near = lambda key: (*key[:2], SHORT, *key[2:])
        self.assertEqual(set(cache.plans), {*self.USUAL, *map(near, self.USUAL), (8, False, SHORT)})
        self.assertEqual(others, [(2, 4), (3, 2), (4, 2), (5, 1), (6, 1), 'moved'])     # drafts: for two to six people, who all have the same steps
        self.assertEqual((cache.builds, cache.drops), ({}, {}))     # the counters begin with the requests

    def test_what_does_not_fit_at_the_start_is_left_out(self):
        cache, _ = self.warm((290, 400))
        kept = [key for key in cache.plans if SHORT not in key]
        self.assertEqual(kept, self.USUAL[:3])                      # those that come first in LONG_MULTI
        self.assertGreaterEqual(self.cards.pools[0, 'dram'].view().largest_contiguous_bytes_free_per_bank, sum(batch_plans.KEEP[1]))

    def test_a_list_warms_these_shapes_and_nothing_else(self):
        """The server names two, before the chunked prefill takes its room. The others follow."""
        cache, others = self.warm((1000, 400), buckets=((1, True), (6, True)))
        self.assertEqual(list(cache.plans), [(1, True, SHORT), (6, True, SHORT, 'solo')])
        self.assertEqual(others, [])
        cache.warm_buckets(self.engine, max_batch=8)
        self.assertEqual(len(cache.plans), 15)


class SharedPlanes(unittest.TestCase):
    def test_the_scores_of_all_steps_lie_in_one_buffer(self):
        """For as many rows as a step can have. The two groups of a large step take turns on a card, so they get their own."""
        storage, planes = engine(1).storage, []
        for rows, alone in ((6, True), (1, True), (8, True), (8, False)):
            g = PacketPlan(storage, 0, rows, [])
            g.shares = alone
            planes.append(g.temp('attn.scores', rows*4, 2048))
            self.assertIs(g.temp('attn.scores', rows*4, 2048), planes[-1])
        whole = storage.shared[0]['attn.scores']
        self.assertEqual((whole.shape, storage.shared[1]), ((32, 2048), {}))
        self.assertEqual([t.shape for t in planes], [(24, 2048), (4, 2048), (32, 2048), (32, 2048)])
        self.assertEqual([t.buffer_address() == whole.buffer_address() for t in planes], [True, True, True, False])


if __name__ == '__main__':
    unittest.main()
