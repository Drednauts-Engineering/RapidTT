"""The experts of a chunk that come from host RAM a layer ahead (rapidtt/v41/chunk_expert_fetch.py), on the cards of one host with the weights of the release:
the engine leaves the same words as when its programs read them from there themselves.

    bin/rapidtt python -m tests.on_cards tests.test_v41_chunk_expert_fetch_cards.Ahead       # or Times, for where the time goes

with compact and "layout": "1x1" in config/active.json."""
from collections import Counter, defaultdict
import itertools
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import ACTIVE, HUB, MODEL
from rapidtt.v41 import chunk_expert_fetch
from tests import v41_measure, texts
from tests.v41_engine import EngineCase, needs_weights, text
from tools.measure.table import table


class Reading(EngineCase):
    OPTIONS = '--kv-pool=1m --kv-slots=4 --batch=4 --chunked-prefill'

    def setUp(self):
        self.assertIsNotNone(self.chunked.chunk.lots, 'nothing comes ahead')

    def read(self, ids, ahead, between=lambda: None):
        """A text in chunks. Returns its sequence, its slot, the logits of its last row, and the seconds of each chunk. between: what the engine does
        for others between two layers."""
        seq, slot = self.begin(len(ids))
        chunks, seconds = self.chunked.plan_chunks(len(ids), 0, least=1), []
        with patch.object(self.chunked.chunk, 'lots', self.chunked.chunk.lots if ahead else None):
            self.chunked.start(ids, chunks)
            for i, (first, fill) in enumerate(chunks):
                self.model.sync_page_table()
                start = time.monotonic()
                for _ in self.chunked.run_chunk(ids, first, fill, slot=slot, following=chunks[i+1:]):
                    between()
                seconds.append(time.monotonic()-start)
                seq.tokens.extend(ids[:-1][first:first+(fill or self.chunked.rows)])         # the chunk may have the last row, too
            self.chunked.finish()
        return seq, slot, self.logits([seq], [ids[-1:]]), seconds


@needs_weights('1x1', '1x2')
class Ahead(Reading):
    def same(self, a, b, rows, what):
        """The logits behind both texts, and all planes of the state."""
        self.assertTrue(np.array_equal(a[2], b[2]), f'{what}: other logits')
        self.assertEqual(self.differences(a[1], [b[1]], rows), {}, what)

    def test_1_same_words(self):
        """Two whole chunks and a large part of one, twice in both ways."""
        ids = text(2*4096+2500, 7)
        kept, took = [], {False: [], True: []}
        for ahead in False, True, False, True:
            kept.append(self.read(ids, ahead))
            took[ahead].append(kept[-1][3])
        for i, other in enumerate(kept[1:]):
            self.same(kept[0], other, len(ids)-1, f'reading {i+1}')
        for ahead, some in took.items():
            self.say('AHEAD' if ahead else 'PLAIN', 'seconds of each chunk:', ' | '.join(' '.join(f'{s:.3f}' for s in one) for one in some))
        self.end(*(seq for seq, *_ in kept))

    def test_2_few_rows(self):
        """Where it begins to pay (chunk_expert_fetch.ENOUGH)."""
        for rows in 256, 512, 1024, 2048, 3072:
            ids, kept, took = text(rows+1, rows), [], {False: [], True: []}
            with patch.object(chunk_expert_fetch, 'ENOUGH', 1):
                for ahead in False, True, False, True:
                    kept.append(self.read(ids, ahead))
                    took[ahead].append(kept[-1][3][0])
            for other in kept[1:]:
                self.same(kept[0], other, rows, f'{rows} rows')
            self.say(f'{rows} rows: {min(took[False]):.3f} s, and ahead {min(took[True]):.3f}')
            self.end(*(seq for seq, *_ in kept))

    def test_3_others_in_between(self):
        """Steps of another sequence between the layers, also in the layers that have lent their homes: both texts come out as alone."""
        ids, said = text(4096+2300, 8), text(161, 9)
        alone = self.read(ids, False)
        other, slot = self.begin(len(said))
        want = [self.logits([other], [said[i:i+4]]) for i in range(0, 160, 4)]
        again, there = self.begin(len(said))
        got, steps, count = [], iter(range(0, 160, 4)), itertools.count()

        def between():
            if next(count) % 2 == 0 and (i := next(steps, None)) is not None:
                got.append(self.logits([again], [said[i:i+4]]))
        both = self.read(ids, True, between)
        self.assertGreater(len(got), 30)
        self.assertTrue(np.array_equal(np.stack(got), np.stack(want[:len(got)])), 'the other sequence says something else')
        self.same(alone, both, len(ids)-1, 'with steps in between')
        self.end(alone[0], both[0], other, again)

    def test_4_given_up(self):
        """Nobody wants a text any more in the middle of a chunk. The next one is read as if there had been none, and the steps have their homes."""
        lost, ids = text(2*4096+1, 10), text(4096+1, 11)
        want = self.read(ids, False)
        seq, slot = self.begin(len(lost))
        chunks = self.chunked.plan_chunks(len(lost), 0)
        self.chunked.start(lost, chunks)
        self.model.sync_page_table()
        chunk = self.chunked.run_chunk(lost, *chunks[0], slot=slot, following=chunks[1:])
        for _ in range(25):
            next(chunk)
        self.model.drain()                              # as BatchDriver._stop_reading
        chunk.close()
        self.chunked.finish()
        lots = self.chunked.chunk.lots
        self.assertFalse(lots.borrowed)
        for layer, cache in lots.caches.items():
            self.assertEqual(cache.cpu().to_numpy()[0, 5], len(self.model.device.panel_slots[layer]))
        got = self.read(ids, True)
        self.same(want, got, 4096, 'behind a text that nobody wanted')
        self.end(seq, want[0], got[0])

    def test_5_way_out(self):
        """In some layers a turn finds that it has too many rows, the first turn or the second one. A quarter of the chunk at a time, they
        read their homes if they have not given them up, and host RAM otherwise. Those behind them find their experts nevertheless."""
        from rapidtt.v41.chunk_experts_few import N, Experts
        ids, table, seen = text(4096+2300, 12), Experts.table, Counter()

        def full(experts, q, said):
            found, layer = table(experts, q, said), experts.rows.layer
            if q.batch == N:
                seen[layer] += 1
                found.bad = found.bad or layer % 3 == 1 and seen[layer] % 2 == 1 or layer % 3 == 2 and seen[layer] % 2 == 0
            return found
        want = self.read(ids, False)
        with patch.object(Experts, 'table', full):
            got = self.read(ids, True)
        self.assertGreater(len(seen), 30)
        self.same(want, got, len(ids)-1, 'with layers that had too many rows')
        self.end(want[0], got[0])


@needs_weights('1x1', '1x2')
class Times(Reading):
    """What each program of the experts of a chunk has to do on the hub in the middle of a real text, and how long it takes. The bands of a program share
    its experts (v41_chunk_expert_lists.cpp): it takes as long as the one with the most to do."""
    WAIT, KINDS, BROUGHT = 'v41_chunk_expert_wait', ('u4, Gate and Up', 'u4, Down'), 0x42524754                  # aside::MARK

    @classmethod
    def setUpClass(cls):
        cls.notes = cls.enterClassContext(v41_measure.Notes())
        super().setUpClass()

    def test_passes(self):
        from rapidtt.v41.chunk_experts_few import N, Experts, _later
        plain, said = Experts.table, v41_measure.show_chunk

        def note(experts, q, words):
            """What the hub says of a pass of the layer: the turn, and whether it is the second one."""
            found, layer = plain(experts, q, words), experts.rows.layer
            for turn, p in enumerate(experts.passes[N]):
                for again, own in enumerate((p.queues[HUB], p.second[HUB][0])):
                    if own is q:
                        if not turn+again:
                            self.passes[layer].clear()
                        self.passes[layer][turn, again], found.jobs_ = found, _later(q, 'scratch.jobs')
            return found

        def show(place, alone, took, cards, *more):
            data = said(place, alone, took, cards, *more)
            self.tell(place.text, self.work(cards[HUB]))
            return data
        for kind in texts.REAL:
            self.passes = defaultdict(dict)
            with patch.object(Experts, 'table', note), patch.object(v41_measure, 'show_chunk', show):
                with v41_measure.Hearing(self.model, self.notes, at=(4096,)):
                    for _ in range(2):                      # nobody listens to the first one
                        self.end(self.read(texts.ids(kind, ACTIVE['model'])[:3*4096+1].tolist(), True)[0])

    def work(self, card):
        """[(layer, turn, pass), the rows of each expert, which of them have come from host RAM, us of Gate and Up, of Down, and of waiting for them]."""
        from rapidtt.v41.chunk_experts_few import _words
        us, out = defaultdict(list), []
        for name, who, layer, time_ in zip(card.names, card.who, card.layers, card.time):
            if who == 'chunk':
                us[layer, name].append(float(time_))
        for layer, passes in sorted(self.passes.items()):
            spent, waited = [us[layer, kind] for kind in self.KINDS], iter(us[layer, self.WAIT])
            if any(len(x) != len(passes) for x in spent):
                self.say(f'layer {layer}: {len(passes)} passes, but {[len(x) for x in spent]} programs')
                continue
            for (turn, again), gate, down in zip(sorted(passes), *spent):
                found = passes[turn, again]
                jobs = _words(found.jobs_)[:found.jobs]
                self.assertEqual(jobs[:, 4].sum(), found.live)
                out.append(((layer, turn, again+1), jobs[:, 4], (jobs[:, 71] > 0) | (jobs[:, 72] == self.BROUGHT), gate, down,
                            0. if again else next(waited, 0.)))
        return out

    def tell(self, kind, work):
        self.say(f'\n### the experts of a chunk of {kind}\n\n'+table(
            ['layer', 'turn', 'pass', 'experts', 'from RAM', 'panels', 'of the largest one', 'Gate and Up, us', 'Down, us', 'waited, us'],
            [[*place, len(rows), int(far.sum()), int((rows+31 >> 5).sum()), int(rows.max(initial=0)+31 >> 5), *(f'{x:.0f}' for x in us)]
             for place, rows, far, *us in work]))
        self.say('Gate and Up {:.1f} ms, Down {:.1f}, waiting {:.1f}'.format(*(sum(x)/1e3 for x in list(zip(*work))[3:])))


if __name__ == '__main__':
    unittest.main()
