"""CPU checks for the proposal-ahead overlay. Run from a merged e16+overlay tree."""
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from rapidtt.link import HELLO, Link
from rapidtt.lookup import graph_greedy
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.reference_model import Sequence
from tests.fake_engine import bare, drafts, sequence
from tests.test_lookup import engine


class OrderTests(unittest.TestCase):
    def run_both(self, rank):
        """The DSpark tail/EOS scenario of test_lookup with a recording drafter."""
        wire, events = BytesIO(), []
        e, s, metrics = engine(rank, micro=8, positions=LONG_CONTEXT), Sequence(), {}
        drafts(e, dspark=True, cold=True)
        e.link = Link(rank, None, BytesIO()) if rank else Link(rank, BytesIO(), BytesIO())
        frames = []
        send = e.link.send
        def transmit(kind, *args):
            if kind == HELLO:
                e.link.dest = BytesIO()
                send(kind, *args)
                e.link.source = BytesIO(e.link.dest.getvalue())
            else:
                frames.append(args)
        e.link.send = transmit
        e.link.tt = Mock()
        proposals = {4: [5, 99, 99, 99, 99], 6: [7, 1, 99, 99, 99]}
        if rank:
            e.draft = SimpleNamespace(
                propose=lambda pos, token: events.append(('propose', pos, token)) or proposals.get(token, [99]*5),
                launch=lambda pos, token, **_: events.append(('launch', pos, token)),
                discard=lambda: events.append(('discard',)))
        else:
            # Rank 0 reads the same pages from its own hub.
            e.draft, e.draft_words = None, Mock()
            e.draft_words.read.side_effect = [np.asarray([proposals.get(t, [99]*5)], '<i4') for t in (4, 6, 8)]
            e.engram = SimpleNamespace(begin_step=lambda hs: None, warm=lambda hs: events.append(('warm', list(hs[0]))))
            e.embedding = lambda token: events.append(('embed', token))
            proposal = e.draft_proposal
            def recorded(pos, token, limit):
                events.append(('propose', pos, token))
                return proposal(pos, token, limit)
            e.draft_proposal = recorded
        stage = e.plans.stage
        def staged(engine, histories, positions, slots):
            events.append(('stage', list(histories[0])))
            return stage(engine, histories, positions, slots)
        e.plans.stage = staged
        e.reserve([s])
        a = LONG_CONTEXT-10
        s.tokens, last = [0]*(a-1) + [3], [4]
        e.plans.transitions[12] = 1
        output = []
        for _, ids, _, _ in graph_greedy(e, [s], last, 10, 5, (), metrics, False):
            output.extend(ids)
        e.retire([s])
        return output, events, e.plans.histories

    def test_the_rows_of_several_people(self):
        """The host with the table reads those of the tokens that are certain while the draft is computed: of texts that still have the proposals of the last step, some of them wrong."""
        read, texts = [], ([1, 2, 3, 4, 5, 90, 91], [6], [7, 8, 9])
        e = bare(SimpleNamespace(rank=0), None)
        e.engram, e.slots = SimpleNamespace(warm=read.append), {sequence(t): 5-i for i, t in enumerate(texts)}
        self.assertFalse(e.draft_multi_ahead([(5, 5, 20), (4, 1, 21), (3, 3, 22)], 2))
        self.assertEqual(read, [[[3, 4, 5, 20], [6, 21], [7, 8, 9, 22]]])

    def test_ahead_precedes_its_own_proposal_only(self):
        for rank in (1, 0):
            output, events, histories = self.run_both(rank)
            self.assertEqual(output, list(range(5, 13))+[1])
            proposals = [ev[1:] for ev in events if ev[0] == 'propose']
            self.assertEqual(len(proposals), 3)
            if rank:
                launches = [ev[1:] for ev in events if ev[0] == 'launch']
                # Every proposal after the cold first one was queued for exactly its seed.
                self.assertEqual(launches, proposals[1:])
                for i, ev in enumerate(events):
                    if ev[0] == 'launch':
                        self.assertEqual(events[i+1], ('propose',)+ev[1:])
                self.assertEqual(events[-1], ('discard',))
            else:
                warms = [i for i, ev in enumerate(events) if ev[0] == 'warm']
                self.assertEqual(len(warms), 2)
                for i in warms:
                    # Warmed row 0 is exactly the next staged row 0, after its proposal.
                    self.assertEqual(events[i-1], ('embed', events[i][1][-1]))
                    self.assertEqual(events[i+1][0], 'propose')
                    after = next(ev for ev in events[i:] if ev[0] == 'stage')
                    self.assertEqual(after[1], events[i][1])


if __name__ == '__main__':
    unittest.main()
