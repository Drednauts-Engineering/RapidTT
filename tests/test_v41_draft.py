"""The host's side of the draft model: what it writes, launches and reads, and what a failure does (tests/v41_draft.py)."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import draft, kv_plan
from rapidtt.v41.card_weights import Resident
from rapidtt.v41.draft import COPY, NOISE, RING, TOKEN, WIDTH
from rapidtt.v41.executor import Executor, controls
from tests import v41_graph, v41_draft, test_v41_weight_stream
from tests.test_lookup import Peer

ALL, NONE = 0, 0xffffffff       # rows that the leaf copies, where the controls do not name them


class StartTests(unittest.TestCase):
    def setUp(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        self.owner = owner = Resident.__new__(Resident)
        owner.tt, owner.cards, owner.store, owner.ram, owner.pinned, owner.chunked = tt, [card, card], Mock(), {}, {}, False
        owner.boards = v41_graph.fabric(tt, owner.cards)['boards']
        tt.empty.side_effect = lambda shape, **kwargs: NS(buffer_page_size=lambda: 4*shape[1])

    def test_the_embedding_is_in_memory_of_its_own(self):
        bf16 = np.random.default_rng(0).integers(1 << 16, size=(3, 5120), dtype='<u2')
        self.owner.store.read.return_value = memoryview(bf16).cast('B')
        with patch('rapidtt.v41.draft.VOCAB', len(bf16)):
            words = draft._embedding(self.owner.store)
        self.assertEqual(words.shape, (3, 2560))
        np.testing.assert_array_equal(words.view('<u2'), bf16)
        self.assertFalse(np.shares_memory(words, bf16))         # not the file: a proposal must not wait for the disk

    def parts(self):
        """The link of an executor on these cards, and the class of its draft."""
        link = Peer(1, None, None)
        link.tt, link.device, link.drained = self.owner.tt, self.owner.cards[0], Mock()
        for name in ('Edges', 'l1_gammas.install'):
            self.enterContext(patch('rapidtt.v41.executor.'+name))
        self.enterContext(patch('rapidtt.v41.executor.coverage', return_value=None))
        return link, self.enterContext(patch('rapidtt.v41.draft.Draft'))

    @unittest.skipIf(LAYOUT.ranks == 1, 'there is no other rank')
    def test_the_other_rank_hears_whether_the_draft_is_loaded(self):
        link, made = self.parts()
        e = Executor(self.owner.store, link, self.owner, draft=True)
        self.assertTrue(e.dspark)
        # The mailbox of chunk_matrix is there before any step is built.
        self.assertTrue(all('links.cast' in weights for weights in e.storage.fixed))
        made.assert_called_once_with(self.owner, e.edges, shared=True)
        self.assertIs(e.draft, made.return_value)
        self.assertEqual(link.recv(0, 43, 1, 32)[0], 1)
        link.tt.distributed_context_barrier.assert_called_once_with()
        made.side_effect = ValueError('bad shard')
        with self.assertRaisesRegex(ValueError, 'bad shard'):
            Executor(self.owner.store, link, self.owner, draft=True)
        self.assertEqual(link.recv(0, 43, 1, 32)[0], 0)
        link.drained.assert_called_once_with()

    @unittest.skipIf(LAYOUT.ranks == 1, 'there is no other rank')
    def test_the_encoder_of_images_belongs_to_the_chunked_prefill(self):
        """It is there before the draft and before any step. Both hosts wait for each other when they have it."""
        link, draft_model = self.parts()
        encoder = self.enterContext(patch('rapidtt.vision.on_leaf'))
        e = Executor(self.owner.store, link, self.owner, draft=True)
        self.assertEqual((e.image_tokens, e.images), (0, None))
        encoder.assert_not_called()
        self.owner.chunked = True
        order = Mock()
        for name, part in ('encoder', encoder), ('meet', link.tt.distributed_context_barrier), ('draft', draft_model):
            part.reset_mock()
            order.attach_mock(part, name)
        e = Executor(self.owner.store, link, self.owner, draft=True)
        self.assertEqual(order.mock_calls, [call.encoder(self.owner.store, self.owner), call.meet(),
                                            call.draft(self.owner, e.edges, shared=True), call.meet(), call.draft().words.send(link)])
        self.assertEqual(e.image_tokens, MODEL.vision.tokens)
        e.close()
        encoder.return_value.close.assert_called_once_with()
        draft_model.side_effect = ValueError('bad shard')
        with self.assertRaisesRegex(ValueError, 'bad shard'):
            Executor(self.owner.store, link, self.owner, draft=True)
        self.assertEqual(encoder.return_value.close.call_count, 2)


class Cards:
    """A draft whose graphs answer 100*token, 100*token+1, ... from what was written last."""
    def __init__(self, case, lends=False):
        self.d = d = v41_draft.build(case, lends)
        self.tt, self.names = d.dev.tt, {id(d.table): 'rows', **{id(q.ctrl): 'controls' for q in d.graphs}}
        self.tt.log.clear()
        self.words, write = {}, self.tt.copy_host_to_device_tensor

        def keep(host, tensor):
            self.words[id(tensor)] = host.words.copy()
            write(host, tensor)
        self.tt.copy_host_to_device_tensor = keep

        def page():
            ids = np.zeros(d.output.shape, np.uint32)
            ids[0, :WIDTH] = 100*self.written(d.graphs[HUB].ctrl)[0, TOKEN] + np.arange(WIDTH, dtype=np.uint32)
            return ids
        d.output.cpu = lambda blocking=True: self.tt.log.append(('read',)) or NS(to_numpy=page)
        build = d._graphs

        def graphs(k, depth):
            new, st = (k, depth) not in d.multi, build(k, depth)
            if new:
                def page():
                    ids = np.zeros((k, 16), np.uint32)
                    ids[:, :depth] = 100*self.written(st.tokens[HUB])[:, :1] + np.arange(depth, dtype=np.uint32)
                    return ids
                st.output.cpu = lambda blocking=True: self.tt.log.append(('read',)) or NS(to_numpy=page)
            return st
        d._graphs = graphs

    def written(self, tensor):
        return self.words[id(tensor)]

    def calls(self):
        """The log since the last call of this, without the programs of a first run."""
        log, self.tt.log[:] = [e for e in self.tt.log if e[0] not in ('program', 'send', 'receive')], []
        return [(self.names.get(id(e[1]), '?'), e[1].card) if e[0] == 'write' else e[:2] for e in log]


CARDS = (HUB, LEAF)[:LAYOUT.cards]
START = [('rows', HUB), *(('controls', card) for card in CARDS)]        # what a launch for one sequence writes
REPLAY = [('rows', HUB), *(e for card in CARDS for e in (('controls', card), ('trace', card)))]         # ... and runs. All cards wait for the hub.
PARTS = 2 if LAYOUT.ranks > 1 else 1    # With another host the layers behind the first one can wait until somebody asks for the proposals.
REST = [('trace', card) for card in reversed(CARDS)]*(PARTS-1)
RECORD = [e for card in reversed(CARDS) for e in (('capture', card), ('captured', card))*PARTS]


class LaunchTests(unittest.TestCase):
    def test_the_first_run_goes_program_by_program_and_records(self):
        cards = Cards(self)
        d = cards.d
        d.launch(7, 3)                                  # there is nothing to run ahead yet
        self.assertEqual((cards.tt.log, d.pending), ([], None))
        self.assertEqual(d.propose(7, 3)[:WIDTH].tolist(), [300, 301, 302, 303, 304])
        ran = [e[1] for e in cards.tt.log if e[0] in ('program', 'send', 'receive')]
        order = [q.card for q, _ in d.order]
        self.assertEqual(ran, order + [q.card for q in reversed(d.graphs) for _ in q.ops])
        self.assertEqual(cards.calls(), [*START, ('read',), *RECORD])
        self.assertEqual(d.propose(8, 4)[:WIDTH].tolist(), [400, 401, 402, 403, 404])
        self.assertEqual(cards.calls(), [*REPLAY, *REST, ('read',)])
        self.assertEqual((d.calls, len(d.latency)), (2, 1))

    def test_what_a_launch_writes(self):
        for lends in (False, True):         # whether TT-NN lets the host write into its tensors
            with self.subTest(lends=lends):
                cards = Cards(self, lends)
                d = cards.d
                self.assertEqual(d.host_rows.shared, lends)
                for pos, token in ((7, 3), (kv_plan.LONG_CONTEXT-2, 223)):
                    d.propose(pos, token)
                    rows, words = cards.written(d.table), cards.written(d.graphs[HUB].ctrl)
                    np.testing.assert_array_equal(rows, d.embedding[[token, NOISE]])
                    for q in d.graphs:
                        np.testing.assert_array_equal(words, cards.written(q.ctrl))
                    self.assertEqual(words[0, TOKEN], token)
                    want = controls(range(pos, pos+WIDTH), [0]*WIDTH, kv_plan.LONG_CONTEXT+WIDTH)
                    self.assertFalse(want[:, TOKEN:].any())         # room for the token and for the rows to copy
                    np.testing.assert_array_equal(words[:, :TOKEN], want[:, :TOKEN])

    def test_only_a_launch_for_the_same_token_is_read(self):
        cards = Cards(self)
        d = cards.d
        d.propose(6, 1)
        cards.calls()
        for begin, now, then in (True, REPLAY, REST), (False, [*REPLAY, *REST], []):
            d.launch(7, 3, begin=begin)
            self.assertEqual((cards.calls(), d.pending), (now, (0, 7, 3)))
            self.assertEqual(d.propose(7, 3)[0], 300)
            self.assertEqual(cards.calls(), [*then, ('read',)])
            for what, forget in (('another token', lambda: None), ('discarded', d.discard), ('new rows', lambda: d.mark_ring_dirty([9]))):
                with self.subTest(what, begin=begin):
                    d.launch(9, 5, begin=begin)
                    forget()
                    token = 6 if what == 'another token' else 5
                    self.assertEqual(d.propose(9, token)[0], 100*token)
                    self.assertEqual(cards.calls(), [*now, *REPLAY, *REST, ('read',)])
        for pos, token in ((0, 3), (kv_plan.LONG_CONTEXT, 3), (7, MODEL.vocab)):
            d.launch(pos, token)
            self.assertIsNone(d.pending)
            with self.assertRaisesRegex(ValueError, 'no draft after token'):
                d.propose(pos, token)
        self.assertEqual(cards.calls(), [])

    def test_a_failure_waits_for_the_proposal_and_the_windows_are_copied_again(self):
        cards = Cards(self)
        d, tt = cards.d, cards.tt
        d.propose(6, 1)
        d.mark_ring_dirty([6])
        with patch.object(tt, 'execute_trace', side_effect=RuntimeError('no card')):
            d.launch(7, 3)
        with self.assertRaisesRegex(RuntimeError, 'no card'):
            d.propose(7, 3)
        self.assertEqual(d.propose(7, 3)[0], 300)
        self.assertEqual(cards.written(d.graphs[HUB].ctrl)[0, COPY], ALL)
        d.output.cpu = lambda blocking=True: NS(to_numpy=lambda: np.full(d.output.shape, NONE, np.uint32))
        with self.assertRaisesRegex(FloatingPointError, 'invalid draft predictions'):
            d.propose(8, 3)

    def test_close_releases_all_cards(self):
        cards = Cards(self)
        cards.d.propose(6, 1)
        cards.calls()
        cards.d.close()
        self.assertEqual(cards.calls(), [('release', card) for card in CARDS for _ in range(PARTS)])
        self.assertFalse(cards.d.order or any(q.ops for q in cards.d.graphs))


@unittest.skipIf(LAYOUT.cards == 1, 'both halves of the heads read the same windows')
class WindowTests(unittest.TestCase):
    """Which rows of the windows the leaf copies from the hub before it reads them."""
    def setUp(self):
        kv_plan.configure(8, 131072)
        self.addCleanup(kv_plan.configure, 1)
        self.cards = Cards(self)
        self.d = self.cards.d

    def copied(self, slot, pos=20, token=5):
        self.d.propose(pos, token, slot)
        words = self.cards.written(self.d.graphs[HUB].ctrl)
        self.assertEqual(words[:, 1].tolist(), [slot]*WIDTH)
        self.assertEqual(words[0, COPY+15], slot*RING)
        n = int(words[0, COPY])
        return n if n in (ALL, NONE) else words[0, COPY+1:COPY+1+n].tolist()

    def test_rows_of_a_slot(self):
        d = self.d
        d.mark_ring_dirty([1])                              # nothing was copied yet, so everything will be
        self.assertEqual(self.copied(3), ALL)
        self.assertEqual(self.copied(3), NONE)
        d.mark_ring_dirty([10, 11, RING+12], slot=3)
        self.assertEqual(self.copied(5), ALL)               # another slot has rows of its own
        self.assertEqual(self.copied(3), [10, 11, 12])
        d.mark_ring_dirty(range(12), slot=5)
        self.assertEqual(self.copied(5), list(range(12)))
        d.mark_ring_dirty(range(13), slot=5)
        self.assertEqual(self.copied(5), ALL)               # more than the controls can name
        d.mark_ring_dirty(None, slot=5)
        self.assertEqual((self.copied(5), self.copied(3)), (ALL, NONE))
        d.invalidate_ring()
        self.assertEqual((self.copied(5), self.copied(3)), (ALL, ALL))
        with self.assertRaises(ValueError):
            d.propose(20, 5, slot=8)

    def test_a_launch_that_nobody_reads_has_copied_nothing(self):
        """If only its first layer has run."""
        d = self.d
        self.assertEqual((self.copied(3), self.copied(3)), (ALL, NONE))
        for begin, rows in (True, [10, 11]), (False, [11]):
            d.mark_ring_dirty([10], slot=3)
            d.launch(20, 5, slot=3, begin=begin)
            d.mark_ring_dirty([11], slot=3)
            self.assertEqual((self.copied(3, 21), self.copied(3, 21)), (rows, NONE))

    def test_the_graphs_for_several_sequences_share_the_copy(self):
        d = self.d
        self.assertEqual(self.copied(1), ALL)
        d.mark_ring_dirty([7], slot=1)
        d.propose_multi([(1, 20, 5), (2, 30, 6)], 3)
        hub, leaf = (self.cards.written(q.ctrl) for q in d.multi[2, 3].graphs)
        np.testing.assert_array_equal(hub, leaf)
        copies = hub[:, COPY:COPY+16]                       # the first row of each sequence says it
        self.assertEqual([copies[row, [0, 1, 15]].tolist() for row in (0, 3)], [[1, 7, RING], [ALL, 0, 2*RING]])
        self.assertFalse(copies[[1, 2, 4, 5]].any())
        self.assertEqual((self.copied(1), self.copied(2)), (NONE, NONE))


class SeveralTests(unittest.TestCase):
    def setUp(self):
        kv_plan.configure(8, 131072)
        self.addCleanup(kv_plan.configure, 1)
        self.cards = Cards(self)
        self.d = self.cards.d

    def test_every_number_of_sequences_and_proposals(self):
        """At most eight rows. The answers are in the order of the sequences."""
        d = self.d
        for k in range(2, 9):
            for depth in range(1, WIDTH+1):
                with self.subTest(sequences=k, depth=depth):
                    seeds = [(slot % 8, 10+slot, 40+slot) for slot in range(k)][::-1]
                    if k*depth > 8:
                        with self.assertRaisesRegex(ValueError, f'no draft of {depth} tokens'):
                            d.propose_multi(seeds, depth)
                        continue
                    pages = d.propose_multi(seeds, depth)
                    self.assertEqual((pages.shape, pages[:, :depth].tolist()), ((k, 16), [[100*token+i for i in range(depth)] for _, _, token in seeds]))

    def test_what_a_launch_writes(self):
        d, seeds = self.d, [(4, 20, 5), (1, 30, 6)]
        d.propose_multi(seeds, 3)
        st = d.multi[2, 3]
        embed = self.cards.written(st.embed).view(np.uint16)
        self.assertFalse(embed[:, ::2].any())               # BF16 values as FP32
        np.testing.assert_array_equal(embed[:, 1::2], d.embedding[[5, NOISE, NOISE, 6, NOISE, NOISE]].view(np.uint16))
        words = self.cards.written(st.graphs[HUB].ctrl)
        for q in st.graphs:
            np.testing.assert_array_equal(words, self.cards.written(q.ctrl))
        self.assertEqual(words[:, :2].tolist(), [[20, 4], [21, 4], [22, 4], [30, 1], [31, 1], [32, 1]])
        for tokens in st.tokens:
            self.assertEqual(self.cards.written(tokens)[:, 0].tolist(), [5, 6])

    def test_ahead(self):
        d, tt, seeds = self.d, self.cards.tt, [(0, 20, 5), (1, 30, 6)]
        self.assertFalse(d.propose_multi_ahead(seeds, 2))                   # not recorded yet
        d.propose_multi(seeds, 2)
        d.propose(9, 3, 2)
        reads = lambda: sum(e == ('read',) for e in tt.log)
        traces = lambda: sum(e[0] == 'trace' for e in tt.log)
        for begin, now in (True, 1), (False, PARTS):
            tt.log.clear()
            self.assertTrue(d.propose_multi_ahead(seeds, 2, begin=begin))
            self.assertEqual((reads(), traces()), (0, now*len(CARDS)))
            self.assertEqual(d.propose_multi(seeds, 2)[:, :2].tolist(), [[500, 501], [600, 601]])
            self.assertEqual((reads(), traces()), (1, PARTS*len(CARDS)))    # the launch from before
        # Nobody wants these any more: they are read all the same, before the host's tensors are written again.
        for other in (lambda: d.propose_multi(seeds[::-1], 2), lambda: d.propose(9, 3, 2), lambda: d.mark_ring_dirty([1], slot=1)):
            self.assertTrue(d.propose_multi_ahead(seeds, 2))
            tt.log.clear()
            other()
            self.assertEqual(tt.log[0], ('read',))
            self.assertIsNone(d.pending_multi)
        for bad in ([(0, 20, 5)], [(0, 20, 5), (0, 30, 6)], [(0, 0, 5), (1, 30, 6)], [(0, 20, 5), (8, 30, 6)]):
            self.assertFalse(d.propose_multi_ahead(bad, 2))
            with self.assertRaisesRegex(ValueError, 'no draft of 2 tokens'):
                d.propose_multi(bad, 2)

    def test_confirmed(self):
        """Once both hosts are certain that somebody asks for a draft all of it goes, and the vocabulary behind it. Then nothing is left for the proposal but to read it."""
        d, tt, seeds = self.d, self.cards.tt, [(0, 20, 5), (1, 30, 6)]
        d.propose_multi(seeds, 2)
        d.propose(9, 3, 2)
        d.confirm()                                     # there is none
        launches = ((2, 2), lambda: d.propose_multi_ahead(seeds, 2, begin=True), lambda: d.propose_multi(seeds, 2)[:, :2].tolist(), [[500, 501], [600, 601]]), \
            ((1, WIDTH), lambda: d.launch(9, 3, 2, begin=True), lambda: d.propose(9, 3, 2)[0], 300)
        for recorded in True, False:
            d.words = NS(recorded=lambda *shape: recorded, submit=lambda *shape: tt.log.append(('words', shape)), close=lambda: None)
            for shape, launch, read, want in launches:
                with self.subTest(shape=shape, recorded=recorded):
                    tt.log.clear()
                    launch()
                    d.confirm()
                    self.assertEqual([e[0] for e in tt.log if e[0] in ('trace', 'words')], ['trace']*PARTS*len(CARDS)+['words']*recorded)
                    tt.log.clear()
                    self.assertEqual(read(), want)
                    self.assertEqual(tt.log, [('words', shape if shape != (1, WIDTH) else ()), ('read',)][recorded:])
        d.words.recorded = lambda *shape: True
        for shape, launch, read, _ in launches:         # the other host waits for it
            launch()
            d.confirm()
            with self.assertRaisesRegex(RuntimeError, 'certain'):
                d.propose(11, 4) if shape == (1, WIDTH) else d.propose_multi(seeds[::-1], 2)
            d.spoken, d.pending = False, None

    def test_a_failure_waits_for_the_next_proposal(self):
        d, seeds = self.d, [(0, 20, 5), (1, 30, 6)]
        d.propose_multi(seeds, 2)
        with patch.object(self.cards.tt, 'execute_trace', side_effect=RuntimeError('no card')):
            self.assertFalse(d.propose_multi_ahead(seeds, 2))
        with self.assertRaisesRegex(RuntimeError, 'no card'):
            d.propose_multi(seeds, 2)
        self.assertEqual(d.propose_multi(seeds, 2)[1, :2].tolist(), [600, 601])
        self.assertEqual(d.changed, {} if LAYOUT.cards == 1 else {0: set(), 1: set()})


if __name__ == '__main__':
    unittest.main()
