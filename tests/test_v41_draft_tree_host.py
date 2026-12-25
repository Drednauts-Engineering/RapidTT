"""Drafted trees on the host, near the end of an answer and of the context, and the programs that move an accepted leaf (draft_tree_commit.py).
CPU only."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from rapidtt import lookup
from rapidtt.v41 import draft_head, executor, draft_tree_commit, draft_tree as T
from tests.fake_engine import Fake, sequence


def _oracle(path):
    h = hashlib.blake2b(repr(tuple(path)).encode(), digest_size=8).digest()
    return 2 + (int.from_bytes(h, 'little') % 198)


class _ToyTreeModel(Fake):
    def __init__(self, seed, model, *, eos_at=None, eos_draft_at=None):
        super().__init__(draft_block=5, tree=True)
        self.rng = np.random.default_rng(seed)
        self.model = model
        self.eos_at = eos_at                # true oracle emits EOS when len(path) == eos_at
        self.eos_draft_at = eos_draft_at    # draft proposes EOS when len(path) == eos_draft_at
        self.relocated, self.chunks, self.aheads = [], [], []

    def _pred(self, path):
        if self.eos_at is not None and len(path) == self.eos_at:
            return T.EOS
        return _oracle(path)

    def reserve(self, seqs):
        pass

    def draft_ahead(self, pos, history, slot=None):
        self.aheads.append((pos, list(history)))

    def draft_tree(self, pos, token, limit, slot=0):
        path = list(self.seq.tokens) + [token]
        props, runners, margins = [], [], []
        for _ in range(5):
            if self.eos_draft_at is not None and len(path) == self.eos_draft_at:
                t = T.EOS
                alt = _oracle(path)
                if alt == T.EOS:
                    alt = 42
            else:
                true = self._pred(path)
                good = self.rng.random() < 0.65
                t = true if good else int(self.rng.integers(2, 200))
                alt = true if (not good and self.rng.random() < 0.5) else int(self.rng.integers(2, 200))
                if alt == t:
                    alt = 2 + (alt + 1) % 198
            props.append(t)
            runners.append(alt)
            margins.append(float(self.rng.exponential(1.2)))
            path.append(t)
        comb = T.build(self.model, pos, props, runners, margins, allow_eos=True)
        return props, comb

    def run(self, seqs, chunks, predict, full=False, tree=None):
        seq, chunk = seqs[0], chunks[0]
        assert T.EOS not in chunk, f'EOS staged into verifier chunk: {chunk}'
        self.chunks.append((len(chunk), tree is not None))
        start = len(seq.tokens)
        seq.tokens.extend(chunk)
        committed = seq.tokens[:start]
        paths = []
        for r in range(len(chunk)):
            if tree is None:
                paths.append(committed + chunk[:r + 1])
            else:
                d = tree.depth(r)
                leaf = next((t for row, dd, t in tree.leaves if row == r), None)
                paths.append(committed + [chunk[0]] + (list(tree.chain[:d - 1]) + [leaf] if leaf is not None
                                                       else list(chunk[1:r + 1])))
        self.last_ids = [self._pred(p) for p in paths]
        if full:
            logits = np.zeros((len(chunk), 4), np.float64)
            for r, p in enumerate(paths):
                h = hashlib.blake2b(repr(tuple(p)).encode(), digest_size=8).digest()
                logits[r] = [len(p), int.from_bytes(h, 'little') % 1000003, r, 0]
            return logits

    def relocate(self, s, l, slot=0):
        self.relocated.append((s, l))


class Ends(unittest.TestCase):
    def _model(self):
        return T.settings().model

    def test_a_tree_may_have_the_end_of_the_text(self):
        m = self._model()
        c_def = T.build(m, 3000, [5, 6, 7, 8, 1], [9, 10, 11, 12, 13], [0.1] * 5)
        self.assertFalse(c_def.is_tree)
        c_eos = T.build(m, 3000, [5, 6, 1, 8, 9], [9, 10, 11, 12, 13], [0.1] * 5, allow_eos=True)
        self.assertLessEqual(c_eos.k, 2)
        self.assertNotIn(T.EOS, c_eos.tokens)
        c_eos.check()
        self.assertEqual(T.Comb.from_words(c_eos.words()), c_eos)
        # The end of the text comes first: no tree.
        c0 = T.build(m, 3000, [1, 6, 7, 8, 9], [9, 10, 11, 12, 13], [0.1] * 5, allow_eos=True)
        self.assertFalse(c0.is_tree)

    def test_the_last_tokens_are_drafted_too(self):
        m = self._model()
        for count in (2, 3, 4, 5, 17, 23):
            for seed in range(4):
                fake = _ToyTreeModel(seed, m)
                prompt = [5 + seed, 7, 9]
                seq = sequence(prompt[:-1])
                fake.seq = seq
                out = list(lookup.graph_greedy(fake, [seq], [prompt[-1]], count, 5, (), None, False))
                ref, path = [], list(prompt)
                for _ in range(count):
                    ref.append(_oracle(path))
                    path.append(ref[-1])
                self.assertEqual([t[0] for _, t, _, _ in out], ref)
                self.assertEqual(seq.tokens, list(prompt) + ref[:-1])
                # Every logit row matches exact path hash.
                for i, (_, _, logits, _) in enumerate(out):
                    p = list(prompt) + ref[:i]
                    h = hashlib.blake2b(repr(tuple(p)).encode(), digest_size=8).digest()
                    self.assertEqual(logits[0, 0], len(p))
                    self.assertEqual(logits[0, 1], int.from_bytes(h, 'little') % 1000003)
                # From two tokens on, every block has six rows, so that no other plan is built.
                self.assertEqual(fake.chunks[0][0], 6)
                self.assertTrue(all(w in (1, 6) for w, _ in fake.chunks))

    def test_end_of_text_in_the_draft(self):
        m = self._model()
        # The text ends as the third and as the fourth token of the first block, which has six rows; as the first one, which takes one row;
        # and the draft says that it ends at the third token, but it goes on.
        for eos_len, draft_len, expect_b6_eos in ((6, 6, True), (7, 7, True), (3, 3, False), (20, 6, True)):
            fake = _ToyTreeModel(7, m, eos_at=eos_len, eos_draft_at=draft_len)
            prompt = [10, 11, 12]
            seq = sequence(prompt[:-1])
            fake.seq = seq
            out = list(lookup.graph_greedy(fake, [seq], [prompt[-1]], 30, 5, (), None, False))
            ref, path = [], list(prompt)
            for _ in range(30):
                t = fake._pred(path)
                ref.append(t)
                if t == T.EOS:
                    break
                path.append(t)
            self.assertEqual([t[0] for _, t, _, _ in out], ref)
            self.assertEqual(seq.tokens, list(prompt) + ref[:-1])
            if expect_b6_eos:
                self.assertEqual(fake.chunks[0][0], 6)
            else:
                self.assertEqual(fake.chunks[0][0], 1)

    def test_end_of_the_context(self):
        m = self._model()
        fake = _ToyTreeModel(1, m)
        fake.slot_positions = 10
        seq = sequence([2, 3, 4, 5, 6, 7])  # start=6, start+6=12 > 10
        fake.seq = seq
        out = list(lookup.graph_greedy(fake, [seq], [8], 3, 5, (), None, True))
        self.assertEqual(len(out), 3)
        self.assertTrue(all(w == 1 for w, _ in fake.chunks))

    def test_the_first_request(self):
        m = self._model()
        # Two tokens, before the draft model has run: one row at a time. Later a block of six rows.
        fake = _ToyTreeModel(3, m)
        fake.draft_cold = True
        seq = sequence([2, 3])
        fake.seq = seq
        out = list(lookup.graph_greedy(fake, [seq], [4], 2, 5, (), None, False))
        self.assertEqual([w for w, _ in fake.chunks], [1, 1])
        fake2 = _ToyTreeModel(3, m)
        fake2.draft_cold = False
        seq2 = sequence([2, 3])
        fake2.seq = seq2
        out2 = list(lookup.graph_greedy(fake2, [seq2], [4], 2, 5, (), None, False))
        self.assertEqual([t[0] for _, t, _, _ in out2], [t[0] for _, t, _, _ in out])
        self.assertEqual(fake2.chunks[0][0], 6)
        # The first request, whose second token ends the text: one row at a time, although the draft model has run then.
        class ColdFlipModel(_ToyTreeModel):
            def draft_tree(self, pos, token, limit, slot=0):
                self.draft_cold = False
                return super().draft_tree(pos, token, limit)
        fake3 = ColdFlipModel(7, m, eos_at=4, eos_draft_at=4)
        fake3.draft_cold = True
        seq3 = sequence([10, 11])
        fake3.seq = seq3
        out3 = list(lookup.graph_greedy(fake3, [seq3], [12], 32, 5, (), None, False))
        self.assertEqual(len(out3), 2)
        self.assertEqual(out3[-1][1][0], T.EOS)
        self.assertEqual([w for w, _ in fake3.chunks], [1, 1])


class Relocation(unittest.TestCase):
    def test_one_trace_for_each_card(self):
        ops_run, traces_begun, traces_exec, traces_rel, syncs = [], [], [], [], []

        class Buf:
            def __init__(self, addr, page):
                self._a, self._p = addr, page
            def buffer_address(self): return self._a
            def buffer_page_size(self): return self._p

        class FakeG:
            def __init__(self, storage, card, batch, order):
                self.card, self.device, self.tt, self.ops = card, f'dev{card}', tt, []
                self.ctrl = f'ctrl{card}'
            def empty(self, r, c): return f'desc{self.card}_{r}_{len(self.ops)}'
            def op(self, name, tensors, args=(), **kw):
                self.ops.append((lambda d, p: ops_run.append((self.card, name)), tensors, name))
            def close(self): pass

        next_tid = [100]
        def begin_cap(dev):
            tid = next_tid[0]; next_tid[0] += 1
            traces_begun.append((dev, tid))
            return tid

        tt = SimpleNamespace(
            copy_host_to_device_tensor=lambda h, t: None,
            synchronize_device=lambda dev: syncs.append(dev),
            begin_trace_capture=begin_cap,
            end_trace_capture=lambda dev, tid: None,
            execute_trace=lambda dev, tid, blocking=False: traces_exec.append((dev, tid)),
            release_trace=lambda dev, tid: traces_rel.append((dev, tid)),
        )
        # On rank 1 odd and even positions move the same planes: two traces in all.
        p0 = {'attn.window.20': Buf(0x1000, 2048), 'attn.global.20': Buf(0x2000, 384),
              'attn.keys.20': Buf(0x3000, 512), 'attn.tiles.20': Buf(0x4000, 1088)}
        p1 = {'attn.window.20': Buf(0x5000, 2048), 'attn.global.20': Buf(0x6000, 384)}
        dp0 = {'draft.kv.0': Buf(0x7000, 2048)}
        storage = SimpleNamespace(pages=[p0, p1])
        dstorage = SimpleNamespace(pages=[dp0, {}])

        def keytiles(g, k, pk, cfg):
            g.ops.append((lambda d, p: ops_run.append((g.card, 'v41_index_keys')), [k, pk], 'tiles'))

        with mock.patch.object(draft_tree_commit, 'Graph', FakeG), \
                mock.patch('rapidtt.v41.weight_stream.host_u32', lambda _tt, data: data), \
                mock.patch('rapidtt.v41.index_keys.append', keytiles):
            rel = draft_tree_commit.Relocator(storage, dstorage)
            rel.warm()
            self.assertEqual(len(rel.card_traces), 2)   # odd and even share them
            rel.warm()
            self.assertEqual(len(rel.card_traces), 2)
            ops_before = len(ops_run)
            rel(4005, 4003)                             # odd
            rel(4006, 4004)                             # even: the same trace
            self.assertEqual(len(ops_run), ops_before)
            self.assertEqual(len(traces_exec), 4)
            rel.close()
            self.assertEqual(len(traces_rel), 2)
            self.assertEqual(len(rel.card_traces), 0)


class Kernels(unittest.TestCase):
    def test_waits_of_the_draft_model(self):
        kdir = Path(draft_head.__file__).resolve().parents[1] / 'kernels'
        wire_src = (kdir / 'v41_draft_wire.cpp').read_text()
        self.assertIn('send_payload_flush_blocking_from_address', wire_src)
        self.assertNotIn('send_payload_flush_non_blocking_from_address', wire_src)
        comp_src = (kdir / 'v41_draft_markov_compute.cpp').read_text()
        self.assertNotIn('u2d_math_release_other_bank', comp_src)
        self.assertNotIn('semaphore_read', comp_src)
        io_src = (kdir / 'v41_draft_markov_io.cpp').read_text()
        self.assertIn('noc_async_write_barrier()', io_src)


if __name__ == '__main__':
    unittest.main()
