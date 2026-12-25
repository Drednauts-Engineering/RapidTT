"""The references of Qwen4 agree with themselves, whether rows come together, in parts or beside other sequences, and whether the
weights come from memory or from a set. The sparse attention in the form of Mistral 5 is that of tests/reference/mistral5.py.
tests/check_qwen4_model.py compares the whole model with the official code."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn import lookup
from rapidtt.ops import backend
from rapidtt.spec import CONFIG
from rapidtt.spec.precision import load
from tests import qwen4_reference as parts
from tests.reference.qwen4 import Model, Rounded, Sequence, Set, last_tokens, toy, write_set
from tests.reference.qwen4_answers import acceptance, beside, run

try:
    import safetensors                                  # noqa: F401
    import torch
except ImportError:
    torch = None



class Toy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.weights = toy()
        cls.model = Model(cls.weights, cls.spec)
        rng = np.random.default_rng(1)
        cls.ids = [np.where(rng.random(n) < .03, cls.spec.eos, rng.integers(0, cls.spec.vocab, n)) for n in (300, 90)]
        cls.streams = cls.model([Sequence(cls.model) for _ in cls.ids], cls.ids)

    def near(self, got, want, limit=1e-4):
        self.assertLess(np.abs(got-want).max(), limit*np.abs(want).max())

    def test_parts(self):
        """The rows of a sequence are the same alone and beside others, together and in parts."""
        for ids, want in zip(self.ids, np.split(self.streams, [300])):
            self.near(self.model([Sequence(self.model)], [ids]), want)
        apart, fed, want = [Sequence(self.model) for _ in self.ids], [0, 0], np.split(self.streams, [300])
        for chunk in (1, 60), (2, 1), (270, 0), (27, 29):
            some = [i for i in (0, 1) if chunk[i]]
            got = self.model([apart[i] for i in some], [self.ids[i][fed[i]:fed[i]+chunk[i]] for i in some])
            self.near(got, np.concatenate([want[i][fed[i]:fed[i]+chunk[i]] for i in some]))
            fed = [a+n for a, n in zip(fed, chunk)]
        self.assertEqual(fed, [300, 90])

    def test_processes(self):
        """What several processes give for some texts each is in the order of the texts."""
        texts = [self.ids[1][:20], self.ids[0], self.ids[1], self.ids[0][:50]]
        self.near(beside(self.model, texts), run(self.model, texts))

    def test_sizes(self):
        """Nothing dies out or explodes, so that an error in any part shows in the logits."""
        seen = {}
        model = Model(self.weights, self.spec, lambda name, value: seen.__setitem__(name, value))
        logits = model.logits(model.read(model([Sequence(model)], self.ids[:1])))
        for name in (f'layers.{l}.{part}' for l in range(4) for part in ('mixer_x', 'mixer_y', 'moe_x', 'moe_y')):
            self.assertTrue(.3 < np.sqrt(np.square(seen[name]).mean()) < 1.5, name)
        self.assertGreater(len(np.unique(logits.argmax(1))), 200)

    def test_a_set(self):
        try:
            backend()
        except OSError:
            self.skipTest('librapidtt.so')
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        formats = load(CONFIG/'precision/qwen4-35b-a3b/standard.json', None)
        write_set(folder, self.weights, formats)
        got = [model([Sequence(model)], self.ids[1:]) for model in (Model(Set(folder, folder), self.spec),
                                                                    Model(Rounded(self.weights, formats), self.spec))]
        np.testing.assert_array_equal(*got)
        off = np.linalg.norm(got[0]-self.streams[300:])/np.linalg.norm(self.streams[300:])
        self.assertTrue(.01 < off < .3, off)

    def test_draft(self):
        """proposals() for all rows at once are what a sequence gets that goes there and then feeds the draft layer with its own results.
        Behind 256 rows the index chooses what the draft layer sees."""
        model, texts = self.model, [self.ids[0], self.ids[1]]
        got = np.split(model.proposals(texts, self.streams, 3), [299])
        for ids, streams, mine in zip(texts, np.split(self.streams, [300]), got):
            self.assertEqual(mine.shape, (len(ids)-1, 3))
            for row in (0, 5, 88, 270, 298):
                if row < len(ids)-1:
                    one, want = Sequence(model), []
                    h = model.draft([one], [ids[1:row+2]], streams[:row+1])[-1:]
                    for _ in range(3):
                        want.append(int(model.logits(model.read(h, 'draft.read')).argmax()))
                        h = model.draft([one], [want[-1:]], h)
                    self.assertEqual(mine[row].tolist(), want)

    def test_last_tokens(self):
        """No n-gram reaches over the end of a text, 9 here, but it can end with one."""
        self.assertEqual(last_tokens(np.array([5, 6, 9, 9, 7, 9, 8, 1, 2]), np.array([3, 4]), 9).tolist(),
                         [[5, 4, 3], [6, 5, 4], [9, 6, 5], [9, 9, 9], [7, 9, 9], [9, 7, 9], [8, 9, 9], [1, 8, 9], [2, 1, 8]])
        self.assertEqual(last_tokens(np.array([5, 6]), np.array([9, 9]), 9).tolist(), [[5, 9, 9], [6, 5, 9]])


class Drafts(unittest.TestCase):
    def test_acceptance(self):
        """The model would say 1 2 3 4 5 6 behind the first six tokens. The text goes on otherwise at its fourth token."""
        tokens, choices = np.array([0, 1, 2, 9, 4, 5, 6]), np.array([1, 2, 3, 4, 5, 6, 7])
        proposals = np.array([[2, 3, 4],        # both right, but the text has 9 instead of 3: the third is not checked
                              [3, 4, 5],        # the same after one
                              [4, 5, 0],        # behind the 9: the third is wrong
                              [0, 6, 7],        # wrong at once, so the others do not count
                              [6, 7, 8],        # right to the end of the text, one has nothing to compare with
                              [7, 8, 9]])
        self.assertEqual(acceptance(proposals, tokens, choices).tolist(), [[6, 3, 1], [5, 3, 0]])


@unittest.skipIf(torch is None, 'PyTorch')
class Mistral(unittest.TestCase):
    def test_sparse_attention(self):
        """One KV head, a key of the index for every position, weights for its heads, LayerNorm. Nothing turns, no norm, no gate."""
        from tests.reference import mistral5
        folder, rows = Path(self.enterContext(tempfile.TemporaryDirectory())), 150
        mistral5.write_toy(folder, mistral5.toy_params(json.loads((CONFIG/'models/mistral-5-nano.json').read_text())))
        model = mistral5.Model(mistral5.Release(folder), rounded=False)
        c, at = model.c, next(b.at for b in model.c.blocks if b.mixer == '*')+'attention.'
        x, wanted = torch.randn(rows, c.dim, generator=torch.Generator().manual_seed(1)), []
        with torch.no_grad():
            want = model.attend(at, x, [slice(0, rows)], [mistral5.Past(c)], False, wanted).numpy()

        def matrix(*names):
            return np.concatenate([model.w(at+name+'.weight').numpy() for name in names]).T

        def norm(name):
            return np.stack([model.w(f'{at}indexer.{name}.{part}').numpy() for part in ('weight', 'bias')])
        w = dict(q=matrix('wq'), kv=matrix('wk', 'wv'), out=matrix('wo'), iq=matrix('indexer.wq_b'), ik=matrix('indexer.wk'),
                 share=matrix('indexer.weights_proj'), iq_norm=norm('q_input_norm'), ik_norm=norm('k_norm'))
        s = lookup.Shape(hidden=c.dim, heads=c.heads, kv=1, dim=c.head, index_heads=c.index_heads, index_dim=c.index_dim,
                         index_norm='layer', share=True, budget=c.top, eps=c.index_eps)
        self.assertLess(s.budget, rows-32)              # so many rows have to choose
        # Positions with no head above zero all score 0. Where that decides who is last, PyTorch takes any of them.
        last = {row: np.sort(score.numpy())[::-1][s.budget-1:s.budget+1] for row, _, score in wanted}
        clear = np.array([row not in last or last[row][0] > last[row][1] for row in range(rows)])
        self.assertGreater(clear[s.budget:].sum(), 64)
        for dtype in 'f', 'd':
            state, got, chosen = parts.fresh_lookup(s, dtype), [], []
            for part in np.split(x.numpy().astype(dtype), [7, 8, 100]):
                y, see = parts.lookup(s, part, w, state)
                got.append(y), chosen.extend(see)
            got = np.concatenate(got)
            self.assertEqual((got.dtype.char, len(chosen)), (dtype, rows))
            self.assertLess(np.abs(got-want)[clear].max(), 2e-5*np.abs(want).max())
            self.assertEqual([see.tolist() for see in chosen[:s.budget]], [list(range(i+1)) for i in range(s.budget)])
            for row, best, score in wanted:
                self.assertEqual(chosen[row].tolist() if clear[row] else np.sort(score[chosen[row]]).tolist(),
                                 best.tolist() if clear[row] else np.sort(score[best]).tolist())
        self.assertEqual(len(wanted), rows-s.budget)


if __name__ == '__main__':
    unittest.main()
