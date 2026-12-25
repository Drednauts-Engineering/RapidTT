"""The n-grams on the host (nets/ngrams.py): the same rows of the table as the official code, also behind the end of a text, and their
numbers. With PyTorch and transformers it asks the official code itself, otherwise the one line by line in tests/reference/qwen4.py."""
from ctypes import c_uint64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.ngrams import NGrams
from rapidtt.ops import backend
from rapidtt.spec import CONFIG
from rapidtt.spec.model import load
from rapidtt.spec.ngram import derive
from tests.reference.qwen4 import Set, hashes, last_tokens
from tools.convert.qwen4 import write_table

SPEC = load(CONFIG/'models/qwen4-35b-a3b.json')
EOS = SPEC.eos


def texts():
    """Ends in the middle, at the start, at the end, several in a row, and texts of one and two tokens."""
    rng = np.random.default_rng(5)
    some = rng.integers(0, SPEC.vocab, (4, 60))
    some[1, [0, 7, 8, 9, 30, 59]] = EOS
    some[2, rng.random(60) < .4] = EOS
    some[3, 1] = EOS
    return [*some, some[0, :1], some[0, :2], some[1, :1], np.array([EOS, 5]), np.array([5, EOS])]


def official(ids):
    """The rows that the embedding of the official code is asked for."""
    import torch
    from transformers import Qwen4MoeConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    class Seen(torch.nn.Module):
        weight = torch.zeros(1)

        def forward(self, rows):
            self.rows = rows
            return torch.zeros(*rows.shape, 1)
    config = Qwen4MoeConfig.from_json_file(CONFIG/'models/qwen4-35b-a3b.json').text_config
    real, torch.nn.Embedding = torch.nn.Embedding, lambda *shape: Seen()
    try:
        net = hf.Qwen4MoeTextNGramEmbedding(config, config.ple_embed_dim, 1, 0)
    finally:
        torch.nn.Embedding = real
    net(torch.as_tensor(np.asarray(ids))[None], None)
    return net.ngram_embedding.rows[0].numpy()


class Hash(unittest.TestCase):
    def test_reference(self):
        try:
            import transformers.models.qwen4_moe        # noqa: F401
        except ImportError:
            self.skipTest('transformers with Qwen4')
        hash = derive(SPEC)
        for ids in texts():
            np.testing.assert_array_equal(hashes(hash, 1, last_tokens(ids, np.full(2, EOS), EOS)), official(ids))


class Table(unittest.TestCase):
    """A table with few rows, and the hash of the model cut to it."""
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        cls.folder, hash = Path(cls.enterClassContext(tempfile.TemporaryDirectory())), derive(SPEC)
        cls.hash = type(hash)(hash.tokens, hash.pad, hash.factors, {1: [997+2*i for i in range(16)]},
                              {1: [sum(997+2*j for j in range(i)) for i in range(16)]})
        cls.table = np.random.default_rng(1).standard_normal((16*1012+5, 128), 'f')
        cls.table[3] = 0
        write_table(cls.folder, [cls.table[:1000], cls.table[1000:]], {})
        cls.ngrams = NGrams(cls.folder, cls.hash, image=248056)
        cls.addClassCleanup(cls.ngrams.close)

    def test_ids(self):
        whole = NGrams(self.folder, self.hash)
        self.addCleanup(whole.close)
        whole.hash[8:] = np.array([*derive(SPEC).primes[1], *derive(SPEC).offsets[1]], np.uint64)
        for ids in texts():
            want = hashes(derive(SPEC), 1, last_tokens(ids, np.full(2, EOS), EOS))
            for start, count in (0, len(ids)), (len(ids)-1, 1), (len(ids)//2, len(ids)-len(ids)//2):
                for text in ids, ids.tolist():
                    np.testing.assert_array_equal(whole.ids(text, start, count), want[start:start+count])
        with self.assertRaises(ValueError):
            whole.ids([1, 2, 3], 2, 2)

    def test_images(self):
        """Every position of an image counts as the same token."""
        text = [7, 8, SPEC.vocab+5, SPEC.vocab+6, 9]
        np.testing.assert_array_equal(self.ngrams.ids(text, 0, 5), self.ngrams.ids([7, 8, 248056, 248056, 9], 0, 5))

    def test_rows(self):
        text, unpacked = np.random.default_rng(2).integers(0, SPEC.vocab, 3000), np.empty((3000, 2048), np.uint16)
        reference = Set.__new__(Set)
        reference.table = np.fromfile(self.folder/'ngrams.bin', 'u1').reshape(-1, 136)
        for start, count in (0, 1), (17, 32), (0, 3000):
            got = self.ngrams.rows(text, start, count, unpacked[:count])
            self.assertIs(got.base, unpacked)
            want = reference.ngrams(self.ngrams.ids(text, start, count))
            np.testing.assert_array_equal((got.astype('<u4') << 16).view('f'), want)
            np.testing.assert_array_equal(self.ngrams.rows(text, start, count), got)
        self.assertLess(np.abs(want-self.table[self.ngrams.ids(text, 0, 3000)].reshape(3000, -1)).max(), .04)
        self.ngrams.ahead(text[:5], [1, 2, EOS]), self.ngrams.ahead([4], [1])
        for wrong in np.empty((3, 2048), np.uint16), np.empty((2, 2048), 'f'):
            with self.assertRaises(ValueError):
                self.ngrams.rows(text, 0, 2, wrong)

    def test_rows_of(self):
        """The rows of several sequences, read at once, are those of each one, also at the start of a text."""
        texts_ = [np.random.default_rng(i).integers(0, SPEC.vocab, 200) for i in range(8)]
        for runs in [[(t, i*17, 1) for i, t in enumerate(texts_)], [(texts_[0], 0, 5), (texts_[1], 1, 1), (texts_[2], 150, 26)]]:
            np.testing.assert_array_equal(self.ngrams.rows_of(runs), np.concatenate([self.ngrams.rows(*run) for run in runs]))

    def test_ahead_of(self):
        """When the file does not fit, each hint made while drafting is for exactly the first row of that sequence."""
        table = NGrams(self.folder, self.hash, image=248056, load=True)
        self.addCleanup(table.close)
        runs, found = [([], 3), ([EOS], 9), ([19, 1, 4], 7), ([22, SPEC.vocab+1], 0)], []
        with patch('rapidtt.nets.ngrams.available', return_value=0):
            table.rows([1], 0, 1)
            table.loading.join()
        self.assertIsNone(table.table)
        table._ahead = lambda fd, width, at, count: found.extend((c_uint64*count).from_address(at))
        table.ahead_of(iter(runs))
        table.pending.result()
        full = [(text+[token], len(text), 1) for text, token in runs]
        np.testing.assert_array_equal(found, np.concatenate([table.ids(*run) for run in full]).ravel())
        np.testing.assert_array_equal(table.rows_of(full), self.ngrams.rows_of(full))

    def test_loaded(self):
        """With several 4 MiB runs and a short last one. Before and after loading the rows are the same."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_table(folder, [self.table]*4, {})
        loaded, text = NGrams(folder, self.hash, image=248056, load=True), np.random.default_rng(3).integers(0, SPEC.vocab, 3000)
        self.addCleanup(loaded.close)
        for start, count in (0, 1), (17, 32), (0, 3000):
            for _ in range(2):
                np.testing.assert_array_equal(loaded.rows(text, start, count), self.ngrams.rows(text, start, count))
                loaded.loading.join()
                self.assertTrue(loaded.table)
        loaded.ahead(text, [1, 2])
        self.assertIsNone(loaded.pending)

    def test_a_table_of_another_hash(self):
        with self.assertRaisesRegex(ValueError, 'the hash looks up 160003086'):
            NGrams(self.folder, derive(SPEC))


if __name__ == '__main__':
    unittest.main()
