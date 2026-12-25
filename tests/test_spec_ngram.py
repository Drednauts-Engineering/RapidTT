"""The n-gram hash of config/models/, derived again as the official code does it (inference/engram.py of the release)."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from rapidtt.images import FIRST, Grid
from rapidtt.spec import ACTIVE, CONFIG, MACHINE, MODEL, NGRAM, ngram
from rapidtt.v41.engram import _Codes
from rapidtt.v41.reference_model import engram_ids

RELEASE = Path(MACHINE.releases[ACTIVE['model']])


def primes_above(n):
    while True:
        n += 1
        if all(n % d for d in range(2, int(n**.5)+1)):
            yield n


@unittest.skipUnless(MODEL.ngram, 'the active model has no n-gram table')
class HashTests(unittest.TestCase):
    config = json.loads((CONFIG/f'models/{ACTIVE["model"]}.json').read_text())
    config = config.get('text_config', config)

    def test_factors_and_primes(self):
        """The factors come from a generator per layer. The search for primes starts again for every number of tokens and
        passes over those that are taken."""
        c, taken = self.config, set()
        bound = (2**63-1)//c['engram_compressed_vocab_size']//2
        for layer, rows in zip(c['engram_layer_ids'], c['engram_num_embeddings'], strict=True):
            draw = np.random.default_rng(10007*layer).integers(0, bound, c['engram_max_ngram_size'], np.int64)
            self.assertEqual(NGRAM.factors[layer], (2*draw+1).tolist())
            wanted = []
            for _ in range(c['engram_max_ngram_size']-1):
                found = (p for p in primes_above(c['engram_vocab_size']-1) if p not in taken)
                wanted += [next(found) for _ in range(c['engram_n_heads'])]
                taken.update(wanted)
            self.assertEqual(NGRAM.primes[layer], wanted)
            self.assertEqual(sum(wanted), rows)
        self.assertEqual(NGRAM.pad, c['engram_pad_token_id'])
        self.assertEqual(max(NGRAM.tokens)+1, c['engram_compressed_vocab_size'])

    def test_no_ngram_reaches_over_an_image(self):
        """As NgramHashState.forward with its token_mask: to a position, everything before the last image is padding."""
        def rows(layer, ids):
            dead, order, heads = -1, MODEL.ngram.order, MODEL.ngram.heads
            compressed = [dead if t >= FIRST else NGRAM.tokens[t] for t in ids]
            for position in range(len(ids)):
                blocked, rolling, found = False, 0, []
                for shift in range(order):
                    source = compressed[max(0, position-shift)]
                    blocked = blocked or position < shift or source == dead
                    rolling ^= (NGRAM.tokens[NGRAM.pad] if blocked else source)*NGRAM.factors[layer][shift]
                    if shift:
                        found += [rolling % p for p in NGRAM.primes[layer][(shift-1)*heads:shift*heads]]
                yield [o+f for o, f in zip(NGRAM.offsets[layer], found, strict=True)]
        rng, small = np.random.default_rng(1214), Grid(1, 1).tokens
        ids, base = [], FIRST
        for text in 1, 2, 3, 4, 7, 0, 5:                # two images with nothing between them, too
            ids += [*rng.integers(0, MODEL.vocab, text).tolist(), *range(base, base+small)]
            base += small
        ids += rng.integers(0, MODEL.vocab, 6).tolist()
        histories = [ids[max(0, i-3):i+1] for i in range(len(ids))]
        codes = _Codes(NGRAM)
        for layer in MODEL.ngram_layers:
            want = list(rows(layer, ids))
            self.assertEqual([engram_ids(NGRAM, layer, h) for h in histories], want)
            self.assertEqual(codes(layer, histories).tolist(), want)

    def test_a_hash_of_another_table_is_refused(self):
        for numbers in dict(tokens=99093), dict(table=384006169), dict(order=5):
            layers = tuple(replace(l, ngram=l.ngram and replace(l.ngram, **numbers)) for l in MODEL.layers)
            with self.subTest(numbers), self.assertRaisesRegex(ValueError, 'does not belong to'):
                ngram.load(CONFIG/f'models/{ACTIVE["model"]}.npz', replace(MODEL, layers=layers))

    def test_rows_of_a_layer_do_not_overlap(self):
        spans = sorted((o, o+p) for l in MODEL.ngram_layers for o, p in zip(NGRAM.offsets[l], NGRAM.primes[l], strict=True))
        self.assertEqual([a for a, _ in spans], [0, *(b for _, b in spans[:-1])])
        for tokens in ([7], [7, 129279], [1, 2, 3, 4, 5]):
            for layer in MODEL.ngram_layers:
                for row, first, n in zip(engram_ids(NGRAM, layer, tokens), NGRAM.offsets[layer], NGRAM.primes[layer], strict=True):
                    self.assertTrue(first <= row < first+n)

    @unittest.skipUnless((RELEASE/'tokenizer.json').is_file(), 'needs the official release')
    def test_compressed_tokens(self):
        from tokenizers import Regex, Tokenizer, normalizers as n
        mark = '\ue000'
        plain = n.Sequence([n.NFKC(), n.NFD(), n.StripAccents(), n.Lowercase(), n.Replace(Regex(r'[ \t\r\n]+'), ' '),
                            n.Replace(Regex(r'^ $'), mark), n.Strip(), n.Replace(mark, ' ')])
        tokenizer, known = Tokenizer.from_file(str(RELEASE/'tokenizer.json')), {}
        for token, compressed in enumerate(NGRAM.tokens):
            text = tokenizer.decode([token], skip_special_tokens=False)
            key = tokenizer.id_to_token(token) if '\ufffd' in text else plain.normalize_str(text) or text
            if known.setdefault(key, len(known)) != compressed:
                self.fail(f'token {token} {text!r}')


if __name__ == '__main__':
    unittest.main()
