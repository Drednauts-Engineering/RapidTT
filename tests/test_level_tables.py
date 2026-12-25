"""The table of the levels of precision, which README.md, README.en.md, docs/spec.md and docs/build.md show, against config/precision/."""
import gzip
import json
from math import prod
from pathlib import Path
import unittest

from rapidtt import nets
from rapidtt.nn.weights import BITS, TILE, TILE_BYTES
from rapidtt.spec import ACTIVE, CONFIG, MODEL
from rapidtt.spec.precision import load
from tools import levels

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'DeepSeek V4.1 Flash': 'deepseek-v4.1-flash-1214', 'Muse Glimmer 1.5': 'muse-glimmer-1.5', 'Qwen4-35B-A3B': 'qwen4-35b-a3b',
          'Mistral 5 Nano': 'mistral-5-nano', 'Mistral 5 Flash': 'mistral-5-flash'}
V41 = MODELS['DeepSeek V4.1 Flash']
# Here README.md is the Japanese page. In the tree that goes out it is the English one, and the Japanese one is README.ja.md (tools/publish/pages.py)
JAPANESE, ENGLISH = (name if (ROOT/name).exists() else 'README.md' for name in ('README.ja.md', 'README.en.md'))


def table(path, head='| モデル | 段階 | Expert（GB） |'):
    """The rows of the table as lists of cells, without its head."""
    lines = (ROOT/path).read_text().split('\n')
    start = next(i for i, line in enumerate(lines) if line.startswith(head))
    end = next(i for i in range(start, len(lines)) if not lines[i].startswith('|'))
    return [[cell.strip() for cell in line.strip('|').split('|')] for line in lines[start+2:end]]


class Tables(unittest.TestCase):
    def setUp(self):
        if not (ROOT/'docs').is_dir():
            self.skipTest('a copy of the tree without its pages (tools/layout.py)')

    def rounded(self, cell, value):
        """The cell is the value, to as many digits as it has."""
        digits = cell.partition(' ')[0]
        self.assertLessEqual(abs(float(digits)-value), .5000001*10**-len(digits.partition('.')[2]), (cell, value))

    def experts(self, model, level):
        """GB of the experts of a model on rapidtt/nn, by the shapes of the matrices of its set. None: it has none."""
        tensors = json.loads(gzip.decompress((ROOT/f'tests/fixtures/sets/{model}.json.gz').read_bytes()))['tensors']
        sizes = [prod(-(-n//TILE) for n in shape)*TILE_BYTES[level.of(name) if format in BITS else format]
                 for name, (*shape, format) in tensors.items() if '.experts.' in name]
        return sum(sizes)/1e9 if sizes else None

    def test_one_table(self):
        self.assertEqual(table(JAPANESE), table('docs/spec.md'))
        self.assertEqual(table(JAPANESE), table('docs/build.md'))

    def test_in_english(self):
        """All but the last column, which says when to take a level."""
        def plain(cell):
            return cell.replace('未測定', 'not measured').replace('、', ', ')
        self.assertEqual([row[:-1] for row in table(ENGLISH, '| Model | Level | Experts (GB) |')], [[plain(cell) for cell in row[:-1]] for row in table(JAPANESE)])

    def test_every_measured_level(self):
        rows = {(MODELS[model], level.strip('`')) for model, level, *_ in table(JAPANESE)}
        there = {(path.parent.name, path.stem): json.loads(path.read_text())['quality'] for path in (CONFIG/'precision').glob('*/*.json')}
        self.assertLessEqual(rows, set(there))
        self.assertLessEqual({key for key, quality in there.items() if quality}, rows)

    def test_numbers(self):
        for model, level, experts, on_cards, kl, top1, cards, _ in table(JAPANESE):
            model, level = MODELS[model], level.strip('`')
            with self.subTest(model, level=level):
                path = CONFIG/f'precision/{model}/{level}.json'
                profile = json.loads(path.read_text())
                if quality := profile['quality']:
                    self.rounded(kl, quality['kl'])
                    self.rounded(top1, 100*quality['top1'])
                else:
                    self.assertEqual((kl, top1), ('未測定', '未測定'))
                if model == V41:
                    if ACTIVE['model'] != V41:
                        continue
                    found = levels.Level(load(path, MODEL), [10**12]*2, 10**12, (2, 2))
                    self.rounded(experts, found.total/1e9)
                    self.rounded(on_cards, sum(found.on_cards)/1e9)
                    continue
                self.rounded(on_cards, profile['gb']['cards'])
                if 'experts' in profile['gb']:
                    self.rounded(experts, profile['gb']['experts'])
                elif size := self.experts(model, load(path, None)):
                    self.rounded(experts, size)
                else:
                    self.assertEqual(experts, '–')
                fit = {hosts*each for hosts in (1, 2) for each in (1, 2) if not nets.missing(load(path, None), hosts, each, 32, 122)}
                self.assertLessEqual({int(n) for n in cards.split('、')}, fit)


if __name__ == '__main__':
    unittest.main()
