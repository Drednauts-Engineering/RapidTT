"""The calibration of python -m tools.convert on a card (tools/convert/glimmer.py, on_card()) gives the moments of the CPU pass: two layers of the set
`high` of muse-glimmer-1.5 that a host has, two texts of random tokens. About 2 minutes. The files go to /tmp of the host, 8 GB, and are removed.

    bin/rapidtt python -m tests.on_cards tests.test_convert_card
"""
from dataclasses import replace
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from rapidtt.nn.weights import Weights
from rapidtt.spec import CONFIG, MACHINE, model as models
from tests import on_cards

HOME = MACHINE.weights/'muse-glimmer-1.5/high'
AT = 'model.language_model.'


class FromTheSet:
    """The weights of a set under the names of a release, as glimmer_cpu reads them: so both passes compute with the same numbers."""
    def __init__(self, folder):
        self.set = Weights(folder)

    def values(self, name):
        from tools.convert import tiles
        t = self.set.tiles(name)
        return tiles.unpack(t.reshape(-1, t.shape[-1]), self.set.format(name), self.set.shape(name))

    def raw(self, name):
        if name == AT+'embed_tokens.weight':
            from tools.convert.moments import rows_of
            return type('Table', (), dict(__getitem__=lambda _, rows: rows_of(self.set, 'embed', np.asarray(rows))))()
        if name == AT+'norm.weight':
            return self.values('norm')[0]-1
        l, part = int(name[len(AT):].split('.')[1]), name[len(AT):].split('.')[2:-1]
        if part[0].endswith('layernorm'):
            return self.values(f'layers.{l}.norms')[['input', 'post_attention', 'pre_feedforward', 'post_feedforward'].index(part[0][:-10])]-1
        kind, matrix = ('mixer', dict(q='q', k='k', v='v', gate='gate', o='out')) if part[0] == 'self_attn' else ('ffn', dict(gate='gate', up='up', down='down'))
        return self.values(f'layers.{l}.{kind}.{matrix[part[1][:-5]]}').T


@unittest.skipIf(on_cards.JOB is None or not (HOME/'index.json').exists(), 'a host with a card and the set high of muse-glimmer-1.5')
class Card(unittest.TestCase):
    def test_two_layers(self):
        from tools.convert import glimmer, glimmer_cpu
        from tools.convert.fit import Moments
        whole = models.load(CONFIG/'models/muse-glimmer-1.5.json')
        model = replace(whole, layers=whole.layers[:2])
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/'high').symlink_to(HOME)
        ids, ends = np.random.default_rng(0).integers(0, 200_000, 1024), np.array([600, 1024])
        counts, about, start = np.ones(len(ids), 'f'), dict(test=True), time.monotonic()
        glimmer.on_card(None, folder, model, ids, ends, counts, about)
        print(f'card: {time.monotonic()-start:.0f} s', flush=True)
        start = time.monotonic()
        glimmer_cpu.collect(glimmer_cpu.Glimmer(FromTheSet(HOME), model), folder/'cpu', about, ids, ends, counts)
        print(f'cpu: {time.monotonic()-start:.0f} s', flush=True)
        card, cpu = Moments(folder/'moments'), Moments(folder/'cpu')
        self.assertEqual(card.files, cpu.files)
        for file in sorted(set(card.files.values())):
            a, b = np.load(card.folder/file, 'r'), np.load(cpu.folder/file, 'r')
            off = np.linalg.norm(a-b)/np.linalg.norm(b)
            print(f'{file}: {a.shape}, apart {off:.5f}', flush=True)
            self.assertLess(off, .02, file)


if __name__ == '__main__':
    unittest.main()
