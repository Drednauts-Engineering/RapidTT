"""What one of four cards has of Mistral 5, on one card (nn_share.py): whether all programs fit, and how long they take.

    tools/sim 0 -m unittest tests.test_mistral5_share.Fits                              without a card. It needs the sets of weights here
    bin/rapidtt python -m tests.on_cards tests.test_mistral5_share.Times

RAPIDTT_SETS: a folder with the sets nano and flash, if they are not where a host has them."""
import os
from pathlib import Path
import unittest

import numpy as np

from tools import measure                               # before the graph: it notes which line sends which program
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn.rows import Rows, Run
from rapidtt.nn.weights import Weights
from rapidtt.spec import MACHINE, model
from tests.nn_share import share
from tests.on_cards import cards
from tests.test_mistral5_net import storage
from tests.test_mistral5_speed import Speed

BLOCKS = [0, 3, 4, 5, 6]                                # dense; sparse attention and experts; linear and experts, twice; linear alone


def part(name, n=4):
    folder = Path(os.environ['RAPIDTT_SETS'])/name if 'RAPIDTT_SETS' in os.environ else MACHINE.weights/f'mistral-5-{name}/standard'
    if not (folder/'index.json').exists():
        raise unittest.SkipTest(f'no weights in {folder}')
    return share(model.load(Path(__file__).resolve().parents[1]/f'config/models/mistral-5-{name}.json'), Weights(folder), n, BLOCKS)


class Fits(unittest.TestCase):
    def check(self, name):
        spec, weights = part(name)
        positions = 1 << 16                             # the index has to choose
        mesh = cards(ring=64 << 10)
        self.addCleanup(mesh.close)
        net = Mistral5.of(spec, chunks=(2048,), context=positions)(mesh, weights, storage(mesh, 8, positions))
        for most, live in (1, 1), (8, 5), (32, 32), (2048, 2000):
            rows = Rows(mesh, most)
            if most > 32:
                runs = [Run(0, 4096, [5]*live, after=5)]
                rows.send(runs)
                net.feed(rows, runs)
                print(f'{name}, a chunk of {most} rows in {len(list(net.prefill(rows)))+1} parts', flush=True)
                continue
            rows.send([Run(i, 0, [5]*min(4, live-4*i)) for i in range(-(-live//4))])
            print(f'{name}, {most} rows', net.pick(net.step(rows)).shape, flush=True)
            net.behind()
            if most <= 8:
                print(f'{name}, drafts for {most} rows', net.draft(rows, net.block).shape, flush=True)

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
class Times(Speed):
    def check(self, name):
        spec, weights = part(name)
        self.make(f'a quarter of {len(BLOCKS)} blocks of {name}', spec, weights, 256 << 20, 1 << 16, 128, context=2048)
        self.times(np.random.default_rng(0).integers(0, spec.vocab, (8, 512)).tolist())

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')

    def chunk(self, name):
        spec, weights = part(name)
        self.make(f'a quarter of {len(BLOCKS)} blocks of {name}', spec, weights, 256 << 20, 1 << 18, 36864, chunks=(2048,))
        self.chunk_times(np.random.default_rng(0).integers(0, spec.vocab, 2049).tolist(), 2048, (0, 16384))

    def test_nano_chunk(self):
        self.chunk('nano')

    def test_flash_chunk(self):
        self.chunk('flash')


if __name__ == '__main__':
    unittest.main()
