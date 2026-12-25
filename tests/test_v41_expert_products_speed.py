"""How long a card needs for the experts of a layer in a step of six rows, by how many it has and in which homes: the two programs of expert_products.py, from
a record, on both kinds of card (v41_expert_card.py). One card, a minute:

    bin/rapidtt python -m tests.on_cards tests.test_v41_expert_products_speed"""
import os
import sys
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF
from tests import on_cards
from tests.v41_expert_card import NOBODY, TOP_K, Card
from tools import measure
from tools.measure.table import table

ROWS = 6
# How many experts of each form a card has in a layer.
CASES = [dict(compact=n) for n in (1, 2, 4, 6, 8)]+[dict(bfp2=n) for n in (1, 2, 4, 6, 8)]+[dict(bfp4=1, bfp2=2, compact=4)]


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Speed(unittest.TestCase):
    def measure(self, which):
        rng, cases = np.random.default_rng(6), CASES if 'RAPIDTT_SIMULATED' not in os.environ else CASES[-1:]
        layers = []
        for case in cases:
            forms = [form for form, n in case.items() for _ in range(n)]
            layers.append({2*LAYOUT.ranks*(1+i+8*(form == 'bfp4')): form for i, form in enumerate(forms)})
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        card = Card(self, dict(enumerate(layers)), which, cards.mesh)
        rows = []
        for layer, (case, experts) in enumerate(zip(cases, layers)):
            # Every expert has two of the six rows, about as many as in a text.
            ids = np.full((ROWS, TOP_K), NOBODY)
            for i, eid in enumerate(experts):
                for r in (i % ROWS, (i+1+i//ROWS) % ROWS):
                    ids[r, np.flatnonzero(ids[r] == NOBODY)[0]] = eid
            g, *_ = card.step(layer, rng.standard_normal((ROWS, 5120), 'f'), ids, rng.uniform(.05, .9, (ROWS, TOP_K)).astype('f'))

            def run():
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
            name = ' + '.join(f'{n} {form}' for form, n in case.items())
            step = measure.program(cards, f'{("hub", "leaf")[which]}, {name}', run)
            if step:
                gate, down = (p.time[0] for p in step.programs if 'v41_expert_products_io' in p.name)
                rows.append([name, *(f'{us:.1f}' for us in (gate, down, gate+down, (gate+down)/len(experts)))])
            g.close()
        print('\n'+table([('hub', 'leaf')[which], 'Gate and Up, us', 'Down, us', 'both', 'for each'], rows, left=(0,)), file=sys.stderr, flush=True)

    def test_hub(self):
        self.measure(HUB)

    def test_leaf(self):
        self.measure(LEAF)


if __name__ == '__main__':
    unittest.main()
