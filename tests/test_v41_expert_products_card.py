"""The routed experts of a step on one card (tests/v41_expert_card.py): tools/sim 1 -m unittest tests.test_v41_expert_products_card"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41 import expert_shared, weight_stream, expert_products
from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_experts import names
from tests import on_cards
from tests.v41_expert_card import NOBODY, TOP_K, Card
from tests.v41_expert_pages import bf16_bits
from tests.v41_small import pages, read, write
from tools import measure

# In a step of 16 rows an expert that more than eight of them use has two jobs, which a program computes together: two tiles for every
# stripe. A worker may come to them behind an odd number of single tiles, of experts in another format, if a job from host RAM is in the
# same program.
PAIR, OTHERS = 2, {0: ('bfp2',)*3+('ram',), 1: ('bfp4',)*2+('ram',)*2}      # the expert with two jobs has a compact home
FORMAT = dict(bfp4=4, bfp2=2, compact=1, ram=1)


@unittest.skipUnless(shutil.which('c++'), 'a C++ compiler')
class Plan(unittest.TestCase):
    def test_a_pair_behind_an_odd_number_of_tiles(self):
        """What test_two_jobs_of_an_expert is for: some worker of both programs has such a queue. The planner is that of the kernel."""
        text = (Path(weight_stream.KERNELS)/'v41_expert_products_io.cpp').read_text()
        planner = text[text.index('#if EXPERT_WORKPLAN\n// EP_FAST'):text.index('}  // namespace tep\n\ntemplate')]
        main = '''
            int main() {
                uint32_t head[2], tasks[RAPIDTT_JOB_SLOTS], d[RAPIDTT_JOB_SLOTS*WORDS];
                if (std::fread(head, 4, 2, stdin) != 2 || std::fread(tasks, 4, head[0], stdin) != head[0]) return 1;
                for (uint32_t worker = 0; worker < RAPIDTT_WORKERS; ++worker) {
                    for (uint32_t e = 0; e < head[0]; ++e) d[e*WORDS+16] = tasks[e];
                    fill_plan_seg<RAPIDTT_STRIPES == 72>(d, 0, head[0], head[1], worker, true);
                    for (uint32_t e = 0; e < head[0]; ++e) std::printf("%u ", (d[e*WORDS+25] >> 16) - (d[e*WORDS+25] & 0xffff));
                }
            }'''
        found = set()
        with tempfile.TemporaryDirectory() as folder:
            for name, stripes in ('Gate', 72), ('Down', 160):
                subprocess.run(['c++', '-std=c++20', '-DEXPERT_WORKPLAN=1', '-DEP_W5=1', '-DRAPIDTT_JOB_SLOTS=96', '-DRAPIDTT_WORKERS=110',
                                f'-DRAPIDTT_STRIPES={stripes}', '-x', 'c++', '-', '-o', f'{folder}/{name}'], text=True, check=True,
                               input=f'#include <cstdint>\n#include <cstdio>\nconstexpr uint32_t WORDS = 80;\n{planner}{main}')
                for layer, others in OTHERS.items():
                    hot = [FORMAT[form] << 8 for form in others if form != 'ram']
                    pair = [FORMAT['compact'] << 8 | 1 << bit for bit in (13, 14)]
                    tasks = [*hot, *pair, *[FORMAT['ram'] << 8]*others.count('ram')]
                    out = subprocess.run([f'{folder}/{name}'], input=np.array([len(tasks), len(hot)+2, *tasks], 'I').tobytes(),
                                         capture_output=True, check=True).stdout
                    n = np.array(out.split(), int).reshape(110, -1)             # stripes of each worker for each job
                    self.assertEqual(n.sum(0).tolist(), [0 if task >> 14 & 1 else stripes for task in tasks])
                    if ((n[:, :len(hot)].sum(1) % 2 == 1) & (n[:, len(hot)] > 0)).any():
                        found.add((name, layer))
        self.assertEqual(found, {(name, layer) for name in ('Gate', 'Down') for layer in OTHERS})


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Steps(unittest.TestCase):
    def test_many_compact_stripes(self):
        """Eight compact experts in one step: wrap input, destination and output several times, including nine packets per Down stripe."""
        rng = np.random.default_rng(1920)
        experts = range(2, 18, 2)
        card = Card(self, {0: dict.fromkeys(experts, 'bfp2'), 1: dict.fromkeys(experts, 'compact')}, LEAF if LAYOUT.cards == 2 else HUB)
        ids = np.stack([np.roll(experts, i)[:TOP_K] for i in range(8)])
        x, coeff = rng.standard_normal((8, 5120), 'f'), rng.uniform(.05, .9, ids.shape).astype('f')
        native = card.run(0, x, ids, coeff)
        self.assertTrue(np.isfinite(native.view('f')).all() and native.any())
        np.testing.assert_array_equal(card.run(1, x, ids, coeff), native)

    def test_two_jobs_of_an_expert(self):
        """16 rows get the same bits in one step, where an expert of all of them has two jobs, as in two steps of eight rows."""
        rng, rows = np.random.default_rng(16), 16
        card = Card(self, {layer: {PAIR: 'compact', **{PAIR+2+2*i: form for i, form in enumerate(others)}}
                           for layer, others in OTHERS.items()})
        for layer, others in OTHERS.items():
            ids = np.full((rows, TOP_K), NOBODY)
            ids[:, 0] = PAIR
            for i, form in enumerate(others):
                ids[rng.choice(rows, 2 if form == 'ram' else 6, replace=False), 1+i] = PAIR+2+2*i
            x, coeff = rng.standard_normal((rows, 5120), 'f'), rng.uniform(.05, .9, (rows, TOP_K)).astype('f')
            whole = card.run(layer, x, ids, coeff)
            halves = [card.run(layer, *(a[half] for a in (x, ids, coeff))) for half in (slice(8), slice(8, 16))]
            for r, slot in zip(*np.nonzero(ids != NOBODY)):
                with self.subTest(others=others, row=int(r), expert=int(ids[r, slot])):
                    y = halves[r//8][r % 8, slot]
                    self.assertTrue(np.isfinite(y.view('f')).all() and y.any())
                    np.testing.assert_array_equal(whole[r, slot], y)


def shared_expert(test, dev, card):
    """Random weights for the shared expert of layer 0 on a card."""
    dev.pinned, dev.dense_bits = {}, {}
    for name, shape in zip(names(0, None), [(MODEL.moe.shared_inner, MODEL.hidden)]*2+[(MODEL.hidden, MODEL.moe.shared_inner)]):
        weight = weight_stream.place(dev.tt, dev.cards[card], pages(name, *shape, 4))
        test.addCleanup(dev.tt.deallocate, weight)
        dev.pinned[name] = card, *shape, weight.buffer_address()
        dev.dense_bits[card, weight.buffer_address()] = 4


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class Shared(unittest.TestCase):
    """The shared expert: bin/rapidtt python -m tests.on_cards tests.test_v41_expert_products_card.Shared"""
    def test_rows(self):
        """A row gets the same bits however many are with it. On a card also how long a step of so many rows takes."""
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        tt, card, rng = cards.tt, LAYOUT.shared_card, np.random.default_rng(1609)
        box, mid = weight_stream.allocate_expert_mailbox(tt, cards.mesh), expert_products.allocate_mid(tt, cards.mesh)
        dev = SimpleNamespace(tt=tt, cards=[cards.mesh]*LAYOUT.cards, expert_mailboxes=[box]*LAYOUT.cards,
                              expert_set=SimpleNamespace(mid=[mid.buffer_address()]*LAYOUT.cards))
        storage = Storage(dev, 0, 1)
        shared_expert(self, dev, card)
        data = rng.standard_normal((expert_shared.ROWS, MODEL.hidden), 'f')
        for rows in range(expert_shared.ROWS, 0, -1):
            g = Graph(storage, card, rows, [])
            x, y = g.bf16(rows, MODEL.hidden), g.empty(rows, MODEL.hidden)
            expert_shared.append(g, x, y)
            write(x, bf16_bits(data[:rows]))
            write(y, np.full((rows, MODEL.hidden), 0x7fc07fc0, 'I'))

            def run():
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
            run()
            got = read(y).copy()
            if rows == expert_shared.ROWS:
                want = got
                self.assertTrue(np.isfinite(want.view('f')).all() and want.any(1).all())
            if 'RAPIDTT_SIMULATED' not in os.environ and rows in (1, 8):
                measure.program(cards, f'the shared expert, {rows} rows', run)
            g.close()
            with self.subTest(rows=rows):
                np.testing.assert_array_equal(got, want[:rows])


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') and LAYOUT.cards == 1, 'requires a free TT-NN device, in a tree for one card of a host')
class Corner(unittest.TestCase):
    def test_dispatch_beside_the_shared_expert(self):
        """The first program of the shared expert leaves a core to the one that hands out the routed experts. Both do there what they do alone."""
        where = {2: 'bfp2', 3: 'bfp4', 4: 'compact', 6: 'ram', 9: 'ram'}
        card, rng = Card(self, {0: where}), np.random.default_rng(109)
        shared_expert(self, card.dev, HUB)
        for rows in 6, 8:
            g = Graph(card.storage, HUB, rows, [])
            x, shared, route = g.bf16(rows, MODEL.hidden), g.empty(rows, MODEL.hidden), g.empty(rows, 32)
            other = g.bf16(TOP_K*rows, MODEL.moe.inner), g.empty(TOP_K*rows, MODEL.hidden), g.empty(rows, 16)
            jobs = dispatch(g, route, x, *other)
            expert_shared.append(g, x, shared)
            alone = [*g.ops]
            g.ops.clear()
            again, beside = dispatch(g, route, x, *other, corner=True)
            expert_shared.append(g, x, shared, beside=beside)
            together = [*g.ops]
            self.assertIs(again, jobs)
            self.assertEqual((len(alone), len(together)), (3, 2))
            for step in range(3):
                info = np.zeros((rows, 32), 'I')
                info[:, :TOP_K] = [rng.choice([*where, *range(11, 21, 2)], TOP_K, replace=False) for _ in range(rows)]
                info[:, TOP_K:2*TOP_K] = rng.uniform(.05, .9, (rows, TOP_K)).astype('f').view('I')
                write(route, info)
                write(x, bf16_bits(rng.standard_normal((rows, MODEL.hidden), 'f')))
                results = []
                for ops in alone, together:
                    for t in jobs, other[-1], shared:
                        write(t, np.full(tuple(t.shape), 0x7fc07fc0, 'I'))
                    for fn, tensors, desc in ops:
                        fn(tensors, desc)
                    results.append([read(t).copy() for t in (jobs, other[-1], shared)])
                for what, a, b in zip(('jobs', 'places', 'the shared expert'), *results):
                    with self.subTest(what, rows=rows, step=step):
                        np.testing.assert_array_equal(a, b)
                self.assertTrue(np.isfinite(results[0][-1].view('f')).all())
                self.assertGreater(results[0][0][0, 77], 0)             # so many jobs
            g.close()


if __name__ == '__main__':
    unittest.main()
