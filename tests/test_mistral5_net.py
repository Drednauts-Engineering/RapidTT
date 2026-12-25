"""The graph of Mistral 5 (rapidtt/nets/mistral5.py) against the reference.

    tools/sim 2 -m unittest tests.test_mistral5_net.Small                               small models of tests/reference/mistral5_toy.py
    bin/rapidtt python -m tests.on_cards tests.test_mistral5_net.Nano --cards 2                      # the weights of Nano, on two cards

RAPIDTT_PLAIN=Delta,Lookup,Router,Experts names parts that come from nn_plain.py instead of rapidtt/nn. If a small model is wrong, the test says
how far every part of every block is from the reference: the first one that is far is the one to look at.

Nothing is recorded here, so the cores read all weights (brought=0). tests/test_mistral5_ahead.py and test_mistral5_speed.py have the ring.
"""
from functools import partial
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn import delta_chunk, tiers
from rapidtt.nn.cards import Cards
from rapidtt.nn.engine import State
from rapidtt.nn.rows import Rows, Run, everywhere
from rapidtt.nn.weights import Weights
from rapidtt.paged_kv import PAGE_TOKENS, PagedKVAllocator
from rapidtt.spec import MACHINE, model
from tests import nn_plain as plain
from tests.mistral5_toy import Toy, among, off
from tests.on_cards import cards, soil
from tests.test_nn_plain import check_choice
from tests.test_nn_tiers import InGDDR

PLAIN = [name for name in os.environ.get('RAPIDTT_PLAIN', '').split(',') if name]
SEE = 'Lookup' not in PLAIN         # nn/lookup.py has no index yet: it sees all positions, up to the budget
NANO = MACHINE.weights/'mistral-5-nano'         # sets of weights, and answers/ of tests/reference/mistral5_answers.py


def storage(mesh, slots, positions=PAGE_TOKENS):
    """What a Net keeps, with pages for so many positions of every slot."""
    pages = PagedKVAllocator(-(-positions//PAGE_TOKENS)*slots, slots)
    for slot in range(slots):
        pages.allocate_for_slot(slot, positions)
    state = State(mesh, slots, pages.total_pages, positions)
    everywhere(mesh, pages.page_table_host.ravel(), state.table)
    return state


class Watch:
    """It compares what goes into and comes out of the parts of a graph with the answers, and gives the experts the choice of the reference: a
    router whose numbers are rounded another way can take another expert, and all that follows would be other numbers."""
    def __init__(self, test, toy, mesh, net, parts=1):
        """parts: of a chunk. If there are several, it only looks at the routers."""
        self.test, self.toy, self.mesh, self.far, self.at = test, toy, mesh, {}, None       # at: which rows of the texts the lines have
        self.experts = {i: block.chosen.experts for i, block in enumerate(net.blocks) if block.chosen}
        for i, block in enumerate(net.blocks):
            if block.chosen:
                self.choose(block.chosen.router, i)
            if parts > 1:
                continue
            self.wrap(block.mixer, f'{i}.x', f'{i}.mixer')
            if block.up:
                self.wrap(block.up, f'{i}.y')
                self.wrap(block.down, None, f'{i}.ffn')
            if block.chosen:
                self.wrap(block.chosen.experts, f'{i}.latent', f'{i}.experts')
                self.wrap_chunk(block.chosen.experts, f'{i}.latent', f'{i}.experts')

    def note(self, name, line, summed):
        """line: the numbers on every card."""
        at = self.at
        if len(at) and not (summed and self.mesh.hosts > 1):        # a host has only the parts of its own cards
            x, there = plain.read(self.mesh, line)[:, 0, :len(at)], at >= 0
            x = x.sum(0) if summed else x[0]
            error, worst = off(x[there], self.toy.answers[name][at[there]])
            self.far[name] = max(error, self.far.get(name, 0))

    def wrap(self, part, gets=None, gives=None):
        def watched(run, x, *rest, **options):
            if gets:
                self.note(gets, x, False)
            y = run(x, *rest, **options)
            if gives:                                   # a part of a sum, or if a card divides the rows of a chunk its own ones
                rows = y.shape[-2] < x.shape[-2]
                self.note(gives, self.mesh.gather(y, 2) if rows else y, not rows)
            return y
        for kind in 'step', 'chunk':
            if hasattr(part, kind):
                setattr(part, kind, partial(watched, getattr(part, kind)))

    def wrap_chunk(self, experts, gets, gives):
        """The two halves of a chunk. Here it has one part."""
        compute, gather = experts.compute, experts.gather

        def computed(z, table):
            self.note(gets, z[0], False)
            return compute(z, table)

        def gathered(table, part=0):
            y = gather(table, part)
            self.note(gives, y, True)
            return y
        experts.compute, experts.gather = computed, gathered

    def choose(self, router, i):
        a, step, chunk, part = self.toy.answers, router.step, router.chunk, [0]
        right, share = a[f'{i}.route_ids'], a[f'{i}.route_share']

        def check(z, got, at):
            """z: what the router has read for these rows of the texts, got: what it has chosen for them."""
            there = at >= 0
            check_choice(self.test, self.toy, i, plain.read(self.mesh, z)[0, 0, :len(at)][there], plain.Chosen(got.ids[there], got.weights[there]))

        def in_step(z, rows, *more):
            self.note(f'{i}.z', z, False)
            made = step(z, rows, *more)
            check(z, plain.chosen_of(self.mesh, made, rows), self.at)
            return plain.table_of(self.mesh, plain.Chosen(right[self.at], share[self.at]), self.experts[i], rows)

        def in_chunk(z, rows, beside=None):             # it comes for one part of the chunk after the other
            if beside is not None:
                every, made = chunk(z, rows, beside=beside)
                return every, chosen(z, rows, made)
            return chosen(z, rows, chunk(z, rows))

        def chosen(z, rows, made):
            live, k = int(rows.words[0]), right.shape[1]
            whole = z if z.shape[2] == rows.most else self.mesh.gather(z, 2)
            at = self.at[part[0]:][:live]
            part[0] = (part[0]+live) % len(self.at)
            if len(at) == len(self.at):
                self.note(f'{i}.z', whole, False)
            if isinstance(router, plain.Router):
                check(whole, made, at)
                return plain.Chosen(right[at], share[at])
            first, *others = (words[:live] for words in plain.rows_of(self.mesh, made, rows.most, k))
            for words in others:                        # the same on all cards, also if each has only chosen for its own rows
                np.testing.assert_array_equal(words[:, :k+(k+1)//2], first[:, :k+(k+1)//2])
            check(whole, plain.chosen_of(self.mesh, made, rows, k), at)
            return plain.choices_of(self.mesh, rows.most, right[at], share[at])
        router.step, router.chunk = in_step, in_chunk


def both(mesh, spec, weights, answers, runs):
    """Every part of the blocks in steps of 32 rows and in a chunk, on what the reference gave it, and how far it is from what the reference made of
    it. answers(i): that of block i. runs: which rows of the answers a slot gets, up to 64. The `own` noise of the two is what they do not have in
    common, such as the rounding of the weights. It is without the rows where they are more than 5 % from each other: there they have taken other
    experts. Returns {part: [(from the reference: step, chunk; own noise: step, chunk; such rows, and in how many the step is the nearer one)]}."""
    from rapidtt.nets import mistral5
    tall, short, streams, found = Rows(mesh, 64), Rows(mesh, 32), mistral5.Streams(mesh, spec.hidden, eps=spec.norm_eps), {}
    print('block part      from the reference: step   chunk     own noise: step   chunk     rows apart, the step nearer', flush=True)
    for i, layer in enumerate(spec.layers):
        a, name, made = answers(i), f'layers.{i}', dict(step={}, chunk={})
        block = None                                    # the last one leaves the cards first
        block = mistral5.Block(mesh, weights, storage(mesh, len(runs)), streams, name, layer, weights.values(name+'.streams'), spec.norm_eps)
        if block.chosen:
            block.chosen.load()

        def run(how, rows, at):
            def put(part):
                x = np.zeros((mesh.per_host, rows.most, a[part].shape[1]), 'f')
                x[:, :len(at)] = a[part][at]
                return plain.line_of(mesh, x)

            def note(part, y):
                made[how].setdefault(part, []).append(plain.read(mesh, y)[0, 0, :len(at)])

            def do(part, *args):
                return getattr(part, how)(*args)
            if how == 'chunk' and isinstance(block.mixer, mistral5.Lookup):         # the cards divide the rows
                block.mixer.widen()
                note('mixer', mesh.gather(block.mixer.chunk(put('x'), rows, mesh.part(put('x'), 2)), 2))
            else:
                note('mixer', Cards.sum(mesh, do(block.mixer, put('x'), rows), rows))
            if block.up:
                parts = [do(block.up, put('y'))]
                if c := block.chosen:
                    note('latent', do(c.into, put('z')))
                    table = c.router.chunk(put('z'), rows) if rows.chunk else c.router.step(put('z'), rows, c.experts)
                    note('experts', Cards.sum(mesh, do(c.experts, put('latent'), table, rows), rows))       # their own choice: nearly always the right one
                    parts.append(c.norm.step(put('experts')))
                note('ffn', Cards.sum(mesh, do(block.down, *parts), rows))
        for slot, at in enumerate(runs):
            for first in range(0, len(at), 32):
                some = at[first:first+32]
                short.send([Run(slot, first, [0]*len(some))])
                run('step', short, some)
            tall.send([Run(slot, 0, [0]*len(at))])
            run('chunk', tall, at)
        for part in made['step']:
            step, chunk, right = (np.concatenate(x).astype('d') for x in (made['step'][part], made['chunk'][part], [a[part][list(at)] for at in runs]))
            far = [np.square(u-v).sum(1) for u, v in ((step, right), (chunk, right), (step, chunk))]
            size = np.square(right).sum(1)
            apart = far[2] > .05**2*size
            x, y, d = (f[~apart].sum()/size[~apart].sum() for f in far)
            line = (*(np.sqrt(f.sum()/size.sum()) for f in far[:2]), max(d+x-y, 0)**.5/2**.5, max(d+y-x, 0)**.5/2**.5,
                    apart.sum(), (far[0] < far[1])[apart].sum())
            found.setdefault(part if part != 'mixer' else type(block.mixer).__name__, []).append(line)
            print(f'{i:5d} {part:10s} {line[0]:23.4f} {line[1]:7.4f} {line[2]:19.4f} {line[3]:7.4f} {line[4]:14d} {line[5]:5d}', flush=True)
    for part, lines in found.items():
        mean, count = np.sqrt(np.square([line[:4] for line in lines]).mean(0)), np.sum([line[4:] for line in lines], 0)
        print(f'  all {part:10s} {mean[0]:23.4f} {mean[1]:7.4f} {mean[2]:19.4f} {mean[3]:7.4f} {count[0]:14d} {count[1]:5d}', flush=True)
    return found


class Small(unittest.TestCase):
    def check(self, name):
        toy, mesh = Toy(name), plain.whole(cards())
        self.addCleanup(mesh.close)
        soil(mesh)
        a, net = toy.answers, plain.graph(self, PLAIN).Mistral5.of(toy.model, chunks=(), block=0, brought=0)(mesh, toy.weights, storage(mesh, 3))
        watch = Watch(self, toy, mesh, net)
        rows, first = {most: Rows(mesh, most) for most in (1, 8, 16, 32)}, []
        for i, (most, runs, at) in enumerate(toy.steps(*[] if 'Lookup' in PLAIN else [64])):
            rows[most].send(runs)
            there, watch.at = at >= 0, at
            x = net.step(rows[most])
            logits = np.concatenate(list(plain.read(mesh, net.logits(x))[:, 0, :len(at)][:, there]), -1)
            net.behind()
            words = np.arange(mesh.rank*logits.shape[1], (mesh.rank+1)*logits.shape[1])         # those of the cards of this host
            logits, words = logits[:, words < toy.model.vocab], words[words < toy.model.vocab]
            errors = [off(got, want)[0] for got, want in ((plain.read(mesh, x)[0, 0, :len(at)][there], a['last'][at[there]]), (logits, a['logits'][at[there]][:, words]))]
            print(f'{name}, {mesh.n} cards, step {i} of {most} rows: last {errors[0]:.4f}, logits {errors[1]:.4f}', flush=True)
            first += (logits.argmax(-1) == a['logits'][at[there]][:, words].argmax(-1)).tolist()
            self.assertLess(max(errors), .04, f'step {i}: {watch.far}')
        print(watch.far)
        self.assertGreater(np.mean(first), .95)

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')

    def test_mxfp4(self):
        """The experts have the format of the large models."""
        self.check('nano-mxfp4')

    def test_who_tells_the_memory(self):
        """Every program of a step that reads the memory itself is in the list of events(), and when its cores have what they need, each that has a ring tells the memory once to go on
        (nn/ahead.py). The bits are the same."""
        from rapidtt.nets import mistral5
        from tests.nn_ring import Quiet
        toy, mesh = Toy('nano'), cards()
        self.addCleanup(mesh.close)
        net, us = mistral5.Mistral5.of(toy.model, chunks=(), block=0, brought=0)(mesh, toy.weights, storage(mesh, 3)), mistral5.TIMES[2]
        rng, quiet, asked = np.random.default_rng(4), Quiet(mesh), []
        give = quiet.give
        quiet.give = lambda: asked.append(1) or give()
        for most, runs in (1, [1]), (8, [1]*3), (8, [4, 1, 3]), (16, [9]), (32, [12, 1, 19]):
            rows = Rows(mesh, most)
            rows.send([Run(slot, 0, rng.integers(20, toy.model.vocab, n).tolist()) for slot, n in enumerate(runs)])
            want = plain.read(mesh, net.step(rows))[:, 0, :sum(runs)]
            mesh.ahead, before = quiet, quiet.told()
            asked.clear()
            try:
                got = plain.read(mesh, net.step(rows))[:, 0, :sum(runs)]
            finally:
                mesh.ahead = None
            np.testing.assert_array_equal(got, want, f'{most} rows')
            themselves = [us[most][name] for name in ('beside', 'router', 'recur', 'look', 'experts') if name in us[most]]          # the others are products
            mine = [e for block in net.blocks for e in block.events(us[most], most) if any(e is x for x in themselves)]             # a recurrence always asks
            self.assertEqual(len(asked), len(mine), f'{most} rows')
            self.assertEqual(quiet.told()-before, 96*7*len(asked), f'{most} rows')

    def many_packets(self, mesh):
        if mesh.n == 4:                                 # a card has one head then, as of no real model: more packets are under way
            self.enterContext(patch.object(delta_chunk, 'FLAGS', 1024))

    def follow(self, name):
        """Chunks and steps behind each other in every order, and what the draft block proposes behind them."""
        toy, mesh = Toy(name), plain.whole(cards())
        self.addCleanup(mesh.close)
        soil(mesh)
        self.many_packets(mesh)
        a, wide = toy.answers, 64*mesh.n
        net = plain.graph(self, PLAIN).Mistral5.of(toy.model, chunks=(wide,), brought=0)(mesh, toy.weights, storage(mesh, 3))
        rows, begin, watch = {most: Rows(mesh, most) for most in (8, 32, wide)}, [0, *a['ends'].tolist()], Watch(self, toy, mesh, net)
        head, keep = toy.weights.values('draft.head'), net.drafts.note

        def note(e, h, rows):                           # the last rows of the trunk, of a step and of a chunk
            watch.note('last', h, False)
            return keep(e, h, rows)
        net.drafts.note = note
        # The rows of the program, and slot, text, first row and number of rows of every run, and of others behind them that are taken back
        for most, runs in ((wide, [(0, 0, 0, 64, 0)]), (32, [(0, 0, 64, 10, 2)]), (wide, [(2, 1, 0, 43, 0)]), (8, [(2, 1, 43, 3, 0), (0, 0, 74, 1, 1)]),
                           (wide, [(1, 0, 0, 32, 0)]), (32, [(1, 0, 32, 28, 4)]), (8, [(1, 0, 60, 4, 3)]), (wide, [(1, 0, 64, 32, 0)]),
                           (8, [(1, 0, 96, 3, 0)])):
            watch.at = np.array([r for _, text, first, n, wrong in runs for r in [*range(begin[text]+first, begin[text]+first+n), *[-1]*wrong]])
            # Behind the last chunk of a prompt nobody knows the next token yet: a step or the drafts bring it.
            made = [Run(slot, first, a['ids'][begin[text]+first:][:n].tolist()+[7]*wrong, after=int(a['ids'][begin[text]+first+n]) if slot == 1 else None)
                    for slot, text, first, n, wrong in runs]
            rows[most].send(made)
            watch.far.pop('last', None)
            if most > 32:
                net.feed(rows[most], made)
                for _ in net.prefill(rows[most]):
                    pass
                (slot, text, first, n, _), = runs                               # and what the head gets of it, without another step
                rows[8].send([Run(slot, first+n-1, [0])])
                tail = off(plain.read(mesh, net.tail(rows[8], rows[most]))[0, 0, :1], a['last'][begin[text]+first+n-1][None])[0]
                self.assertLess(tail, .04)
            else:
                net.step(rows[most])
                net.behind()
            print(f'{name}, {mesh.n} cards, {most} rows, (slot, text, first, rows, taken back) {runs}: last {watch.far["last"]:.4f}', flush=True)
            self.assertLess(watch.far['last'], .04, watch.far)
            last = [begin[text]+first+n-1 for _, text, first, n, _ in runs]
            rows[8].send([Run(slot, first+n, [int(a['ids'][r+1])]) for (slot, _, first, n, _), r in zip(runs, last)])
            for r, got in zip(last, mesh.read(net.draft(rows[8], toy.model.draft.depth))[0][0, 0]):
                want = a['draft.tokens'][r].tolist()
                print(f'behind row {r}: drafts {got.tolist()}, the reference {want}', flush=True)
                for d, (token, right) in enumerate(zip(got.astype(int).tolist(), want)):
                    if token != right:                  # it was nearly as likely, or the reference says it, too, if its rows are not quite the same
                        logits = a['draft.rows'][r, d] @ head
                        if not (a['draft.shaken'][r, :, :d+1] == got[:d+1]).all(1).any():
                            self.assertGreater(logits[token], logits[right]-1.5, f'behind row {r}, token {d}')
                        break                           # all that comes behind another token is different
        print(name, {part: round(error, 4) for part, error in watch.far.items()}, flush=True)

    def test_nano_drafts(self):
        self.follow('nano')

    def test_flash_drafts(self):
        self.follow('flash')

    def test_mxfp4_drafts(self):
        self.follow('nano-mxfp4')

    def long(self, name, **options):
        """A chunk whose parts have 64 rows on each card: on one card there are two of them, and the experts compute once for both. On several the
        cards divide the rows. All rows take the experts of the reference (Watch), so none can be far from it because of another choice."""
        toy, mesh = Toy(name), cards()
        self.mesh = mesh
        self.addCleanup(mesh.close)
        if options and mesh.n == 1:
            self.skipTest('it is about several cards')
        soil(mesh)
        self.many_packets(mesh)
        part, n, ids = 64*mesh.n, 99, toy.answers['ids'].tolist()
        kind, state = plain.graph(self, PLAIN).Mistral5.of(toy.model, chunks=(max(128, part),), part=part, together=1, brought=0, **options), storage(mesh, 3)
        state.beside = 1                                    # as for a server that takes images
        net = kind(mesh, toy.weights, state)
        self.addCleanup(net.close)
        self.assertEqual([[tuple(t.given.shape) for t in tables] for tables in net.tables.values()], [[(1, part+1, toy.model.hidden)]*2]*(mesh.n == 1))
        rows, runs = Rows(mesh, net.chunks[0]), [Run(1, 0, ids[:n], after=ids[n])]
        watch = Watch(self, toy, mesh, net, len(net.parts(rows)))
        watch.at = np.arange(n)
        for again in range(2):
            rows.send(runs)
            net.feed(rows, runs)
            pieces = len(list(net.prefill(rows)))+1
            got = np.concatenate([mesh.read(net.all(*p.out(net.last)))[0][0, 0] for p in net.parts(rows)])[:n]
            want = toy.answers['last'][:n]
            error = np.sqrt(np.square(got-want).mean(1)/np.square(want).mean(1))
            print(f'{name}, {mesh.n} cards, {len(net.parts(rows))} parts of {part} rows, {pieces} pieces, divided {net.by_rows}, '
                  f'whole matrices {any(b.whole for b in net.blocks)}, wired {net.wired}: '
                  f'rows off by {np.median(error):.4f}, the worst by {error.max():.4f}', flush=True)
            self.assertLess(error.max(), .04, watch.far)

    def test_nano_long(self):
        self.long('nano')

    def test_flash_long(self):
        self.long('flash')

    def test_mxfp4_long(self):
        self.long('nano-mxfp4')

    def test_nano_long_not_wired(self):
        self.long('nano', wired=False)

    def test_nano_long_split(self):
        """The cards have no room for the whole matrices of the feed-forward parts."""
        self.enterContext(patch.object(Cards, 'room', lambda cards: 0))
        self.long('nano')

    def in_ram(self):
        """From now on experts live in the RAM of the hosts, and there are few places for them."""
        def homes(mesh, weights, layers, *_, chunks=False, **__):
            most = min(32*layers[0][1].chosen, count := layers[0][1].experts)
            return tiers.Homes(mesh, [[] if mesh.n == 1 else range(0, count, 4)]*len(layers), most+(count+count//2 if chunks else 8), most,
                               tuple(i//2 if i % 2 == 0 else None for i in range(mesh.n)), count//2 if chunks else 0)
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.enterContext(patch.object(tiers, 'DMASegments', type('InGDDR', (InGDDR,), dict(cards=property(lambda _: self.mesh)))))
        self.enterContext(patch.object(tiers, 'homes', homes))

    def test_nano_long_ram(self):
        self.in_ram()
        self.long('nano')

    def test_nano_ram(self):
        """Steps, and some of the experts of a layer come while the one before computes. On one card the logits have the same bits as if all of them were always there."""
        toy, self.mesh = Toy('nano'), cards()
        mesh, made = self.mesh, []
        self.addCleanup(mesh.close)
        for ram in False, True:
            if ram:
                self.in_ram()
            net = Mistral5.of(toy.model, chunks=(), block=0, brought=0)(mesh, toy.weights, storage(mesh, 3))
            self.addCleanup(net.close)
            self.assertEqual([i for i, soon in enumerate(net.soon) if soon], [0, 2] if ram else [], 'M-M*EME: the last two blocks have experts')
            rows, out = {most: Rows(mesh, most) for most in (1, 8, 16, 32)}, []
            for most, runs, at in toy.steps():
                rows[most].send(runs)
                out.append(np.concatenate(list(plain.read(mesh, net.logits(net.step(rows[most])))[:, 0, :len(at)]), -1))
            made.append(out)
        homes = net.homes
        print(f'{homes.copied()} experts came, {homes.guessed()} of them before their layer', flush=True)
        if mesh.first == 0:
            self.assertGreater(homes.guessed(), 0)
        for i, (all_, ram) in enumerate(zip(*made)):
            self.assertLess(off(ram, all_)[0], .04, f'step {i}')
            if mesh.n == 1:
                np.testing.assert_array_equal(ram, all_, f'step {i}')


def table(rows):
    print('\n'.join('  '.join(f'{v:>{12 if i else 8}}' if isinstance(v, (str, int)) else f'{v:12.4f}' for i, v in enumerate(row)) for row in rows), flush=True)


class Parts(unittest.TestCase):
    """The parts of rapidtt/nn alone: this has to come before a test that puts others into the graph."""
    def small(self, name):
        toy, mesh = Toy(name), cards()
        self.addCleanup(mesh.close)
        soil(mesh)
        found = both(mesh, toy.model, toy.weights, lambda i: {k.split('.', 1)[1]: v for k, v in toy.answers.items() if k.startswith(f'{i}.')},
                     [range(64), range(100, 164), range(170, 215)])
        # Where another expert is chosen a row is far off. That is in how far both are from the reference.
        self.assertLess(max(max(line[2:4]) for lines in found.values() for line in lines), .02)

    def test_nano(self):
        self.small('nano')

    def test_flash(self):
        self.small('flash')

    def test_nano_release(self):
        """The released Nano. The reference has its weights, so the rounding of the set is in how far both are from it."""
        if not (NANO/'standard/index.json').exists():
            self.skipTest(f'no weights in {NANO}')
        mesh, spec = cards(), model.load(Path(__file__).resolve().parents[1]/'config/models/mistral-5-nano.json')
        self.addCleanup(mesh.close)
        soil(mesh)
        found = both(mesh, spec, Weights(NANO/'standard'), lambda i: dict(np.load(NANO/f'answers/block-{i:02d}.npz')),
                     [range(64*slot, 64*slot+64) for slot in range(3)])
        self.assertTrue(np.isfinite([line for lines in found.values() for line in lines]).all())


class Nano(unittest.TestCase):
    PRECISION, SECONDS = os.environ.get('RAPIDTT_SET', 'standard'), 240

    def setUp(self):
        if not (NANO/self.PRECISION/'index.json').exists() or not (NANO/'answers/texts.npz').exists():
            self.skipTest(f'no weights or answers in {NANO}')
        self.model = model.load(Path(__file__).resolve().parents[1]/'config/models/mistral-5-nano.json')
        self.weights, self.answers = Weights(NANO/self.PRECISION), dict(np.load(NANO/'answers/texts.npz'))
        self.mesh = plain.whole(cards())
        self.addCleanup(self.mesh.close)
        soil(self.mesh)

    def test_blocks(self):
        """Every part of the blocks whose answers are there, by itself: it gets what the reference gave it (64 rows of three texts). The reference
        has the weights of the release, so the rounding of the set is in what is printed. As many blocks as `SECONDS` allow."""
        mesh, graph, m, rows = self.mesh, plain.graph(self, PLAIN), self.model, Rows(self.mesh, 32)
        streams, lines = graph.Streams(mesh, m.hidden, eps=m.norm_eps), [('block', 'mixer', 'same experts', 'into', 'experts', 'ffn')]
        start = time.monotonic()
        for path in sorted((NANO/'answers').glob('block-*.npz')):
            if time.monotonic()-start > self.SECONDS:
                break
            i, block, made = int(path.stem[6:]), None, {}                   # the last one leaves the cards first
            name, a = f'layers.{i}', dict(np.load(path))
            block = graph.Block(mesh, self.weights, storage(mesh, 3), streams, name, m.layers[i], self.weights.values(name+'.streams'), m.norm_eps)
            if block.chosen:
                block.chosen.load()

            def line(part):
                x = np.zeros((mesh.per_host, 32, a[part].shape[1]), 'f')
                x[:, :len(at)] = a[part][at]
                return plain.line_of(mesh, x)

            def note(part, y):
                made.setdefault(part, []).append(plain.read(mesh, y)[0, 0, :len(at)])
                return y
            for first in range(0, 64, 10):
                n = min(10, 64-first)
                at = [64*t+first+i for t in range(3) for i in range(n)]
                rows.send([Run(t, first, [0]*n) for t in range(3)])
                note('mixer', mesh.sum(block.mixer.step(line('x'), rows), rows))
                parts = [block.up.step(line('y'))] if block.up else []
                if block.chosen:
                    c, z = block.chosen, line('z')
                    ids = plain.chosen_of(mesh, c.router.step(z, rows, c.experts), rows).ids
                    made.setdefault('same experts', []).append([len(set(x) & set(y))/len(x) for x, y in zip(ids, a['route_ids'][at])])
                    note('latent', c.into.step(z))
                    given = plain.table_of(mesh, plain.Chosen(a['route_ids'][at], a['route_share'][at]), c.experts, rows)
                    parts.append(c.norm.step(note('experts', mesh.sum(c.experts.step(line('latent'), given, rows), rows))))
                if parts:
                    note('ffn', mesh.sum(block.down.step(*parts), rows))
            order = np.argsort([64*t+first+i for first in range(0, 64, 10) for t in range(3) for i in range(min(10, 64-first))])
            far = {k: np.concatenate(v)[order] for k, v in made.items()}
            lines.append((i, *('' if k not in far else far[k].mean() if k == 'same experts' else off(far[k], a[k])[0]
                               for k in ('mixer', 'same experts', 'latent', 'experts', 'ffn'))))
            table(lines[:1]*(len(lines) == 2)+lines[-1:])
            # Experts in bfp4 are far from those of the release. What is not a number, or a wrong one, is much farther.
            for part, limit in dict(mixer=.05, latent=.01, experts=.3, ffn=.3).items():
                if part in far:
                    self.assertTrue(np.isfinite(far[part]).all(), f'{name}: {part}')
                    self.assertLess(off(far[part], a[part])[0], limit, f'{name}: {part}')

    def test_draft(self):
        """The draft block by itself. It gets the last rows of the trunk from the reference, the first 63 of three texts."""
        mesh, graph, m, a, rows = self.mesh, plain.graph(self, PLAIN), self.model, self.answers, Rows(self.mesh, 32)
        want, state = dict(np.load(NANO/'answers/draft.npz')), storage(mesh, 3)
        embed = graph.Embed(mesh, self.weights)
        draft = graph.Draft(mesh, self.weights, state, m.draft, embed, m.hidden, m.norm_eps)
        draft.block.chosen.load()
        kept, got, tokens, order = a['kept'].reshape(3, 64), [], [], []
        for first in range(0, 63, 10):
            n = min(10, 63-first)
            at = [(t, first+i) for t in range(3) for i in range(n)]
            rows.send([Run(t, first, a['ids'][kept[t, first+1:][:n]].tolist()) for t in range(3)])
            h = np.zeros((mesh.per_host, 32, m.hidden), 'f')
            h[:, :len(at)] = a['exact_rows'][[64*t+i for t, i in at]]
            s, lines = draft.streams.begin(draft.start(embed.step(rows), plain.line_of(mesh, h), rows), draft.block.reads)
            x, = draft.block.step(s, lines, rows, draft.last)
            got.append(plain.read(mesh, x)[0, 0, :len(at)])
            tokens += mesh.read(draft.head.pick(x))[0].ravel()[:len(at)].tolist()
            order += [64*t+i for t, i in at]
        error, worst = off(np.concatenate(got), want['out'][0, order])
        same = np.mean(np.array(tokens) == among(want['top'][0, a['kept'][order]], draft.head.vocabulary))
        print(f'draft: rows {error:.4f} from the reference, the worst one {worst:.4f}, same first {same:.4f} of {len(order)}', flush=True)
        self.assertLess(error, .3)
        self.assertGreater(same, .85)

    def test_texts(self):
        """The next tokens of eight short texts and a long one, as the release has them (its rounding included), and those that the draft block
        proposes. The short ones go in steps, some at a time, the long one in chunks, if all parts take them: its attention picks its 2,048
        positions."""
        start, mesh, a, chunk = time.monotonic(), self.mesh, self.answers, 128 if {*PLAIN} == {*plain.REAL} else 32
        net = plain.graph(self, PLAIN).Mistral5.of(self.model, chunks=(chunk,) if chunk > 32 else (), brought=0)(mesh, self.weights, storage(mesh, 9, 8192))
        print(f'loaded in {time.monotonic()-start:.0f} s', flush=True)
        rows, ids, begin = {most: Rows(mesh, most) for most in (8, 32, chunk)}, a['ids'], [0, *a['ends'].tolist()]
        first, log, following, drafts = np.zeros(len(ids), int), np.zeros((len(ids), a['release_top'].shape[1])), np.zeros(len(ids)), {}

        def feed(most, runs):
            """runs: (text, first row, rows)"""
            start, at = time.monotonic(), np.array([begin[t]+f+i for t, f, n in runs for i in range(n)])
            made = [Run(t, f, ids[begin[t]+f:][:n].tolist(), after=int(ids[begin[t]+f+n]) if f+n < begin[t+1]-begin[t] else None)
                    for t, f, n in runs]
            rows[most].send(made)
            if most > 32:
                net.feed(rows[most], made)
                for _ in net.prefill(rows[most]):
                    pass
                part, = net.parts(rows[most])
                logits = net.head.chunk(net.all(*part.out(net.last)))           # what the last norm gave: the engine does not read it
            else:
                logits = net.logits(net.step(rows[most]))
                net.behind()
            logits = np.concatenate(list(plain.read(mesh, logits)[:, 0, :len(at)]), -1)[:, :self.model.vocab]
            top = logits.max(-1, keepdims=True)
            all_ = top[:, 0]+np.log(np.exp(logits-top).sum(-1, dtype='d'))
            first[at], log[at] = logits.argmax(-1), np.take_along_axis(logits, a['release_top'][at], 1)-all_[:, None]
            following[at] = logits[np.arange(len(at)), np.append(ids, 0)[at+1]]-all_
            # Behind the last row of every run: the token after it is known
            asked = [(t, f+n) for t, f, n in runs if f+n < begin[t+1]-begin[t]]
            if asked:
                rows[8].send([Run(t, p, [int(ids[begin[t]+p])]) for t, p in asked])
                drafts.update(zip((begin[t]+p for t, p in asked), mesh.read(net.draft(rows[8], self.model.draft.depth))[0][0, 0].tolist()))
            print(f'{len(at)} rows of {len(runs)} texts, {time.monotonic()-start:.2f} s', flush=True)
        sizes, fed = np.diff(begin).tolist(), [0]*8
        while any(f < n for f, n in zip(fed, sizes)):   # up to 12 rows of a text at a time, as many texts as fit
            runs, room = [], 32
            for t in range(8):
                if n := min(12, sizes[t]-fed[t], room):
                    runs.append((t, fed[t], n))
                    fed[t], room = fed[t]+n, room-n
            feed(32, runs)
        long = 2016 if SEE else sizes[8]                # with room for the drafts below the budget of 2,048
        for f in range(0, long, chunk):
            feed(chunk, [(8, f, min(chunk, long-f))])
        p = (a['release_logits']-a['release_all'][:, None]).astype('d')
        rest = [np.clip(1-np.exp(x).sum(1), 1e-9, 1) for x in (p, log)]     # the tokens behind the 64 likeliest count as one
        far = (np.exp(p)*(p-log)).sum(1)+rest[0]*np.log(rest[0]/rest[1])
        same, lines, short = first == a['release_top'][:, 0], [('text', 'tokens', 'same first', 'KL', 'loss')], begin[8]
        for t, (b, e) in enumerate(zip(begin, [*begin[1:-1], begin[8]+long])):
            lines.append((t, e-b, same[b:e].mean(), far[b:e].mean(), -following[b:e-1].mean()))
        table([*lines, ('short', short, same[:short].mean(), far[:short].mean(), '')])
        # A proposal is right if the model takes the same token. For the later ones the text has to go on like the proposals before them.
        reference = among(np.load(NANO/'answers/draft.npz')['top'], net.drafts.head.vocabulary)
        for d in range(self.model.draft.depth):
            some = [(r, found) for r, found in drafts.items() if r+d < begin[8]+long and all(ids[r+i+1] == found[i] for i in range(d))]
            right, same_ = ([f(r, found) for r, found in some] for f in (lambda r, found: first[r+d] == found[d],
                                                                          lambda r, found: reference[d, r-1] == found[d]))
            print(f'drafts, token {d+1}: {np.mean(right):.3f} of {len(right)} are right, {np.mean(same_):.3f} are those of the reference', flush=True)
        self.assertGreater(same[:short].mean(), .9)
        self.assertLess(far[:short].mean(), .05)


if __name__ == '__main__':
    unittest.main()
