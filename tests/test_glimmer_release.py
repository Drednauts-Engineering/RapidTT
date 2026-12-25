"""Muse Glimmer 1.5 with its weights on the cards: against the answers of the official code to nine texts, and where the time of a step and of a
chunk goes.

    bin/rapidtt python -m tests.on_cards tests.test_glimmer_release.Answers.test_standard

It needs a converted set on the host (tools/convert), and beside the sets answers/texts.npz: `ids` of all texts, their `ends`, and for every
position the numbers and the logits of the 20 best tokens, `top` and `logits`, and the logsumexp of all logits, `all`."""
from collections import Counter
from dataclasses import replace
import json
import time
import unittest
from unittest import mock

import numpy as np

from tools import measure           # before the model is made
from rapidtt import vision
from rapidtt.engine import Sequence
from rapidtt.nets.glimmer import Glimmer
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.nn.weights import Weights
from rapidtt.paged_kv import PAGE_TOKENS
from rapidtt.ports import Ports
from rapidtt.spec import MACHINE
from tests import texts
from tests.nn_glimmer import OFFICIAL
from tests.on_cards import cards
from tests.test_nn_glimmer import link

HOME = MACHINE.weights/'muse-glimmer-1.5'
ENDS = 200001, 200008               # <|end_of_text|> and <|eot|>, the end of a turn: generation_config.json


def divergence(got, top, logits, whole):
    """Of every row, the KL from the official distribution to that of the logits `got`: over its 20 best tokens, and all others as one."""
    best = got.max(-1, keepdims=True)
    p, q = logits-whole[:, None], np.take_along_axis(got, top, -1)-best-np.log(np.exp(got-best).sum(-1, keepdims=True, dtype=float))
    rest = [np.log(np.clip(1-np.exp(a).sum(-1), 1e-9, 1)) for a in (p, q)]
    return (np.exp(p)*(p-q)).sum(-1)+np.exp(rest[0])*(rest[0]-rest[1])


class Release(unittest.TestCase):
    chunks, pool = (), 1 << 16      # rows of the chunks, positions of all sequences

    def engine(self, level, model=replace(OFFICIAL, draft=None)):
        self.cards, start = cards(trace_bytes=256 << 20), time.monotonic()
        self.addCleanup(self.cards.close)
        net = type('Release', (Glimmer,), dict(model=model, vocab=model.vocab, context=model.context, chunks=self.chunks))
        weights = Weights(HOME/level)
        print(f'{level} of this host: {weights.about["formats"]}, rounding: {weights.about.get("rounding", "nearest")}', flush=True)
        e = StepEngine(self.cards, link(self.cards), net, weights, slots=8, pool_tokens=self.pool)
        self.addCleanup(e.close)
        print(f'{level}, {self.cards.n} cards: weights and {len(e.programs)} programs in {time.monotonic()-start:.1f} s', flush=True)
        return e

    def tails(self, e, places=9):
        """What comes behind a prompt: what its last chunk says (Net.tail), against a step for the last token behind a chunk for all others. For the first
        so many tokens of each text, and so many of these numbers."""
        answers, first, found, ms = dict(np.load(HOME/'answers/texts.npz')), 0, [], []
        feeder, s = Chunks(e), Sequence()
        e.reserve([s])
        slot = e.slots[s]
        e.paged_kv.allocate_for_slot(slot, 1 << 14)

        def read(ids):
            del s.tokens[:]
            while (at := len(s.tokens)) < len(ids):
                n = feeder.best(len(ids)-at, at)
                for _ in feeder.run_chunk(ids, at, n, slot=slot):
                    pass
                s.tokens.extend(ids[at:at+n])

        def off(logits, row):
            row = slice(row, row+1)
            return logits.argmax() == answers['top'][row, 0].item(), divergence(logits, *(answers[name][row] for name in ('top', 'logits', 'all'))).item()
        for end in answers['ends'].tolist():
            ids = answers['ids'][first:end].tolist()
            for n in np.unique(np.linspace(65, min(len(ids), 6000), 9).astype(int))[-places:].tolist():
                read(ids[:n])
                e.drain()
                begin = time.monotonic()
                e.tail(s, [1.])
                e.end()
                ms.append(1e3*(time.monotonic()-begin))
                tail = off(e.logits([0]), first+n-1)
                read(ids[:n-1])
                found.append((*tail, *off(e.run([s], [[ids[n-1]]], True, full=True), first+n-1)))
            first = end
        e.paged_kv.free_slot(slot)
        e.retire([s])
        right, kl, right_, kl_ = np.array(found).T
        print(json.dumps(dict(cards=self.cards.n, prompts=len(found), tail=dict(same=round(right.mean(), 3), kl=round(kl.mean(), 5), worst=round(kl.max(), 4)),
                              step=dict(same=round(right_.mean(), 3), kl=round(kl_.mean(), 5), worst=round(kl_.max(), 4)), ms=round(np.median(ms), 2),
                              ms_of_a_step=round(e.step_ms['logits'][1], 2))), flush=True)
        self.assertLessEqual(right_.sum()-right.sum(), max(1, .04*len(right)))
        self.assertLess(kl.mean(), 1.5*kl_.mean()+.01)


class Answers(Release):
    """The same first choice as the official code, and close to its distribution, at every position of texts that go in 32 rows at a time, and once
    more in 8: that is another program, and on four cards another way to divide a product than on one."""
    steps = 32, 8

    def behind(self, rows):
        """How many rows of a text go in chunks before that, for each time that it is read."""
        return 0,

    def on(self, level):
        e, answers, first, same, kl = self.engine(level), dict(np.load(HOME/'answers/texts.npz')), 0, {n: [] for n in self.steps}, {n: [] for n in self.steps}

        def say(what, n, some):
            print(json.dumps(dict(what=what, level=level, cards=self.cards.n, rows=n, positions=len(same[n][some]), same=round(np.mean(same[n][some]), 4),
                                  kl=round(np.mean(kl[n][some]), 5))), flush=True)
        for i, end in enumerate(answers['ends'].tolist()):
            ids = answers['ids'][first:end].tolist()
            for behind, n in ((behind, n) for behind in self.behind(len(ids)) for n in self.steps):
                s, begun = Sequence(), len(same[n])
                e.reserve([s])
                e.paged_kv.allocate_for_slot(e.slots[s], len(ids))
                for at in range(0, behind, max(e.chunk_rows, default=1)):           # also where steps would be faster
                    fill = min(behind-at, max(e.chunk_rows))
                    for _ in Chunks(e).run_chunk(ids, at, fill, slot=e.slots[s]):
                        pass
                    s.tokens.extend(ids[at:at+fill])
                for at in range(first+behind, end, n):
                    got, rows = e.run([s], [ids[at-first:at-first+n]], True, full=True), slice(at, min(at+n, end))
                    same[n] += (np.array(e.last_ids) == answers['top'][rows, 0]).tolist()
                    kl[n] += divergence(got, *(answers[name][rows] for name in ('top', 'logits', 'all'))).tolist()
                e.paged_kv.free_slot(e.slots[s])
                e.retire([s])
                say(f'text {i} behind {behind} rows of chunks', n, slice(begun, None))
                if len(ids) > 2048 > behind:
                    say(f'text {i} where the window is full', n, slice(begun+2048-behind, None))
            first = end
        for n in self.steps:
            say('all texts', n, slice(None))
        self.assertLess(np.ptp([np.mean(a) for a in kl.values()]), .001)
        return min(np.mean(a) for a in same.values())

    def test_standard(self):
        self.on('standard')

    def test_high(self):
        self.assertGreaterEqual(self.on('high'), .97)


class Tails(Release):
    chunks = 640, 1920

    def test_tails(self):
        e = self.engine('standard')
        if not e.net.chunks:
            self.skipTest('no chunks on so many cards')
        self.tails(e)


class Continue(Release):
    """What the model itself answers to the prompts in answers/prompts.json (tests/reference/glimmer_drafts.py), up to eight together:
    512 tokens, or up to the end of its turn. One line of the log for each of them."""
    def on(self, level):
        e, prompts = self.engine(level), json.loads((HOME/'answers/prompts.json').read_text())
        said, sequences = {name: [] for name in prompts}, {name: Sequence() for name in prompts}
        e.reserve(sequences.values())
        for name, ids in prompts.items():
            s = sequences[name]
            e.paged_kv.allocate_for_slot(e.slots[s], len(ids)+512)
            for at in range(0, len(ids), 32):
                e.run([s], [ids[at:at+32]], True)
            said[name].append(e.last_ids[-1])
        start, steps = time.monotonic(), 0
        while some := [name for name, ids in said.items() if len(ids) < 512 and ids[-1] not in ENDS]:
            for name, token in zip(some, e.run([sequences[name] for name in some], [said[name][-1:] for name in some], True)):
                said[name].append(token)
            steps += 1
        print(f'{steps} steps in {time.monotonic()-start:.1f} s', flush=True)
        for name, ids in said.items():
            print('SAID', json.dumps(dict(name=name, level=level, prompt=prompts[name], ids=ids)), flush=True)

    def test_standard(self):
        self.on('standard')

    def test_high(self):
        self.on('high')


def steps(right, depth):
    """How many steps it takes to write a text whose every step verifies `depth` drafts, and wins one token more than are right. right: of
    the drafts behind every token of the text, how many are, from the first one on."""
    at = n = 0
    while at < len(right):
        at, n = at+min(right[at], depth)+1, n+1
    return n


class Drafts(Release):
    """What DFlash-2 drafts behind every token of texts that the model itself has written (answers/texts.json: what Continue has said).

    First against the reference, tests/reference/glimmer_dflash.py in FP32, from the residuals that a card with this set had. Its drafts
    are in answers/drafts.npz: `drafts` behind the token at `position` of the text `text`, of which `accepted` are what it says. With another set
    they would be others: `made_with` says which one it was. Then two lines for every text: how many of the 15 drafts behind every token are right,
    a hexadecimal digit for each, so that two ways to read the texts can be compared place by place; and the tokens that a step wins. When more
    sequences draft together, their blocks are shorter. What is wrong is said at the end, behind all numbers."""
    def test_standard(self):
        e, texts, slots, sequences = self.engine('standard', OFFICIAL), json.loads((HOME/'answers/texts.json').read_text()), [], []
        ids, begin = [t['prompt']+t['ids'] for t in texts], [len(t['prompt']) for t in texts]
        want = dict(np.load(HOME/'answers/drafts.npz'))
        for tokens in ids:
            sequences.append(s := Sequence())
            e.prefill([s], [tokens])
            slots.append(e.slots[s])
        for together, depth in (2, 15), (4, 7), (8, 3):
            drafts, start = [[] for _ in texts], time.monotonic()
            for i in range(max(map(len, ids))):
                some = [t for t, tokens in enumerate(ids) if begin[t]+i < len(tokens)-15]
                for now in (some[k:k+together] for k in range(0, len(some), together)):
                    for t, got in zip(now, e.draft_multi([(slots[t], begin[t]+i, ids[t][begin[t]+i]) for t in now], depth)):
                        drafts[t].append(got)
            print(f'{sum(map(len, drafts))} blocks of {depth+1} rows, {together} together, in {time.monotonic()-start:.1f} s', flush=True)
            right = []
            for tokens, n, got in zip(ids, begin, drafts):
                said = np.lib.stride_tricks.sliding_window_view(tokens[n+1:], depth)[:len(got)]
                right.append(np.cumprod(np.array(got) == said, 1).sum(1))
            if depth == 15:
                accepted, same = self.compare(want, begin, drafts, right)
                for t, r in zip(texts, right):
                    print('RIGHT', t['name'], ''.join(f'{n:x}' for n in r), flush=True)
            for name, some in (*((t['name'], [r]) for t, r in zip(texts, right)), ('all', right)):
                n = sum(map(len, some))
                won = {f'depth {d}': round(n/sum(steps(r, d) for r in some), 2) for d in (1, 2, 3, 5, 7, 11, 15) if d <= depth}
                print('WON', json.dumps(dict(name=name, cards=self.cards.n, rows=depth+1, places=n, **won)), flush=True)
        for k, depth in ((k, depth) for k in (1, 8) for depth in e.depths[k]):
            e._send_drafts(k, depth, [(slot, 100, 5) for slot in slots[:k]])
            measure.step(self.cards, f'standard, {depth} drafts for {k}', e.programs[k, 'draft', depth].replay, times=16)
        mine = json.loads((HOME/'standard/index.json').read_text())['about']
        self.assertEqual(str(want.get('made_with', 'nobody has said which')), json.dumps({k: mine[k] for k in ('formats', 'rounding')}),
                         'the reference is that of another set')
        self.assertLess(abs(accepted), .3)
        self.assertGreater(same, .9)

    def compare(self, want, begin, drafts, right):
        """How many more drafts are right than those of the reference, and how often the first one is the same."""
        places = [(t, position-begin[t]) for t, position in zip(want['text'].tolist(), want['position'].tolist())]
        got, accepted = np.array([drafts[t][i] for t, i in places]), np.array([right[t][i] for t, i in places])
        same = np.cumprod(got == want['drafts'], 1).sum(1)
        numbers = dict(accepted=accepted, by_the_reference=want['accepted'], as_many=accepted == want['accepted'],
                       **{f'the first {n} the same': same >= n for n in (1, 3, 7, 15)})
        print('REFERENCE', json.dumps(dict(places=len(got), **{k: round(float(a.mean()), 3) for k, a in numbers.items()})), flush=True)
        print('REFERENCE', accepted.tolist(), want['accepted'].tolist(), flush=True)
        return accepted.mean()-want['accepted'].mean(), (same >= 1).mean()


class Speculation(Release):
    """Tokens a second with drafts, for one user and for several at once, from the prompts in answers/prompts.json. Greedy: every user gets what
    the model says without drafts, as far as the programs for few rows and for many round alike."""
    def talk(self, prompts, tokens, depth):
        """The prompts go in, then every user gets so many tokens or a few more, with `depth` drafts in every step. Returns these, the steps, and
        the seconds that they took."""
        e, sequences, said = self.engine_, [Sequence() for _ in prompts], [[] for _ in prompts]
        e.reserve(sequences)
        for s, ids, mine in zip(sequences, prompts, said):
            e.paged_kv.allocate_for_slot(e.slots[s], len(ids)+tokens+32)
            for at in range(0, len(ids), 32):
                e.run([s], [ids[at:at+32]], True)
            mine.append(e.last_ids[-1])
        steps, start = 0, time.monotonic()
        while min(map(len, said)) <= tokens:
            drafts = e.draft_multi([(e.slots[s], len(s.tokens), mine[-1]) for s, mine in zip(sequences, said)], depth)
            ids = e.run(sequences, [[mine[-1], *d] for d, mine in zip(drafts, said)], True)
            for i, (s, d, mine) in enumerate(zip(sequences, drafts, said)):
                right = ids[i*(depth+1):][:depth+1]
                keep = 1+([a == b for a, b in zip(d, right)]+[False]).index(False)
                mine += right[:keep]
                del s.tokens[len(s.tokens)-depth-1+keep:]
            steps += 1
        seconds = time.monotonic()-start
        for s in sequences:
            e.paged_kv.free_slot(e.slots[s])
        e.retire(sequences)
        return [mine[1:] for mine in said], steps, seconds

    def on(self, level, tokens=192):
        self.engine_ = self.engine(level, OFFICIAL)
        prompts = json.loads((HOME/'answers/prompts.json').read_text())
        plain = {t['name']: t['ids'] for t in json.loads((HOME/'answers/texts.json').read_text())}
        for users, depth in ((k, depth) for k, depths in self.engine_.depths.items() for depth in depths):
            names, sums = list(prompts), np.zeros(3)
            for i in range(0, len(names), users):
                some = names[i:i+users]
                said, steps, seconds = self.talk([prompts[name] for name in some], tokens, depth)
                count = sum(map(len, said))
                same = [([a == b for a, b in zip([*plain[name][1:]], mine)]+[False]).index(False) for name, mine in zip(some, said)]
                sums += count, steps, seconds
                print('SAID', json.dumps(dict(users=users, depth=depth, names=some, tokens=count, steps=steps, ms=round(1e3*seconds/steps, 2),
                                              a_step=round(count/steps/users, 2), a_second=round(count/seconds, 1), like_without=same)), flush=True)
            print('SPEED', json.dumps(dict(level=level, cards=self.cards.n, users=users, depth=depth, ms=round(1e3*sums[2]/sums[1], 2),
                                           a_step=round(sums[0]/sums[1]/users, 2), a_second=round(sums[0]/sums[2], 1))), flush=True)

    def test_standard(self):
        self.on('standard')


class Far(Release):
    """Behind 70,000 tokens of a text, more than 2^16: what the model says does not depend on whether they came in chunks or in steps of 32 rows. These two
    have no kernel of the attention in common, and no official answers are that long."""
    chunks, pool = Glimmer.chunks, 40*PAGE_TOKENS

    def test_standard(self):
        e, both = self.engine('standard', OFFICIAL), [Sequence(), Sequence()]
        ids, before, most = texts.ids('code', 'muse-glimmer-1.5')[:70080].tolist(), 69952, e.chunk_rows[-1]
        e.reserve(both)
        for s in both:
            e.paged_kv.allocate_for_slot(e.slots[s], len(ids)+32)
        for at in range(0, before, most):
            for _ in Chunks(e).run_chunk(ids, at, min(before-at, most), slot=e.slots[both[0]]):
                pass
        both[0].tokens.extend(ids[:before])
        for at in range(0, before, 32):
            e.run(both[1:], [ids[at:at+32]], True)
        a, b = (np.concatenate([e.run([s], [ids[at:at+32]], True, full=True) for at in range(before, len(ids), 32)]).astype(float) for s in both)
        a, b = (x-np.logaddexp.reduce(x, 1, keepdims=True) for x in (a, b))
        kl, same = (np.exp(b)*(b-a)).sum(1), (a.argmax(1) == b.argmax(1)).mean()
        print(json.dumps(dict(what=f'{len(a)} rows behind {before} tokens in chunks and in steps', cards=self.cards.n, same=round(same, 4),
                              kl=round(kl.mean(), 5), most=round(kl.max(), 5), probability=round(np.exp(b.max(1)).mean(), 3))), flush=True)
        self.assertLess(kl.mean(), .02)                     # as far as the weights in 4 bits take the model away from the official one


class Times(Release):
    """All programs of a step and of a chunk (docs/measure.md), for the page of tools.measure.overview. The engine is that of the server, with chunks and drafts:
    they take L1 from the weights that the memory brings ahead."""
    chunks, pool = Glimmer.chunks, (1 << 17)+8192

    def steps(self, e, level, forms=((1, 1, False), (8, 1, False), (1, 8, True), (1, 16, True), (8, 4, True)), look=measure.step):
        """Every sequence has 3,000 tokens, so its window is full, and its rows are written again and again: what is in the KV does not change the time.
        forms: people, rows of each, and whether the cards make drafts before. look(cards, name, step): what to find out about it."""
        sequences, before = [Sequence() for _ in range(8)], 3000
        e.reserve(sequences)
        for s in sequences:
            e.paged_kv.allocate_for_slot(e.slots[s], before+32)
            s.tokens.extend([1000]*before)
        for n, rows, drafting in forms:
            some = sequences[:n]

            def step():
                drafts = e.draft_multi([(e.slots[s], before, 1000) for s in some], rows-1) if drafting else [[]]*n
                e.run(some, [[1000, *d] for d in drafts], True)
                for s in some:
                    del s.tokens[before:]
            look(self.cards, f'{level}, {n} x {rows} rows{", after their drafts"*drafting}', step)
        for s in sequences:
            e.paged_kv.free_slot(e.slots[s])
        e.retire(sequences)

    def parts(self, e, level, *places, few=False):
        """A chunk of a real text behind so many tokens of it, which the cards have read. few: the smaller chunk, too. For two seconds the cards do nothing
        else before: then their clock is as low as it gets."""
        s, ids, at = Sequence(), texts.ids('code', 'muse-glimmer-1.5').tolist(), 0
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], places[-1]+e.chunk_rows[-1])

        def chunk(first, n):
            for _ in Chunks(e).run_chunk(ids, first, n, slot=e.slots[s]):
                pass
        for first in places:
            for at in range(at, first, e.chunk_rows[-1]):
                chunk(at, min(first-at, e.chunk_rows[-1]))
            at = first
            for n in reversed(e.chunk_rows[0 if few else -1:]):
                e.drain()
                warm = int(2000/sum(e.programs[n, 'chunk'].ms))+1
                measure.step(self.cards, f'{level}, {measure.Chunk(n, first, "code")}', lambda: chunk(first, n), times=4, warm=warm)
        e.paged_kv.free_slot(e.slots[s])
        e.retire([s])

    def on(self, level, *places, steps=True, few=False):
        e = self.engine(level, OFFICIAL)
        if e.net.ahead:
            print(f'a ring of {e.net.ahead.size >> 10} KB', flush=True)
        if steps:
            self.steps(e, level)
        if places:
            self.parts(e, level, *places, few=few)

    def test_standard(self):
        self.on('standard', 0, 16384, 131072)

    def test_high(self):
        self.on('high', 0, 16384, 131072)

    def test_steps(self):
        self.on('standard')

    def test_flow(self):
        """Which buffers are empty or full when in a step, and who waits for them (tools/measure/flow.py): of one person and of eight."""
        e = self.engine('standard', OFFICIAL)

        def look(cards, name, step):
            step()
            with measure.flow(cards, name, e):
                for _ in range(round(12e3/e.step_ms['ids'][1])):
                    step()
        self.steps(e, 'standard', ((1, 1, False), (8, 1, False)), look)

    def test_chunks(self):
        self.on('standard', 0, 16384, 131072, steps=False)

    def test_small_chunks(self):
        self.on('standard', 0, 16384, steps=False, few=True)

    def beside_images(self):
        """An engine whose ring for the weights that the memory brings ahead leaves the L1 that the programs for images need, as in the server. It has none
        of these."""
        make = Ahead.__init__

        def less(ahead, cards, matrices, room):
            free = cards.tt.get_memory_view(cards.mesh, cards.tt.BufferType.L1).largest_contiguous_bytes_free_per_bank
            make(ahead, cards, matrices, room=min(room, free-int(vision.room(OFFICIAL.vision, cards.n)+4e3)))             # as vision.Encoder.beside
        with mock.patch.object(Ahead, '__init__', less):
            e = self.engine('standard', OFFICIAL)
        if e.net.ahead:
            print(f'a ring of {e.net.ahead.size >> 10} KB, and all matrices for chunks on every card: {e.net.apart}', flush=True)
        return e

    def test_server(self):
        """What a server has: the times, then the first token of an answer. The steps are first: a card that has just read has a lower clock for a second."""
        e = self.beside_images()
        self.steps(e, 'standard')
        self.parts(e, 'standard', 0, 16384, 131072)
        self.tails(e, 1)

    def test_beside_images(self):
        """To compare with test_steps: how much longer a step takes with that ring."""
        self.steps(self.beside_images(), 'beside images', ((1, 1, False), (8, 1, False), (1, 8, True), (8, 4, True)))

    def test_floors(self):
        """What the programs of a chunk need at least, at every place: --passes time,counters,lines, and on two hosts time,lines."""
        self.on('standard', 0, steps=False)


class Steady(Release):
    """Thousands of steps, as a server runs them for hours. None stands still, and each says what it has said the first time."""
    seconds = 90

    def test_standard(self):
        e, sequences, before, first, count = self.engine('standard', OFFICIAL), [Sequence() for _ in range(8)], 3000, {}, 0
        e.reserve(sequences)
        for s in sequences:
            e.paged_kv.allocate_for_slot(e.slots[s], before+32)
            s.tokens.extend([1000]*before)
        start = time.monotonic()
        while time.monotonic()-start < self.seconds:
            for n, rows in (1, 1), (8, 1), (1, 16), (8, 4):
                some = sequences[:n]
                drafts = e.draft_multi([(e.slots[s], before, 1000) for s in some], rows-1) if rows > 1 else [[]]*n
                said = drafts, list(e.run(some, [[1000, *d] for d in drafts], True))
                for s in some:
                    del s.tokens[before:]
                self.assertEqual(first.setdefault((n, rows), said), said, (n, rows, count))
                count += 1
        print(f'{count} steps in {time.monotonic()-start:.1f} s, all as the first ones', flush=True)


class Held:
    """Whether the firmware of the cards of this host holds the matrix unit back, as it can do for about a second when they have taken much current: then
    a word in the L1 of the cores is odd. It is read through the driver, beside TT-Metal and its queues, so that nobody waits for it."""
    WORD = 16                       # MEM_L1_ARC_FW_SCRATCH of TT-Metal

    def __init__(self, cards):
        tt, self.ports = cards.tt, []
        for i in range(cards.per_host):
            self.ports.append(Ports(tt, cards.mesh.get_device_id(tt.MeshCoordinate(*divmod(cards.first+i, cards.shape[1])))).__enter__())
        self.cores = [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(x, y)) for x, y in ((0, 0), (5, 4), (10, 9))]

    def look(self):
        """The word on three cores of every card."""
        return [[p._read(core.x, core.y, self.WORD) for core in self.cores] for p in self.ports]

    def close(self):
        for p in self.ports:
            p.__exit__()


class SteadyChunks(Release):
    """The same for chunks: few rows of a text and many, in the smaller program and in the larger one, and behind another chunk. Then a step says which
    words come next, and a block of drafts what it makes of what the chunk has left for it. Nobody reads anything between them, for that would wait until
    the cards are done: here the step is sent while the chunk is still under way, as in the server. If the answer is another one, the same step once
    more says whether the chunk has left something wrong, or only the step went wrong."""
    chunks, seconds = Glimmer.chunks, 90

    def test_standard(self):
        e, answers, first, count, wrong = self.engine('standard', OFFICIAL), dict(np.load(HOME/'answers/texts.npz')), {}, 0, []
        ends = [0, *answers['ends'].tolist()]
        texts, (least, most) = [answers['ids'][a:b].tolist() for a, b in zip(ends, ends[1:])], e.chunk_rows
        long = max(range(len(texts)), key=lambda t: len(texts[t]))
        ways = [(t, (len(ids)//64*32,)) for t, ids in enumerate(texts) if t != long]
        ways += [(long, fills) for fills in ((32,), (least,), (least+32,), (most,), (most, 64), (most, least))]
        held, looks = Held(self.cards), Counter()
        self.addCleanup(held.close)
        start = time.monotonic()
        while time.monotonic()-start < self.seconds:
            for text, fills in ways:
                ids, s = texts[text], Sequence()
                e.reserve([s])
                e.paged_kv.allocate_for_slot(e.slots[s], sum(fills)+64)
                for fill in fills:
                    for _ in Chunks(e).run_chunk(ids, len(s.tokens), fill, slot=e.slots[s]):
                        pass
                    s.tokens.extend(ids[len(s.tokens):][:fill])
                at = len(s.tokens)

                def step():
                    del s.tokens[at:]
                    try:
                        said = [round(float(x), 4) for x in e.run([s], [ids[at:at+32]], True, full=True).max(1)]
                        return said+e.last_ids+e.draft_multi([(e.slots[s], len(s.tokens), 1000)], 7)[0]
                    except FloatingPointError as exc:       # go on, to see how often that is
                        e.failed = s.failed = False
                        return [repr(exc)]
                before, said, behind = held.look(), step(), held.look()
                odd, bad = [any(word & 1 for card in look for word in card) for look in (before, behind)], False
                if first.setdefault((text, fills), said) != said or isinstance(said[0], str):
                    bad = True
                    wrong.append((count, text, fills))
                    print('OTHER', *wrong[-1], 'said', said[:3], 'the first time', first[text, fills][:3], 'the same step again', step()[:3],
                          'not finite:', self.broken(e, e.slots[s], at)[:6], 'held back:', before, behind, flush=True)
                elif count < 3 or any(odd) and sum(n for (*was, _), n in looks.items() if any(was)) < 5:
                    print('AS EVER', count, text, fills, 'held back:', before, behind, flush=True)
                looks[(*odd, bad)] += 1
                e.paged_kv.free_slot(e.slots[s])
                e.retire([s])
                count += 1
        print(f'{count} texts in {time.monotonic()-start:.1f} s, {len(wrong)} of them not as the first time. How often the matrix unit was held back '
              'before the step, behind it, and the answer was another one:', dict(looks), flush=True)
        self.assertFalse(wrong)

    def broken(self, e, slot, n):
        """Which keys and values of the first n positions are not finite: [(plane, card of this host, first row, last row, how many)]"""
        found, page = [], e.paged_kv.pages_of(slot)[0]
        for name, plane in e.storage.planes.items():
            for card, a in enumerate(self.cards.read(plane.tensor), self.cards.first):
                rows = np.flatnonzero(~np.isfinite(a[slot if len(a) == e.slot_count else page, :, :n]).all((0, 2)))
                if len(rows):
                    found.append((name, card, int(rows[0]), int(rows[-1]), len(rows)))
        return found


class Chunked(Answers, Drafts):
    """All of that behind chunks, which read for the draft model, too. Of the texts with an official answer the first half goes in chunks, and of
    the long one once more all but the end."""
    chunks = Glimmer.chunks

    def engine(self, level, model=OFFICIAL):
        return super().engine(level, OFFICIAL)

    def behind(self, rows):
        return (rows//64*32, 4096) if rows > 4096 else (rows//64*32,)

    test_drafts = Drafts.test_standard


if __name__ == '__main__':
    unittest.main()
