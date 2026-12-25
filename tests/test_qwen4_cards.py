"""Qwen4-35B-A3B with the weights of its release on cards, against the official answers:

    bin/rapidtt python -m tests.on_cards tests.test_qwen4_cards                                      # or --cards 2, or on the four cards of two hosts

Where the weights are on a host (MACHINE.weights), or in QWEN4_FILES, the folder qwen4-35b-a3b has the sets of tools/convert/qwen4.py, the
table of the n-grams and the answers of tests/reference/qwen4_answers.py. The set is `standard`, or with --model qwen4-35b-a3b --precision LEVEL
that of the level. QWEN4_SET is the name of another one.
With QWEN4_LAYERS the model has only its first layers: with 4 of them it runs on a simulator, too. QWEN4_BLOCK: how deep the draft goes, 4 if it is not given."""
from dataclasses import replace
import os
from pathlib import Path
import random
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.qwen4 import Qwen4
from rapidtt.nn.rows import Rows
from rapidtt.spec import ACTIVE, CONFIG, MACHINE
from rapidtt.spec.model import load
from tests.on_cards import cards, soil
from tools import measure                       # it has to see which line sends which program

FILES, SET = Path(os.environ.get('QWEN4_FILES', MACHINE.weights/'qwen4-35b-a3b')), os.environ.get('QWEN4_SET') or (
    ACTIVE['precision'] if ACTIVE['model'].startswith('qwen4') else 'standard')
TEXTS, LAYERS, BLOCK = range(8), int(os.environ.get('QWEN4_LAYERS', 0)), int(os.environ.get('QWEN4_BLOCK', 4))


def model(layers=0):
    spec = load(CONFIG/'models/qwen4-35b-a3b.json')
    return replace(spec, layers=spec.layers[:layers or len(spec.layers)])


@unittest.skipUnless(FILES.exists(), 'the released weights')
class Layers(unittest.TestCase):
    """One part after the other against NumPy with the same weights."""
    def both(self, layers, chunks=()):
        from rapidtt.nets.ngrams import NGrams
        from rapidtt.nn.weights import Weights
        from tests.qwen4_plain import Both
        from tests.reference.qwen4 import Model, Set
        from tests.reference.qwen4_answers import Answers
        spec = model(layers)
        exact, answers = Model(Set(FILES/SET, FILES/'ngrams'), spec), Answers(FILES/'answers')
        table, mesh = NGrams(FILES/'ngrams', exact.hash), cards(ring=Qwen4.ring)
        self.addCleanup(table.close), self.addCleanup(mesh.close)
        soil(mesh)
        return Both(self, mesh, Qwen4.of(spec, table, block=0, chunks=chunks), Weights(FILES/SET), exact), answers.ids(1), answers.ids(3)

    def test_layers(self):
        """The first four, which have all kinds of parts."""
        both, a, b = self.both(LAYERS or 4)
        both.step(8, (0, 0, a[:5]), (1, 0, b[:3]))
        both.step(1, (0, 5, a[5:6]))
        both.step(32, (0, 6, a[6:20]), (1, 3, b[3:21]))
        both.step(32, (1, 21, b[21:53]))

    def test_chunks(self):
        """A chunk of full size, with the experts of the reference and with its own, and a step behind each."""
        both, a, b = self.both(LAYERS or 4, chunks=(512, 2048))
        many = np.concatenate([a, b, a, b, a, b, a, b])
        both.chunk(2048, 0, 0, many[:2048], after=int(many[2048]))
        both.step(8, (0, 2048, many[2048:2053]))
        both.chunk(2048, 1, 0, many[100:2100], own=True)
        both.step(32, (1, 2000, many[2100:2110]))
        both.chunk(512, 2, 0, many[:500], own=True)
        both.step(8, (2, 500, many[500:503]))

    def test_whole(self):
        """All layers: how the errors of the parts add up."""
        both, a, b = self.both(0)
        both.step(32, (0, 0, a[:32]), part=1, end=1)
        both.step(32, (0, 32, a[32:48]), (1, 0, b[:16]), part=1, end=1)


@unittest.skipUnless(FILES.exists(), 'the released weights')
class Released(unittest.TestCase):
    chunks, traces, pool = (), Qwen4.trace_bytes, 1 << 17

    @classmethod
    def setUpClass(cls):
        from rapidtt.link import Alone
        from rapidtt.nets.ngrams import NGrams
        from rapidtt.nn.engine import StepEngine
        from rapidtt.nn.link import MeshLink
        from rapidtt.nn.weights import Weights
        from rapidtt.spec.ngram import derive
        spec, start = model(LAYERS), time.monotonic()
        cls.mesh = cards(trace_bytes=cls.traces, ring=Qwen4.ring)
        cls.addClassCleanup(cls.mesh.close)
        cls.table = NGrams(FILES/'ngrams', derive(spec), load='RAPIDTT_SIMULATED' not in os.environ)
        cls.addClassCleanup(cls.table.close)
        link = MeshLink(cls.mesh, None, None) if cls.mesh.hosts > 1 else Alone()
        cls.engine = StepEngine(cls.mesh, link, Qwen4.of(spec, cls.table, block=BLOCK, chunks=cls.chunks), Weights(FILES/SET), slots=8,
                                pool_tokens=cls.pool)
        cls.addClassCleanup(cls.engine.close)
        tt, e = cls.mesh.tt, cls.engine
        traces, memory = (tt.get_memory_view(cls.mesh.mesh, kind) for kind in (tt.BufferType.TRACE, tt.BufferType.DRAM))
        print(f'{cls.mesh.n} cards, {len(spec.layers)} layers: loaded and recorded in {time.monotonic()-start:.0f} s. {len(e.programs)} programs, whose recordings '
              f'take {traces.total_bytes_allocated_per_bank*traces.num_banks >> 20} MiB. {memory.total_bytes_free_per_bank*memory.num_banks >> 20} MiB of GDDR are free', flush=True)
        print('ms of a step by its rows:', {kind: [round(ms, 2) for ms in e.step_ms[kind]] for kind in ('ids', 'logits')}, flush=True)

    def sequence(self, room):
        from rapidtt.engine import Sequence
        s = Sequence()
        self.engine.reserve([s])
        self.engine.paged_kv.allocate_for_slot(self.engine.slots[s], room)
        self.addCleanup(self.leave, s)
        return s

    def leave(self, s):
        if s in self.engine.slots:
            self.engine.paged_kv.free_slot(self.engine.slots[s])
            self.engine.retire([s])

    def compare(self, answers, text, logits, first=0):
        """On two hosts one can take many seconds longer for this. Its cards would wait for so long in the next step, and those of the other one give up
        after 15 s."""
        found = answers.compare(text, logits, first)
        self.mesh.meet()
        return found

    def test_answers(self):
        """The likeliest next token of every row, and how far the distributions are apart."""
        from tests.reference.qwen4_answers import Answers
        answers, all_ = Answers(FILES/'answers'), []
        for text in TEXTS:
            ids = answers.ids(text).tolist()
            s = self.sequence(len(ids))
            logits = np.concatenate([self.engine.run([s], [ids[i:i+32]], True, full=True) for i in range(0, len(ids), 32)])
            self.leave(s)
            found = self.compare(answers, text, logits)
            all_.append(found)
            print(f'{answers.names[text]:18s} {len(ids):5d} rows: the same first choice in {100*found["top1"]:.1f} %, KL {found["kl"]:.4f}', flush=True)
        first, kls = (np.concatenate([f[k] for f in all_]) for k in ('first', 'kls'))
        print(f'all {len(first)} rows: {100*first.mean():.2f} %, KL {kls.mean():.4f}', flush=True)
        if not LAYERS:
            self.assertGreater(first.mean(), .88 if SET.startswith('standard') else .93)

    def test_picks(self):
        """The words that the cards choose against the logits of the same rows (nn/head.py), one row and eight at a time."""
        from tests.reference.qwen4_answers import Answers
        e, answers, other, count = self.engine, Answers(FILES/'answers'), 0, 0
        for text in TEXTS:
            ids = answers.ids(text)[:200].tolist()
            s = self.sequence(len(ids))
            for at, rows in [(i, 1) for i in range(40)]+[(i, 8) for i in range(40, len(ids), 8)]:
                found = e.run([s], [ids[at:at+rows]], True, full=True).argmax(1)
                del s.tokens[at:]
                other += (np.array(e.run([s], [ids[at:at+rows]], True)) != found).sum()
                count += len(found)
            self.leave(s)
        print(f'{count} rows: another word than that with the largest logit in {other}', flush=True)
        self.assertEqual(other, 0)

    def host(self, name, run, times):
        """What the host does in a step, by its own clock. While it waits for the cards it reads."""
        e, spent = self.engine, {}
        width = next(p for (n, kind), p in e.programs.items() if kind == 'ids')

        def timed(what, call):
            def f(*args, **kw):
                start = time.perf_counter()
                try:
                    return call(*args, **kw)
                finally:
                    spent[what] = spent.get(what, 0)+time.perf_counter()-start
            return f
        with patch.object(e.net.table, 'rows_of', timed('n-grams from the table', e.net.table.rows_of)), patch.object(e.net, 'feed', timed('feed, all of it', e.net.feed)), \
                patch.object(Rows, 'send', timed('the table of the rows', Rows.send)), patch.object(type(width), 'replay', timed('replay', type(width).replay)), \
                patch.object(self.mesh, 'read_all', timed('read, with the wait', self.mesh.read_all)):
            start = time.perf_counter()
            for _ in range(times):
                run()
            whole = time.perf_counter()-start
        print(f'{name}, the host, us a step: all {1e6*whole/times:.0f};', ', '.join(f'{what} {1e6*s/times:.0f}' for what, s in spent.items()), flush=True)

    def test_drafts(self):
        """Greedy answers to the beginning of some texts, with and without the draft layer: how many tokens a step gives, and its time."""
        from tests.reference.qwen4_answers import Answers
        e, answers, few = self.engine, Answers(FILES/'answers'), 'RAPIDTT_SIMULATED' in os.environ
        count, begin, skip = (6, 8, 0) if few else (200, 96, 3)         # the first rounds wait for more than the others
        for (k, kind, *depth), program in e.programs.items():
            if kind == 'draft':
                print(f'{depth[0]} drafts for each of {k}: {sum(program.ms):.2f} ms', flush=True)
        for text in (0, 1, 3) if e.draft_block else ():
            prompt, made, ms, rounds = answers.ids(text)[:begin].tolist(), [], [], 0
            for depth in 0, e.draft_block:
                s = self.sequence(len(prompt)+count+8)
                for i in range(0, begin-1, 32):
                    e.run([s], [prompt[:-1][i:i+32]], False)
                out, last = [], prompt[-1]
                for turn in range(skip+count):
                    if turn == skip:
                        start, first = time.monotonic(), len(out)
                    n = len(s.tokens)
                    ahead = e.draft_multi([(e.slots[s], n, last)], depth)[0] if depth else []
                    ids = e.run([s], [[last, *ahead]], True)
                    right = next((i for i, (a, b) in enumerate(zip(ahead, ids)) if a != b), len(ahead))
                    del s.tokens[n+1+right:]
                    out += ids[:right+1]
                    last = out[-1]
                    if len(out) >= count:
                        break
                ms.append(1e3*(time.monotonic()-start)/(len(out)-first)), made.append(out)
                rounds = turn+1-skip
                self.leave(s)
            same = next((i for i, (a, b) in enumerate(zip(*made)) if a != b), min(map(len, made)))
            print(f'{answers.names[text]:12s} {self.mesh.n} cards: {ms[0]:.2f} ms a token alone, {ms[1]:.2f} with drafts of {e.draft_block}: {ms[0]/ms[1]:.2f} '
                  f'times as fast. {(len(made[1])-first)/rounds:.2f} tokens a step of {ms[1]*(len(made[1])-first)/rounds:.2f} ms. The same for {same} tokens', flush=True)

    def crowd(self, rng, texts, steps=16):
        """Steps of up to eight people who come and go, as nn/driver.py makes them: [[slot, position, tokens, how many of these stay]], None: he leaves."""
        people, free, out = {}, list(range(8)), []                      # slot -> [text, tokens of his prompt, position]
        for _ in range(steps):
            step, rows = [], 32
            while free and (len(people) < 3 or rng.random() < .35):
                text, n = rng.choice(texts), rng.randrange(33, 72)
                first = rng.randrange(len(text)-n-60)
                people[free.pop(rng.randrange(len(free)))] = [text[first:first+n+60], n, 0]
            for slot, (text, n, at) in list(people.items()):            # an answer: a token, and drafts of which some are right
                if at >= n and rows > 12:
                    m = rng.randrange(1, 6)
                    stay = rng.randrange(1, m+1) if at < n+40 else None
                    step.append((slot, at, text[at:at+m], stay))
                    rows -= m
                    people[slot][2] += stay or 0
                    if stay is None:
                        del people[slot]
                        free.append(slot)
            reading = [slot for slot, (_, n, at) in people.items() if at < n and slot not in [who for who, *_ in step]]
            for i, slot in enumerate(reading):                          # and prompts, in the rows that are left
                text, n, at = people[slot]
                if m := min(n-at, rows if i+1 == len(reading) else max(1, rows//(len(reading)-i))):
                    step.append((slot, at, text[at:at+m], m))
                    rows -= m
                    people[slot][2] += m
            out.append(step)
        return out

    def test_twice(self):
        """People who come and go get the same words when all of it is done again. A core that goes on before all has come that it has asked for takes what others
        have left in its L1. So it was in the linear attention with eight rows of one person or more: 36 of 103 rounds were not the same (kernels/nn_room.hpp)."""
        from rapidtt.engine import Sequence
        from tests.reference.qwen4_answers import Answers
        e, rng, answers = self.engine, random.Random(5), Answers(FILES/'answers')
        texts, few = [ids for t in TEXTS if len(ids := answers.ids(t).tolist()) > 200], 'RAPIDTT_SIMULATED' in os.environ

        def play(steps):
            people, words = {}, []
            for step in steps:
                for slot, at, _, _ in step:
                    if not at:
                        people[slot] = Sequence()
                        e.reserve([people[slot]], preferred={people[slot]: slot})
                        e.paged_kv.allocate_for_slot(slot, 256)
                words.append(e.run([people[slot] for slot, *_ in step], [tokens for _, _, tokens, _ in step], True))
                for slot, at, _, stay in step:
                    if stay is None:
                        self.leave(people.pop(slot))
                    else:
                        del people[slot].tokens[at+stay:]
            for s in people.values():
                self.leave(s)
            return words
        rounds, other, end = 0, 0, time.monotonic()+60
        while rounds < 2 if few else time.monotonic() < end:
            steps = self.crowd(rng, texts, 4 if few else 16)
            a, b = play(steps), play(steps)
            rounds, other = rounds+1, other+(a != b)
            if a != b:
                i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                print('not the same words from step', i, 'on:', [(slot, at, len(tokens)) for slot, at, tokens, _ in steps[i]], flush=True)
        print(f'{other} of {rounds} rounds were not the same', flush=True)
        self.assertEqual(other, 0)

    def test_steps(self):
        """Where the time of a step goes: one user with one row and with five, eight with one and with four, behind 256 positions. Each goes along
        a text of its own, again and again: how long the experts take depends on how many the rows choose. And how long the host takes for
        steps in a row."""
        from tests.reference.qwen4_answers import Answers
        e, answers, few = self.engine, Answers(FILES/'answers'), 'RAPIDTT_SIMULATED' in os.environ
        users = [(self.sequence(4096), np.resize(answers.ids(text), 4096).tolist()) for text in TEXTS]

        def go_on(some, rows, predict=True):
            e.run([s for s, _ in some], [text[len(s.tokens):len(s.tokens)+rows] for s, text in some], predict)
        for user in users:
            for _ in range(1 if few else 8):
                go_on([user], 32, False)
        for some, rows in (users[:1], 1), (users[1:2], 5), (users, 1), (users, 4):          # all below position 2,048: nothing to choose from
            times = 2 if few else 60
            for i in range(times+5):
                if i == 5:
                    start = time.monotonic()
                go_on(some, rows)
            ms = 1e3*(time.monotonic()-start)/times
            name = f'{len(some)} x {rows} rows'
            print(f'{self.mesh.n} cards, {name}: {ms:.2f} ms a step, {1e3/ms:.1f} steps/s', flush=True)
            measure.step(self.mesh, f'Qwen4, {self.mesh.n} cards, {name}', lambda: go_on(some, rows))
            self.host(name, lambda: go_on(some, rows), 2 if few else 20)


    def test_flow(self):
        """Which buffers are empty or full when in a step, and who waits for them (tools/measure/flow.py): of one user and of eight, behind 256 positions."""
        from tests.reference.qwen4_answers import Answers
        e, answers = self.engine, Answers(FILES/'answers')
        texts = [np.resize(answers.ids(text), 1280).tolist() for text in TEXTS]
        for many in 1, len(texts):
            with measure.flow(self.mesh, f'Qwen4, {self.mesh.n} cards, {many} x 1 rows', e):
                for _ in range(1+round(12/e.step_ms['ids'][many])):
                    users = [self.sequence(1280) for _ in texts[:many]]
                    for s, text in zip(users, texts):
                        for at in range(0, 256, 32):
                            e.run([s], [text[at:at+32]], False)
                    for at in range(256, 1280):
                        e.run(users, [[text[at]] for text in texts[:many]], True)
                    for s in users:
                        self.leave(s)


class Long(Released):
    """5,000 tokens: chunks of each size, and from there steps, whose answers show what the chunks have left behind."""
    chunks, pool = None, 1 << 18
    test_answers = test_steps = test_flow = test_picks = None

    def times(self, size, *places, of='code'):
        """Where the time of a chunk goes that follows so many tokens of a text. Every time it is read again: a state cannot go back, so a second
        slot gets a copy of it, and the KV of the text before is that of the first one. of: tests/texts.py"""
        from rapidtt.nn.engine import Chunks
        from tests import texts
        e, few = self.engine, 'RAPIDTT_SIMULATED' in os.environ
        text = texts.ids(of, 'qwen4-35b-a3b')[:self.pool].tolist()
        chunks, before, again, most = Chunks(e), self.sequence(self.pool-(1 << 14)), self.sequence(1), e.chunk_rows[-1]
        before, again, at = e.slots[before], e.slots[again], 0

        def read(slot, start, size=most):
            for _ in chunks.run_chunk(text, start, size, slot=slot):
                pass

        def once():
            if place:
                e.copies.fork(before, again)
            read(again, place, size)
        for place in places:
            start = time.monotonic()
            for at in range(at, place, most):
                read(before, at)
            at = place
            e.drain()
            if place:
                print(f'{self.mesh.n} cards: up to position {place} in {time.monotonic()-start:.1f} s', flush=True)
            e.paged_kv.free_slot(again)
            if place:
                e.paged_kv.adopt_shared(again, e.paged_kv.pages_of(before)[:place//4096])
            e.paged_kv.allocate_for_slot(again, place+size)
            warm = 1 if few else 1+int(2000/sum(e.programs[size, 'chunk'].ms))         # until the cards have the clock that they can keep
            measure.step(self.mesh, f'{SET}, {measure.Chunk(size, place, of)}', once, times=3, warm=warm)

    def test_times(self):
        self.times(2048, 0, 1 << 14)

    def test_times_large(self):
        self.times(self.engine.chunk_rows[-1], 0, 1 << 14)

    def test_times_short(self):
        self.times(512, 0)

    def test_times_far(self):
        for size in self.engine.chunk_rows[1:]:
            self.times(size, 1 << 17)

    def read(self, ids, size):
        """A sequence that has these tokens, in chunks of so many rows, or in steps."""
        from rapidtt.nn.engine import Chunks
        e, s = self.engine, self.sequence(len(ids)+512)
        chunks = Chunks(e)
        for at in range(0, len(ids), size):
            some = ids[at:at+size]
            if size > 32:
                for _ in chunks.run_chunk(ids, at, len(some), slot=e.slots[s]):
                    pass
                s.tokens.extend(some)
            else:
                e.run([s], [some], False)
        return s

    def test_long(self):
        from tests.reference.qwen4_answers import Answers
        e, answers, first = self.engine, Answers(FILES/'answers'), 4608
        ids = answers.ids('long').tolist()
        for n in e.chunk_rows:
            print(f'a chunk of {n} rows: {sum(e.programs[n, "chunk"].ms):.0f} ms in {len(e.programs[n, "chunk"].ms)} parts', flush=True)
        # All rows behind `first` in steps, behind steps, behind chunks of each size, and with the last rows of the chunks once more
        kls = []
        for size, back in (32, 0), *((n, 0) for n in e.chunk_rows), (e.chunk_rows[-1], 11), (e.chunk_rows[-1], 32):
            start = time.monotonic()
            s = self.read(ids[:first], size)
            e.drain()
            ms = 1e3*(time.monotonic()-start)
            if back:
                del s.tokens[first-back:]
                e.run([s], [ids[first-back:first]], False)
            logits = [e.run([s], [ids[i:i+32]], True, full=True) for i in range(first, len(ids), 32)]
            found = self.compare(answers, 'long', np.concatenate(logits), first)
            self.leave(s)
            print(f'{len(ids)-first} rows behind {first} in {"chunks" if size > 32 else "steps"} of {size}, which took {ms:.0f} ms, {back} of them twice: the same first '
                  f'choice in {100*found["top1"]:.1f} %, KL {found["kl"]:.4f}', flush=True)
            kls.append(found['kl'])
        # With experts in 8 bits the rows behind chunks are a little further off than those behind steps: .027 to .031 for .026 (12/24). A chunk multiplies
        # without the lowest bit of the inputs (nn_bfp.hpp): what its experts give is off by .60 % and not .18, whatever the weights have. Rounding the weights
        # to 8 bits costs about 1 %, to 4 bits 13 %, where nobody sees it.
        self.assertLess(max(kls), 1.1*kls[0]+.006)

    def test_drafts_behind(self):
        """What a chunk leaves for the draft layer is as good as what steps leave: as many of its proposals are taken."""
        from tests import texts
        e, first, count, given = self.engine, 2560, 120, {}
        for kind in texts.REAL if e.draft_block and 'RAPIDTT_SIMULATED' not in os.environ else ():
            text = texts.ids(kind, 'qwen4-35b-a3b')[:first+1].tolist()
            for size in 32, e.chunk_rows[-1]:
                s, last, out, steps = self.read(text[:first], size), text[first], [], 0
                while len(out) < count:
                    n = len(s.tokens)
                    ahead = e.draft_multi([(e.slots[s], n, last)], e.draft_block)[0]
                    ids = e.run([s], [[last, *ahead]], True)
                    right = next((i for i, (a, b) in enumerate(zip(ahead, ids)) if a != b), len(ahead))
                    del s.tokens[n+1+right:]
                    out += ids[:right+1]
                    last, steps = out[-1], steps+1
                self.leave(s)
                given.setdefault(size, []).append(len(out)/steps)
        for size, tokens in given.items():
            print(f'drafts of {e.draft_block} behind {first} tokens, read in {"chunks" if size > 32 else "steps"} of {size}: '
                  +', '.join(f'{n:.2f} tokens a step ({kind})' for kind, n in zip(texts.REAL, tokens)), flush=True)
        if given:
            self.assertGreater(sum(given[e.chunk_rows[-1]]), .8*sum(given[32]))

    def test_company(self):
        """Eight people go on behind 2,560 tokens of their texts, where the index of the sparse attention has to choose: one token of each in a step,
        and four. Then each of them alone, with the same tokens. All get the same bits, whoever else is there."""
        from tests import texts
        e, few, first, plan = self.engine, 'RAPIDTT_SIMULATED' in os.environ, 2560, [1]*40+[4]*10
        plan = plan[::25] if few else plan
        people = [texts.ids(kind, 'qwen4-35b-a3b')[at:at+first+sum(plan)].tolist() for at in (0, 50000) for kind in texts.REAL]

        def go_on(some):
            """The logits of every row, [rows of a step, vocab], for these people: one list for each step."""
            read = [self.sequence(len(text)) for text in some]
            for s, text in zip(read, some):
                e.prefill([s], [text[:first]])
            for rows in plan:
                at = len(read[0].tokens)
                x = e.run(read, [text[at:at+rows] for text in some], True, full=True)
                yield np.array(x).reshape(len(some), rows, -1)
            for s in read:
                self.leave(s)
        together, other = list(go_on(people)), []
        for i, text in enumerate(people):
            for step, (x, all_) in enumerate(zip(go_on([text]), together)):
                if (x[0] != all_[i]).any():
                    other.append((i, step, float(f'{np.abs(x[0]-all_[i]).max():.2g}')))
            self.mesh.meet()
        print(f'{len(people)*sum(plan)} rows of {len(people)} people, beside each other and alone: other bits in {len(other)} of {len(people)*len(plan)} steps', *other[:8],
              flush=True)
        self.assertFalse(other)


class Right(Long):
    """Whether the numbers are right, all of it with one engine: against the official answers in steps and behind chunks, and beside others."""
    test_answers, test_picks = Released.test_answers, Released.test_picks
    test_drafts = test_times = test_times_large = test_times_short = test_times_far = None


class New(Right):
    """With the set standard.new, while it is beside `standard` and has not taken its place."""
    test_steps = Released.test_steps

    @classmethod
    def setUpClass(cls):
        if not (FILES/'standard.new/index.json').exists():
            raise unittest.SkipTest('no set standard.new')
        cls.enterClassContext(patch(f'{__name__}.SET', 'standard.new'))
        super().setUpClass()


if __name__ == '__main__':
    unittest.main()
