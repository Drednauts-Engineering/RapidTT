"""Mistral 5 in the engine, recorded: whether its tokens are right, and where the time of a step goes (docs/measure.md).

    tools/sim 2 -m unittest tests.test_mistral5_speed.Small                             that it runs, with small models
    bin/rapidtt python -m tools.measure --passes time,lines --cards 2 --test tests.test_mistral5_speed.Nano.test_step
    tests.test_mistral5_speed.Flash.test_step runs on the four cards of two hosts.

With mistral-5-nano (or flash) and a precision LEVEL in config/active.json the weights are those of that level. RAPIDTT_SET names another set."""
import base64
import hashlib
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from tools import measure                               # before the graph: it notes which line sends which program
from rapidtt.engine import Sequence
from rapidtt.link import Alone
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn import delta_chunk, engine, tiers
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.nn.link import MeshLink
from rapidtt.nn.moe import empty_line
from rapidtt.nn.pieces import move
from rapidtt.nn.weights import Weights
from rapidtt.paged_kv import PAGE_TOKENS
from rapidtt.spec import ACTIVE, MACHINE, model
from tests.mistral5_toy import Toy, among
from tests.on_cards import cards, count
from tests.test_nn_tiers import InGDDR

BEGUN = time.monotonic()
SET = os.environ.get('RAPIDTT_SET') or (ACTIVE['precision'] if ACTIVE['model'].startswith('mistral-5') else 'standard')
FRESH = 14, 2, 18, 24, 22, 27, 29, 8                    # of the corpus: Japanese, thoughts, English, Python, Chinese, C++, JSON, thoughts


class Speed(unittest.TestCase):
    engine = None                                       # of make()

    def make(self, name, spec, weights, trace_bytes, pool_tokens, positions, block=0, chunks=(), **options):
        """An engine, and eight sequences with room for so many positions. block: so many proposals at a time, by the draft block. chunks: rows of
        the programs that read long inputs. options: of Mistral5.of()."""
        net, start = Mistral5.of(spec, chunks=chunks, block=block, **options), time.monotonic()
        mesh = cards(trace_bytes=trace_bytes, ring=net.ring)
        self.addCleanup(mesh.close)
        self.name, self.mesh = name, mesh
        link = MeshLink(mesh, None, None) if mesh.hosts > 1 else Alone()
        self.engine = e = StepEngine(mesh, link, net, weights, pool_tokens=pool_tokens)
        self.addCleanup(e.close)
        self.sequences = [Sequence() for _ in range(8)]
        e.reserve(self.sequences)
        for i, s in enumerate(self.sequences):          # a long text goes to the first one
            e.paged_kv.allocate_for_slot(e.slots[s], positions if i == 0 else min(positions, 2048))
        e.kv_changed()
        used, homes = mesh.tt.get_memory_view(mesh.mesh, mesh.tt.BufferType.TRACE), e.net.homes
        print(f'{name} on {mesh.n} cards: {len(e.programs)} programs, there after {time.monotonic()-start:.0f} s, '
              f'{used.num_banks*used.total_bytes_allocated_per_bank >> 20} MiB of recordings, '
              f'{sum(512-len(stay) for stay in homes.stay) if homes else 0} experts in the RAM of the host', flush=True)
        self.same_places()

    def same_places(self):
        """Between the hosts TT-NN writes to the cards of the other one where this one has the same tensor. So what is free has to be the same on both."""
        if self.mesh.hosts > 1:
            holes = self.mesh.holes()
            both = self.engine.link.both(0, 10, np.array([sum(holes)], '<u8').tobytes()+hashlib.sha256(repr(holes).encode()).digest())
            self.assertEqual(*both, f'the hosts have tensors at different places. Free bytes of a card: {[int.from_bytes(x[:8], "little") for x in both]}')

    def feed(self, texts):
        """The likeliest token behind every token of up to eight texts, one text behind the other: up to 12 rows of a text in a step."""
        first = [[] for _ in texts]
        while any(len(f) < len(t) for f, t in zip(first, texts)):
            some, room = [], 32
            for i, t in enumerate(texts):
                if n := min(12, len(t)-len(first[i]), room):
                    some.append((i, n))
                    room -= n
            ids = self.engine.run([self.sequences[i] for i, _ in some], [texts[i][len(first[i]):][:n] for i, n in some], True)
            for i, n in some:
                first[i], ids = first[i]+ids[:n], ids[n:]
        return np.concatenate(first)

    def fill(self, s, text, n, between=lambda: None):
        """The next n tokens of a text go in as a chunk, and between() in front of each of its parts."""
        start = len(s.tokens)
        for _ in Chunks(self.engine).run_chunk(text, start, n, slot=self.engine.slots[s]):
            between()
        s.tokens.extend(text[start:start+n])

    def lines(self, n, first=0):
        """What the head reads for the n rows of the last chunk, 32 of them at a time: they are still on the cards. first: only from this row on, a multiple of 32."""
        e, cards = self.engine, self.mesh
        parts = [e.net.all(*part.out(e.net.last)) for part in e.net.parts(e.rows[next(w for w in e.chunk_rows if w >= n)])]
        for i in range(first//32, -(-n//32)):
            part, at = divmod(32*i, parts[0].shape[-2])
            line = empty_line(cards, parts[part].shape[-1], 32)
            move(cards, line, parts[part], at//32)
            yield line

    def logits(self, line):
        """Of all words for each of these rows, as the cards have them: [cards, rows, words of a card]"""
        mine = self.mesh.read(self.engine.to_hosts(self.engine.net.logits(line)))       # [hosts, 1, rows, words], in tiles on their way: TT-NN sends no page of 128 KB
        return np.stack([words[host, 0] for host in range(self.mesh.hosts) for words in mine])

    def behind(self, n, some=None, first=0):
        """The likeliest token behind each of the n rows of the last chunk. some: tokens [rows, k] whose logits are wanted, too, and the logsumexp of those of all tokens.
        first: of lines()"""
        found, logits, sums = [], [], []
        for i, line in enumerate(self.lines(n, first), first//32):
            found += self.mesh.read(self.engine.net.head.pick(line))[0].ravel().tolist()
            if some is not None:
                all_ = np.concatenate(self.logits(line), -1)[:n-32*i]
                logits.append(np.take_along_axis(all_, some[32*i-first:][:32], 1))
                most = all_.max(1)
                sums.append(most+np.log(np.exp(all_-most[:, None]).sum(1)))
        return found[:n-first] if some is None else (found[:n-first], np.concatenate(logits), np.concatenate(sums))

    def times(self, texts):
        """texts: eight. Equal rows would choose the same experts, and take less time than those of eight people."""
        kinds = ('1 row', 1, 1), ('4 rows', 1, 4), ('8 sequences', 8, 1), ('8 sequences with 4 rows each', 8, 4)
        for name, some, rows in kinds if measure.PASS == 'time' else kinds[:1]:                         # the other passes take minutes
            measure.step(self.mesh, f'{self.name}, {name}', self.along(texts[:some], rows=rows))

    def draft_times(self, texts):
        for name, some, rows in ('1 row', 1, 1), ('4 rows', 1, 4), ('8 sequences', 8, 1):
            measure.step(self.mesh, f'{self.name}, {name}, the draft block notes them', self.along(texts[:some], rows=rows))
        for n in 1, 8:
            self.along(texts[:n])
            following = {s: t[len(s.tokens)] for s, t in zip(self.sequences[:n], texts)}
            measure.step(self.mesh, f'{self.name}, drafts for {n} x 1 row', lambda: self.propose(following))

    def chunk_times(self, text, rows, places):
        """How long it takes to read a text up to some places, again and again if it is too short, and where the time of the chunks behind them goes.
        A text only goes on or begins anew: a linear attention cannot take back a chunk, and its kernels would never end."""
        s, text, homes, chunks = self.sequences[0], text*((places[-1]+16*rows)//len(text)+2), self.engine.net.homes, 0
        for before in places:
            def chunk():
                nonlocal chunks
                chunks += 1
                if not before:
                    s.tokens.clear()
                self.fill(s, text, rows)
            s.tokens.clear()
            begun = time.monotonic()
            while len(s.tokens) < before:
                self.fill(s, text, min(rows, before-len(s.tokens)))
            self.engine.drain()
            if before:                                  # so the clock of the cards is where it stays (docs/measure.md)
                print(f'{before:,} rows are read in {(took := time.monotonic()-begun):.2f} s: {before/took:,.0f} tokens/s', flush=True)
            came, chunks = [homes.copied(), homes.guessed()] if homes else [], 0
            measure.step(self.mesh, f'{self.name}, a chunk of {rows:,} rows behind {before:,}', chunk, times=4, warm=1 if before else 8)
            if homes:
                self.engine.drain()
                all_, ahead = (homes.copied()-came[0])/chunks, (homes.guessed()-came[1])/chunks
                print(f'{all_:.0f} experts come from RAM for a chunk, up to {ahead:.0f} of them while the layer before computes', flush=True)

    def chunk_speed(self, text, rows, before, times=3):
        """The same without a table, in hardly more time than the chunks take."""
        s, homes = self.sequences[0], self.engine.net.homes
        s.tokens.clear()
        while len(s.tokens) < before:
            self.fill(s, text, min(rows, before-len(s.tokens)))
        self.engine.drain()
        came, begun = np.array([homes.copied(), homes.guessed()] if homes else [0, 0]), time.monotonic()
        for _ in range(times):
            self.fill(s, text, rows)
        self.engine.drain()
        took, came = (time.monotonic()-begun)/times, (np.array([homes.copied(), homes.guessed()] if homes else [0, 0])-came)/times
        print(f'{self.name}, a chunk of {rows:,} rows behind {before:,}: {1e3*took:.0f} ms, {rows/took:,.0f} tokens/s. {came[0]:.0f} experts come from RAM for it, '
              f'up to {came[1]:.0f} of them while the layer before computes', flush=True)

    def same_in(self, text, *ways):
        """The likeliest token behind each row of a text that is read so many rows at a time, 32 of them in a step and more in a chunk: in how many rows two
        ways give the same."""
        s, found = self.sequences[0], []
        for rows in ways:
            s.tokens.clear()
            got = []
            while (at := len(s.tokens)) < len(text):
                if rows > 32:
                    self.fill(s, text, min(rows, len(text)-at))
                    got += self.behind(min(rows, len(text)-at))
                else:
                    got += self.engine.run([s], [text[at:at+rows]], True)
            found.append(np.array(got))
        same = found[0] == found[1]
        print(f'{self.name}, {len(text):,} tokens, {ways[0]:,} and {ways[1]:,} rows at a time: {same.mean():.4f} are the same. By 512: '
              +' '.join(f'{same[i:i+512].mean():.3f}' for i in range(0, len(same), 512)), flush=True)
        return same.mean()

    def propose(self, following):
        """Three proposals behind the end of every sequence of {sequence: the token that comes next}."""
        e = self.engine
        return e.draft_multi([(e.slots[s], len(s.tokens), token) for s, token in following.items()], e.draft_block)

    def generate(self, s, token, count, drafts):
        """The greedy continuation of a sequence behind `token`, at least `count` tokens, with proposals that a step confirms or without. Gives
        the tokens, and how many of the proposals each step took."""
        out, taken = [], []
        while len(out) < count:
            some = (self.propose({s: token}) or [[]])[0] if drafts else []          # there are none for the first token of a sequence
            ids = self.engine.run([s], [[token, *some]], True)
            right = next((i for i, (a, b) in enumerate(zip(some, ids)) if a != b), len(some))
            del s.tokens[len(s.tokens)-len(some)+right:]
            out, taken, token = out+ids[:right+1], [*taken, right], ids[right]
        return out, taken

    def along(self, texts, known=32, rows=1):
        """A step that gives every text its next tokens, behind so many that are read now. Experts that live in RAM and that the same words chose
        before are still on the cards."""
        some, n = self.sequences[:len(texts)], 32//len(texts)
        for s in some:
            s.tokens.clear()
        for at in range(0, known, n):
            self.engine.run(some, [t[at:at+n] for t in texts], False)
        return lambda: self.engine.run(some, [t[len(s.tokens):][:rows] for s, t in zip(some, texts)], True)

    def with_copies(self, name, step, run=lambda step: [step() for _ in range(64)]):
        """How long a step takes, how many experts it chooses, how many of them live in RAM, and how many are copied: others are still on the
        card from steps before. And the bytes that come, as those of experts that have all of their inner values. run: calls a step many times."""
        homes, seen = self.engine.net.homes, []

        def counted():
            copied, volume, begun = homes.copied(), homes.volume(), time.perf_counter()
            step()
            took = 1e3*(time.perf_counter()-begun)
            seen.append((homes.copied()-copied, homes.volume()-volume, took))
        before, exchanged, beside = homes.counts().astype(int), homes.exchanged(), homes.beside()
        run(counted)
        used, away = (homes.counts().astype(int)-before)/len(seen), np.ones(before.shape, bool)
        for layer, stay in enumerate(homes.stay):
            away[layer, stay] = False
        copies, volume, ms = np.array(seen).T
        each, rest = np.polyfit(volume, ms, 1) if np.ptp(volume) else (0, ms.mean())
        half = len(seen)//2                             # the seats get those that this text uses while it goes on
        print(f'{name}: {ms.mean():.2f} ms a step, {len(seen)} steps ({ms[half:].mean():.2f} ms in the second half of them). A step chooses {used.sum():.1f} '
              f'experts, {used[away].sum():.1f} of them had no place in the beginning, {copies.mean():.1f} are copied ({copies[half:].mean():.1f}), '
              f'{(homes.beside()-beside)/len(seen):.1f} of them to the slow card, {(homes.exchanged()-exchanged)/len(seen):.1f} are exchanged: as many bytes as '
              f'{volume.mean():.1f} whole ones ({volume[half:].mean():.1f}). It takes {rest:.2f} ms and {1e3*each:.0f} us for each of these', flush=True)


class Small(Speed):
    def check(self, name):
        toy = Toy(name)
        self.make(name, toy.model, toy.weights, 64 << 20, 1 << 16, 128)
        ends = toy.answers['ends'].tolist()
        texts = [toy.answers['ids'][b:e][:60].tolist() for b, e in zip([0, *ends], ends)]
        want = np.concatenate([toy.answers['logits'][b:e][:60].argmax(-1) for b, e in zip([0, *ends], ends)])
        same = self.feed(texts) == want
        print(f'{name}: {same.mean():.4f} of {len(want)} tokens as in the reference', flush=True)
        self.assertGreater(same.mean(), .95)

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')

    def proposals(self, toy, behind):
        """The drafts behind sequences, {sequence: the row of the answers that is its last one}, against the reference: whether each is the same, and by
        how much the logit of its first other token is lower than that of the right one."""
        a, same, less = toy.answers, [], []
        for r, got in zip(behind.values(), self.propose({s: int(a['ids'][r+1]) for s, r in behind.items()})):
            want = a['draft.tokens'][r].tolist()
            same.append(got == want)
            for d, (token, right) in enumerate(zip(got, want)):
                if token != right:                      # it was nearly as likely. All that comes behind another token is different
                    logits = a['draft.rows'][r, d] @ toy.weights.values('draft.head')
                    less.append(logits[right]-logits[token])
                    # With random weights a little noise is enough for another expert. If a row in front of a proposal is .04 off, so is that of the
                    # reference: row 98 of the small Flash gives a token then that is 2.0 lower
                    self.assertLess(less[-1], 2.5, f'behind row {r}, token {d}: {got}, not {want}')
                    break
        return same, less

    def said(self, same, less):
        print(f'{np.mean(same):.4f} of {len(same)} drafts as in the reference. The first other token has a logit lower by up to '
              f'{max(less, default=0):.2f}, on average {np.mean(less or 0):.2f}', flush=True)

    def few_places(self):
        """All experts live in the RAM of the hosts, or three of four, and there are few places for them (nn/tiers.py)."""
        def homes(mesh, weights, layers, *_, chunks=False, **__):
            shape = layers[0][1]
            most = min(32*shape.chosen, shape.experts)
            if 'RAPIDTT_SIMULATED' in os.environ:
                tiers.DMASegments = type('InGDDR', (InGDDR,), dict(cards=mesh))
            return tiers.Homes(mesh, [[] if mesh.n == 1 else range(0, shape.experts, 4)]*len(layers), most+(2*shape.experts if chunks else 8), most,
                               tuple(i//2 if i % 2 == 0 else None for i in range(mesh.n)), shape.experts if chunks else 0)
        self.enterContext(patch.object(tiers, 'DMASegments', tiers.DMASegments))        # it gets the real one back
        self.enterContext(patch.object(tiers, 'homes', homes))

    def test_nano_ram_chunks(self):
        self.few_places()
        self.chunks('nano')
        homes = self.engine.net.homes
        print(f'{homes.copied()} experts have come from RAM, {homes.guessed()} of them ahead of a chunk, and {homes.exchanged()} have got a seat', flush=True)

    def test_nano_lent(self):
        """Pages of the KV are lent to experts and come back all the time, for somebody else takes some and leaves again, also between the parts of a chunk. The answers
        are the same bit by bit as when nobody lends any. On several cards that holds for a text of steps alone: which card computes an expert of a chunk depends on
        where he is, and with that the rounding of the sums."""
        sync, rng, toy = StepEngine.sync_page_table, np.random.default_rng(1), Toy('nano')
        self.few_places()
        with patch.object(StepEngine, '_lend', lambda e: None):
            want = self.chunks('nano')
        lend, given = self.engine.net.homes.lend, []

        def somebody(e):
            e.paged_kv.free_slot(slot := e.slots[self.sequences[-1]])
            e.paged_kv.allocate_for_slot(slot, PAGE_TOKENS*int(rng.integers(1, e.paged_kv.free_count+1)))
            sync(e)

        def lent(count):
            given.append(count)
            lend(count)
        with patch.object(StepEngine, 'sync_page_table', somebody), patch.object(self.engine.net.homes, 'lend', lent), patch.object(engine, 'LENT', 1):
            got = self.mixed('nano', toy)
        print(f'{self.engine.net.homes.copied()} experts have come from RAM. The KV had so many pages: {given}', flush=True)
        self.assertGreater(sum(b > a for a, b in zip(given, given[1:])), 5, 'pages have hardly come back')
        if count() == 1:
            self.assertEqual(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])

    def test_nano_ram(self):
        toy = Toy('nano')
        self.few_places()
        self.check('nano')
        texts = [toy.answers['ids'][:64].tolist()]*8
        for n in 1, 8:
            self.with_copies(f'{n} x 1 row', self.along(texts[:n], 32), lambda step: [step() for _ in range(16)])

    def test_nano_drafts(self):
        """What the recorded draft block proposes behind steps of all kinds: for one sequence, for several, and behind rows that were taken
        back."""
        toy = Toy('nano')
        self.make('nano', toy.model, toy.weights, 64 << 20, 1 << 16, 128, block=toy.model.draft.depth)
        a, e, same, less = toy.answers, self.engine, [], []
        ids, begin, of = a['ids'].tolist(), [0, *a['ends'].tolist()], dict(enumerate((0, 1, 2, 0)))         # sequence -> its text
        # Of every step: sequences, how many rows of their texts they get, and how many others that are taken back
        for step in ([(0, 9, 0)], [(0, 1, 3)], [(0, 5, 2), (1, 12, 0), (2, 3, 2)], [(3, 17, 0), (1, 1, 6)], [(1, 1, 0)], [(2, 1, 0), (0, 2, 0)],
                     [(0, 2, 1), (1, 3, 0), (2, 8, 0), (3, 1, 2)], [(3, 20, 7)], [(0, 1, 7)], [(1, 9, 4), (0, 8, 4)]):
            chunks = []
            for i, right, wrong in step:
                first = begin[of[i]]+len(self.sequences[i].tokens)
                chunks.append(ids[first:first+right]+[7]*wrong)
            e.run([self.sequences[i] for i, _, _ in step], chunks, True)
            for i, _, wrong in step:
                del self.sequences[i].tokens[len(self.sequences[i].tokens)-wrong:]
            for some in [step[0][0]], [i for i in of if self.sequences[i].tokens]:
                for all_, new in zip((same, less), self.proposals(toy, {self.sequences[i]: begin[of[i]]+len(self.sequences[i].tokens)-1 for i in some})):
                    all_ += new
        self.said(same, less)
        out, taken = self.generate(self.sequences[4], ids[0], 12, True)
        plain, _ = self.generate(self.sequences[5], ids[0], 12, False)
        print(f'with drafts {out}, {taken} taken; without {plain}', flush=True)

    PLAN = (32, 'chunk'), (28, 'step'), (4, 'step'), (35, 'chunk'), (1, 'step')

    def chunks(self, name, plan=PLAN, **options):
        toy = Toy(name)
        self.enterContext(patch.object(delta_chunk, 'FLAGS', 1024))     # each of four cards has one head, as of no real model: more packets are under way
        self.make(name, toy.model, toy.weights, 64 << 20, 1 << 16, 128, block=toy.model.draft.depth, **dict(dict(chunks=(2048,), together=1), **options))
        return self.mixed(name, toy, plan)

    def mixed(self, name, toy, plan=PLAN):
        """Chunks and steps of a text behind each other, with rows that are taken back in front of a chunk, and steps of another text between the
        parts of a chunk: the tokens and the drafts of the reference. Returns the tokens, and the logits of the steps between."""
        for s in self.sequences:
            s.tokens.clear()
        begin, want = [0, *toy.answers['ends'].tolist()], toy.answers['logits'].argmax(-1)
        long, short = (toy.answers['ids'][b:e].tolist() for b, e in zip(begin[:2], begin[1:]))
        e, (s, other, *_), got, others, drafts = self.engine, self.sequences, [], [], ([], [])

        def beside():
            others.append(e.run([other], [[short[len(others)]]], True, full=True)[0])

        def step(right, wrong=0):
            first = len(s.tokens)
            got.extend(e.run([s], [long[first:first+right]+[7]*wrong], True)[:right])
            del s.tokens[first+right:]
        for n, run in plan:
            if run == 'chunk':
                self.fill(s, long, n, beside)
                got += self.behind(n)
            else:
                step(n, 4 if n == 28 else 0)
            if len(s.tokens) < len(long):
                for all_, new in zip(drafts, self.proposals(toy, {s: begin[0]+len(s.tokens)-1})):
                    all_ += new
        alone = [e.run([self.sequences[2]], [[token]], True, full=True)[0] for token in short[:len(others)]]
        self.assertEqual([np.abs(x-y).max() for x, y in zip(others, alone)], [0]*len(alone), 'a chunk changes what the steps beside it compute')
        same = np.array(got) == want[:len(long)], np.argmax(others, 1) == want[begin[1]:][:len(others)]
        # The weights are random numbers. So a tenth of the rows has two tokens that are nearly alike, and a small error takes the other one.
        rows = np.r_[:len(got), begin[1]:begin[1]+len(others)]
        less = toy.answers['logits'][rows, want[rows]]-toy.answers['logits'][rows, [*got, *np.argmax(others, 1)]]
        print(f'{name}: {same[0].mean():.4f} of {len(got)} tokens of the text as in the reference, others behind the rows '
              f'{np.flatnonzero(~same[0]).tolist()}; {same[1].mean():.4f} of the {len(others)} beside it. The others have a logit lower by up to '
              f'{less.max():.2f}, of {toy.answers["logits"].std():.1f} between two tokens', flush=True)
        self.said(*drafts)
        self.assertGreater(np.concatenate(same).mean(), .9)
        self.assertLess(less.max(), 1.5)
        return got, others

    def test_nano_chunks(self):
        self.chunks('nano')

    def test_flash_chunks(self):
        self.chunks('flash')

    def test_narrow(self):
        """Chunks of 64 rows for each card: that is the least."""
        self.chunks('nano', ((64, 'chunk'), (32, 'chunk'), (3, 'step'), (1, 'step')), chunks=(64*count(),))

    def test_wide(self):
        """A chunk whose parts of 64 rows go through each block one behind the other."""
        if count() > 1:
            self.skipTest('each card needs 64 rows of a part, and the texts are too short for two parts')
        self.chunks('nano', ((96, 'chunk'), (3, 'step'), (1, 'step')), chunks=(64, 128), part=64)


class Release(Speed):
    """With the weights of a release."""
    NAME, FLOW = '', {}                                 # what test_flow() starts with
    ROWS, PLACES = (2048,), (0, 16384, 1 << 17)         # of the chunks that are timed, and behind how many rows

    def setUp(self):
        self.folder = MACHINE.weights/self.NAME
        if not (self.folder/SET/'index.json').exists():
            self.skipTest(f'no weights in {self.folder/SET}')

    def start(self, positions=2048, **options):         # as many as the index does not have to choose from
        self.make(SET, model.load(Path(__file__).resolve().parents[1]/f'config/models/{self.NAME}.json'), Weights(self.folder/SET),
                  Mistral5.trace_bytes, max(1 << 17, 2*positions), positions, context=positions, **options)
        a = np.load(self.folder/'answers/texts.npz')
        begin = [0, *a['ends'].tolist()[:8]]
        return a, begin, [a['ids'][b:e].tolist() for b, e in zip(begin, begin[1:])]

    def compare(self, got, a, begin):
        for what in 'exact', 'release':                 # without and with the rounding of the release
            if f'{what}_top' in a:
                same = got == a[f'{what}_top'][:len(got), 0]
                print(f'{same.mean():.4f} of {len(got)} tokens as in {what}. By text:', *(f'{same[b:e].mean():.3f}' for b, e in zip(begin, begin[1:])),
                      flush=True)
        self.assertGreater((got == a['exact_top'][:len(got), 0]).mean(), .9)

    def with_ram(self):
        """Many of the experts live in the RAM of the host: whether the tokens are right, and how long steps take in texts that nobody has read
        yet."""
        begun = time.monotonic()
        a, begin, texts = self.start()
        homes, tt = self.engine.net.homes, self.mesh.tt
        free = tt.get_memory_view(self.mesh.mesh, tt.BufferType.DRAM).largest_contiguous_bytes_free_per_bank*8 >> 20
        pinned = sum(int(memory.table[:, 3].astype(int).sum()) for memory in homes.memory.values()) >> 20
        print(f'{sum(map(len, homes.stay))} of {len(homes.stay)*512} experts stay on the cards, there are {len(homes.spots)} places for the others, '
              f'{free} MiB of a card are free; {pinned} MiB of this host are pinned', flush=True)
        if time.monotonic()-begun > 360:
            self.fail('it took too long to load for the rest to fit into 10 minutes')
        self.compare(self.feed(texts), a, begin)
        names, fresh = self.corpus(FRESH)
        for name, text in zip(names[1:4], fresh[1:4]):
            self.with_copies(f'1 row, {name}', self.along([text], 64))
        for name, some, known in ('1 row', fresh[:1], 64), ('8 sequences', fresh, 256):
            title = f'{self.name}, {name}'
            self.with_copies(name, self.along(some, known), lambda step: measure.step(self.mesh, title, step))

    def test_flow(self):
        """Which buffers are empty or full when in a step, and who waits for them (tools/measure/flow.py): of one person and of eight, and, if experts live in the
        RAM of the host, of somebody who reads words that nobody has read yet, 32 at a time. Then how long these take behind a chunk, which has taken places from
        the experts of the steps, and where the time of a chunk goes."""
        counted, say = self.flow_of(('1 row', 1, 1, 64), ('8 sequences', 8, 1, 256))
        e, rest = self.engine, self.corpus([i for i in range(32) if i not in FRESH])[1]
        if e.net.homes:
            s, text = self.sequences[0], sum(rest, [])

            def new(words):
                s.tokens.clear()
                return [counted(lambda: e.run([s], [words[at:at+32]], True)) for at in range(0, len(words), 32)]
            with measure.flow(self.mesh, f'{self.name}, new words', e):
                seen = [x for words in rest[:3] for x in new(words[:512])]
            say('32 new words', seen)
            for rows, words in zip(e.chunk_rows[-2:], rest[3:5]):
                self.sequences[1].tokens.clear()
                self.fill(self.sequences[1], text, rows)
                e.drain()
                say(f'32 new words behind a chunk of {rows:,}', new(words[:320]))
            self.chunk_times(text, e.chunk_rows[-1], (16384,))

    def test_flow_steps(self):
        """Only the steps of test_flow(): of one person, also with three drafts, and of eight. On four cards Flash needs seven minutes for it, three of them for the weights."""
        self.flow_of(('1 row', 1, 1, 64), ('1 person with 4 rows', 1, 4, 64), ('8 sequences', 8, 1, 64))

    def flow_of(self, *steps):
        """steps: (name, people, rows of each, tokens of each that are read before). Returns two functions for others."""
        if not self.engine:
            self.start(**self.FLOW)
        e, (_, fresh) = self.engine, self.corpus(FRESH)
        homes = e.net.homes

        def counted(run):
            """[(ms, experts that came from the RAM)] of a step."""
            before, begun = homes.copied() if homes else 0, time.perf_counter()
            run()
            return 1e3*(time.perf_counter()-begun), (homes.copied() if homes else 0)-before

        def say(name, seen):
            if homes:
                print(f'{self.name}, {name}: ms of a step, and how many experts it brought from the RAM: '+', '.join(f'{ms:.0f} ({n})' for ms, n in seen), flush=True)
        for name, people, rows, known in steps:
            step = self.along(fresh[:people], known, rows)
            for _ in range(256):                        # their experts come to the cards
                step()
            seen = []
            with measure.flow(self.mesh, f'{self.name}, {name}', e):
                for _ in range(1+round(12e3/256/e.step_ms['ids'][people*rows])):
                    step = self.along(fresh[:people], known, rows)
                    seen += [counted(lambda: [step() for _ in range(64)]) for _ in range(4)]
            say(f'{name}, 64 steps at a time', [(ms/64, round(n/64)) for ms, n in seen])
        return counted, say

    def test_chunk(self):
        """Where the time of the largest chunk goes behind 16,384 rows."""
        self.start((1 << 17)+(20 << 10), block=3, chunks=self.ROWS)
        self.chunk_times(sum(self.corpus(range(32))[1], []), self.ROWS[-1], (16384,))

    def corpus(self, which):
        """Texts of 2,048 tokens or a little fewer, (their kinds, their tokens)."""
        c = json.loads((self.folder/'corpus.json').read_text())
        return [c['names'][i] for i in which], [c['seqs'][i] for i in which]

    def test_usage(self):
        """usage.npy for the set: how often a corpus chooses every expert, [layers, experts], the one of the draft block as the last layer. It
        decides who stays on the cards (nn/tiers.py). The cards count only if some experts live in RAM."""
        begun, rows = time.monotonic(), 0
        self.start(block=3)
        e = self.engine
        _, texts = self.corpus([i for i in range(32) if i not in FRESH])
        before = e.net.homes.counts()
        for i in range(3):                              # eight at a time, of every kind. Each eight get the same part of the time
            some, until = texts[i::3], time.monotonic()+30
            for s in self.sequences:
                s.tokens.clear()
            for at in range(0, max(map(len, some)), 4):
                if time.monotonic() > until:
                    break
                step = {s: t for s, t in zip(self.sequences, some) if at < len(t)}
                chunks = [t[at:at+4] for t in step.values()]
                e.run(list(step), chunks, False)
                rows += sum(map(len, chunks))
                if behind := {s: t[at+4] for s, t in step.items() if at+4 < len(t)}:
                    self.propose(behind)
        usage = e.net.homes.counts()-before
        np.save(self.folder/SET/'usage.npy', usage)
        print(f'{rows} of {sum(map(len, texts))} rows after {time.monotonic()-begun:.0f} s: {usage.sum()} experts, {(usage == 0).sum()} of '
              f'{usage.size} never', flush=True)
        if self.mesh.first == 0:
            print('USAGE', base64.b85encode(zlib.compress(usage.astype('<u4').tobytes(), 9)).decode(), flush=True)

    def test_long(self):
        """5,000 tokens in steps, and in chunks of 2,048: as many of the tokens are those of the reference."""
        a, _, _ = self.start(8192, block=3, chunks=(2048,))
        e, (s, *_), (first, end), found = self.engine, self.sequences, a['ends'][-2:].tolist(), {}
        text = a['ids'][first:end].tolist()
        top, right, far = a['exact_top'][first:end], a['exact_logits'][first:end], {}
        for how, most in ('steps', 32), ('chunks', 2048):
            s.tokens.clear()
            got, logits = [], []
            for at in range(0, len(text), most):
                n = min(most, len(text)-at)
                if how == 'steps':                      # the card compares the numbers before they are rounded to BF16
                    got += e.run([s], [text[at:at+n]], True)
                else:
                    self.fill(s, text, n)
                    tokens, some, _ = self.behind(n, top[at:at+n])
                    got, logits = got+tokens, [*logits, some]
            if how == 'steps':
                s.tokens.clear()
                for at in range(0, len(text), most):
                    logits.append(np.take_along_axis(e.run([s], [text[at:at+most]], True, full=True), top[at:at+most], 1))
            found[how], far[how] = np.array(got), np.concatenate(logits)-right
            rates = {what: found[how] == a[f'{what}_top'][first:end, 0] for what in ('exact', 'release')}
            print(f'{len(text)} tokens in {how}: '+', '.join(f'{r.mean():.4f} as in {what}' for what, r in rates.items())+'. By 1,000: '
                  +' '.join(f'{rates["exact"][i:i+1000].mean():.3f}' for i in range(0, len(text), 1000)), flush=True)
        steps, chunks, both = (np.square(x).mean(1) for x in (far['steps'], far['chunks'], far['steps']-far['chunks']))
        print(f'{(found["steps"] == found["chunks"]).mean():.4f} are the same in both. The logits of the 64 likeliest tokens:')
        for i in (slice(None), *(slice(k, k+1000) for k in range(0, len(text), 1000))):
            # What both have in common, such as the rounding of the weights, is not in the distance between them.
            x, y, d = steps[i].mean(), chunks[i].mean(), both[i].mean()
            print(f'  rows {i.start or 0}..{(i.stop or len(text))-1}: steps {x**.5:.4f} from the reference, chunks {y**.5:.4f}, {d**.5:.4f} from each '
                  f'other: their own noise is {max(d+x-y, 0)**.5/2**.5:.4f} and {max(d+y-x, 0)**.5/2**.5:.4f}', flush=True)
        begun = time.monotonic()
        for how, most in ('steps', 32), ('chunks', 2048):
            s.tokens.clear()
            for at in range(0, len(text), most):
                if how == 'steps':
                    e.run([s], [text[at:at+most]], False)
                else:
                    self.fill(s, text, min(most, len(text)-at))
            e.drain()
            print(f'{len(text)} tokens in {how}: {time.monotonic()-begun:.2f} s', flush=True)
            begun = time.monotonic()
        steps, chunks = ((found[how] == top[:, 0]).mean() for how in ('steps', 'chunks'))
        self.assertLess(abs(chunks-steps), .003)

    def read_long(self, a):
        """5,000 tokens in chunks against the reference: the likeliest tokens, and the KL divergence. For this all tokens but its 64 likeliest are one."""
        (first, end), s = a['ends'][-2:].tolist(), self.sequences[0]
        text, top, found = a['ids'][first:end].tolist(), a['exact_top'][first:end], []
        s.tokens.clear()
        while (at := len(s.tokens)) < len(text):
            n = min(2048, len(text)-at)
            self.fill(s, text, n)
            found.append(self.behind(n, top[at:at+n]))
        got, logits, sums = (np.concatenate(x) for x in zip(*found))
        p, q = ((x-sums[:, None]).astype('d') for x, sums in ((a['exact_logits'][first:end], a['exact_all'][first:end]), (logits, sums)))
        p, q = (np.concatenate([x, np.log(np.maximum(1-np.exp(x).sum(1, keepdims=True), 1e-9))], 1) for x in (p, q))
        far, same = (np.exp(p)*(p-q)).sum(1), {k: got == a[f'{k}_top'][first:end, 0] for k in ('exact', 'release')}
        print(f'{self.name}, {len(text)} tokens in chunks, between the products {self.engine.net.between}: '
              +', '.join(f'{x.mean():.4f} as in {k}' for k, x in same.items())+f', KL {far.mean():.4f}. By 1,000: '
              +' '.join(f'{same["exact"][i:i+1000].mean():.3f}/{far[i:i+1000].mean():.4f}' for i in range(0, len(text), 1000)), flush=True)
        with self.subTest('answers'):
            self.assertGreater(same['exact'].mean(), .9)

    def test_all(self):
        """With one engine: the answers of chunks, and where the time of a chunk goes, at the beginning of a text and far behind it, and that of a step."""
        a, _, _ = self.start((1 << 17)+(20 << 10), block=3, chunks=self.ROWS)
        text, time_ = sum(self.corpus(range(32))[1], []), measure.PASS == 'time'
        if time_:
            self.read_long(a)
        for rows in self.ROWS:
            self.chunk_times(text, rows, self.PLACES if time_ else (0,))
        if time_:
            self.draft_times(self.corpus(FRESH)[1])

    def test_between(self):
        """What stands between the products of a chunk in BF16 instead of BFP8: the answers and the time."""
        if measure.PASS != 'time':
            self.skipTest('it is for the times')
        a, _, _ = self.start(8192, block=3, chunks=(2048,), between='bf16')
        self.read_long(a)
        self.chunk_times(sum(self.corpus(range(4))[1], []), 2048, (0,))

    def one_chunk(self, **options):
        """The answers of chunks and where the time of one goes at the beginning of a text, with no more room on the cards than in test_all."""
        a, _, _ = self.start((1 << 17)+(20 << 10), block=3, chunks=(2048,), **options)
        net = self.engine.net
        print(f'{options}: divided {net.by_rows}, whole matrices {any(b.whole for b in net.blocks)}, wired {self.mesh.wired}', flush=True)
        if measure.PASS == 'time':
            self.read_long(a)
        self.chunk_times(sum(self.corpus(range(4))[1], []), 2048, (0,))

    def test_wired(self):
        """nn/wire.py brings the rows of a chunk from card to card."""
        self.one_chunk(wired=True)

    def test_not_wired(self):
        """TT-NN brings them."""
        if measure.PASS != 'time':
            self.skipTest('it is for the times')
        self.one_chunk(wired=False)

    def test_drafts(self):
        """The draft block on the eight short texts, and one sequence that goes on with its proposals."""
        a, begin, texts = self.start(block=3)
        e, first, found = self.engine, [[] for _ in texts], {}
        while any(len(f) < len(t) for f, t in zip(first, texts)):
            some = [i for i, t in enumerate(texts) if len(first[i]) < len(t)]
            chunks = [texts[i][len(first[i]):][:4] for i in some]
            ids = e.run([self.sequences[i] for i in some], chunks, True)
            for i, chunk in zip(some, chunks):
                first[i], ids = first[i]+ids[:len(chunk)], ids[len(chunk):]
            asked = [i for i in some if len(first[i]) < len(texts[i])]
            if asked:
                got = self.propose({self.sequences[i]: texts[i][len(first[i])] for i in asked})
                found.update(zip((begin[i]+len(first[i])-1 for i in asked), got))           # behind which row of all texts
        first = np.concatenate(first)
        self.compare(first, a, begin)
        # The later proposals count where the text goes on like those before them. The reference has the tokens of the text there, too.
        draft, rates = among(np.load(self.folder/'answers/draft.npz')['top'], e.net.drafts.head.vocabulary), []
        for d in range(e.draft_block):
            rows = [r for r, got in found.items() if r+d+1 < begin[np.searchsorted(begin, r, 'right')]
                    and all(a['ids'][r+2+i] == got[i] for i in range(d))]
            got, right = np.array([found[r][d] for r in rows]), first[[r+d+1 for r in rows]]
            of_reference = draft[d, rows]
            rates.append((got == right).mean())
            print(f'draft {d+1}: {len(rows)} proposals, {(got == of_reference).mean():.4f} as in the reference, {rates[-1]:.4f} are what the '
                  f'model takes ({(of_reference == right).mean():.4f} of those of the reference)', flush=True)
        print(f'tokens for a step: {1+rates[0]+rates[0]*rates[1]+rates[0]*rates[1]*rates[2]:.3f}, from these three', flush=True)
        # Texts 0, 1, 2 and 5 go on by themselves, with proposals and without. No state goes back that far: they are read again
        def read(s, text):
            s.tokens.clear()
            for k in range(0, len(text), 32):
                e.run([s], [text[k:k+32]], False)
            e.drain()                                   # a step without tokens does not wait for its end
        for i in 0, 1, 2, 5:
            s, results = self.sequences[i], []
            for drafts in True, False:
                read(s, texts[i][:-1])
                begun = time.monotonic()
                out, taken = self.generate(s, texts[i][-1], 128, drafts)
                results.append((out[:128], len(out)/(time.monotonic()-begun), 1+np.mean(taken)))
            (out, speed, each), (plain, slow, _) = results
            same = next((k for k, (x, y) in enumerate(zip(out, plain)) if x != y), 128)
            print(f'text {i} goes on: {speed:.1f} tokens/s with drafts, {each:.2f} for a step; {slow:.1f} without. {same} tokens are the same', flush=True)
            if same < 128:                              # rows are rounded another way beside others: is it more than that?
                text = texts[i]+plain[:same]
                read(s, text[:-1])
                logits = e.run([s], [text[-1:]], True, full=True)[0]
                best = np.argsort(-logits)[:3].tolist()
                print(f'  then {out[same]} with drafts and {plain[same]} without: read at once, the logits are {logits[out[same]]:.3f} and '
                      f'{logits[plain[same]]:.3f}, the best ones {[(k, round(float(logits[k]), 3)) for k in best]}', flush=True)
        self.draft_times(self.corpus(FRESH)[1])


class Flash(Release):
    """On all four cards. Each host has half of every expert (tools/convert/mistral5.py --share 0/2, 1/2), and most of these halves in its RAM."""
    NAME = 'mistral-5-flash'
    ROWS, PLACES = (2048, 4096, 8192), (0, 16384)       # 131,072 rows take half a minute: test_far()
    FLOW = dict(positions=(1 << 17)+(24 << 10), block=3, chunks=ROWS)      # as in a server: chunks take places from the experts of the steps

    def time_for(self, seconds):
        """Whether both hosts have so much time left of the six minutes that these tests give themselves."""
        left = 345-seconds-(time.monotonic()-BEGUN)
        return min(np.frombuffer(said, '<f4')[0] for said in self.engine.link.both(0, 1, np.array([left], '<f4').tobytes())) > 0

    def test_all(self):
        """What matters most first, for it takes three minutes to bring the weights: the answers of chunks, how long those of 4,096 and 8,192 rows take, then the
        answers of steps, and how long one takes for eight people, before and while the experts that they use get their places on the cards. Then where that
        time goes."""
        a, begin, texts = self.start((1 << 17)+(20 << 10), block=3, chunks=self.ROWS)
        text, (_, fresh) = sum(self.corpus(range(32))[1], []), self.corpus(FRESH)
        s, got = self.sequences[0], []
        for short in texts:
            s.tokens.clear()
            self.fill(s, short, len(short))
            got += self.behind(len(short))
        with self.subTest('chunks'):
            print('Each text as a chunk:')
            self.compare(np.array(got), a, begin)
        self.chunk_speed(text, 4096, 16384)
        self.chunk_speed(text, 8192, 16384)
        with self.subTest('chunks of two and four parts'):
            self.assertGreater(self.same_in(text[:8192], 4096, 8192), .9)
        with self.subTest('steps'):
            for s in self.sequences:
                s.tokens.clear()
            print('Texts in steps:')
            self.compare(self.feed(texts), a, begin)
        with self.subTest('steps and a chunk'):
            self.assertGreater(self.same_in(text[:4096], 32, 4096), .9)
        step, title = self.along(fresh, 256), f'{self.name}, 8 sequences'
        self.with_copies('8 sequences', step)
        self.with_copies('8 sequences, 64 steps later', step, lambda step: [step() for _ in range(192)])
        if self.time_for(55):
            self.chunk_times(text, 4096, (16384,))
        if self.time_for(25):
            step = self.along(fresh, 256)               # the first text was away
            self.with_copies('8 sequences, again', step, lambda step: measure.step(self.mesh, title, step))
        if self.time_for(18):
            self.chunk_speed(text, 2048, 16384)

    def test_prompts(self):
        """Prompts as a server reads them, whatever is left behind the large chunks: the next token is that behind the same rows in chunks of 2,048."""
        self.start(1 << 15, block=3, chunks=self.ROWS)
        e, s, text, same = self.engine, self.sequences[0], sum(self.corpus(range(8))[1], []), []
        for n in 4097, 5000, 6144, 6145, 8193, 13000:
            found, begun = [], time.monotonic()
            for whole in True, False:
                s.tokens.clear()
                if whole:
                    e.prefill([s], [text[:n-1]])
                else:
                    while (left := n-1-len(s.tokens)) > 32:
                        self.fill(s, text, min(2048, left//32*32))
                    if left:
                        e.run([s], [text[n-1-left:n-1]], False)
                found += e.run([s], [text[n-1:n]], True)
            same.append(found[0] == found[1])
            print(f'{n:,} tokens: the next one is {found[0]}, and {found[1]} behind chunks of 2,048 rows. {time.monotonic()-begun:.1f} s', flush=True)
        self.assertGreater(sum(same), 4)

    def test_far(self):
        """How long chunks of 8,192 rows take behind 16,384 and behind 131,072, and the steps of one person in four texts. Then what test_all() has of eight
        people, and where the time of such a chunk goes."""
        self.start((1 << 17)+(24 << 10), block=3, chunks=self.ROWS)
        text, (names, fresh) = 3*sum(self.corpus(range(32))[1], []), self.corpus(FRESH)
        for before in 16384, 1 << 17:
            self.chunk_speed(text, 8192, before)
        for name, one in zip(names[:4], fresh):
            self.with_copies(f'1 sequence, {name}', self.along([one], 256))
        if self.time_for(35):
            step = self.along(fresh, 256)
            self.with_copies('8 sequences', step)
            self.with_copies('8 sequences, 64 steps later', step, lambda step: [step() for _ in range(192)])
        if self.time_for(30):
            self.chunk_times(text, 8192, (16384,))

    def test_step(self):
        self.with_ram()


class Nano(Release):
    NAME = 'mistral-5-nano'
    ROWS = 2048, 4096

    def test_step(self):
        a, begin, texts = self.start()
        self.compare(self.feed(texts), a, begin)
        self.times(self.corpus(FRESH)[1])

    def test_one_card(self):
        self.with_ram()


if __name__ == '__main__':
    unittest.main()
