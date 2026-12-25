"""The answers of Mistral 5 on cards against those of the release, in one table: the KL divergence, the first choices, and numbers that are not finite.

    bin/rapidtt python -m tests.on_cards tests.test_mistral5_answers.Nano --cards 2                  # on two cards, or on the four of two hosts
    bin/rapidtt python -m tests.on_cards tests.test_mistral5_answers.NanoOne                         # on one, and the times there
    tests.test_mistral5_answers.Flash runs on the four cards of two hosts.
    tools/sim 1 -m unittest tests.test_mistral5_answers.Small                                              that it runs, with small models

Eight short texts and one of 5,000 tokens, answers/texts.npz of tests/reference/mistral5_answers.py, are read in steps, the short ones beside each other as
those of eight people are, and again one after the other in chunks. The largest chunks, which only the long one fills, have a line of their own.
`exact` is the release without any rounding, `release` as it rounds itself. A set of weights is some way off already: config/precision says how far
without the rounding of the cards, and that is what the limits here come from. There are no answers of Flash for the long text: what steps and chunks give
for it is compared with each other.

The weights are those of `standard`, or with --model mistral-5-nano (or flash) --precision LEVEL of that level. RAPIDTT_SET names another set."""
import base64
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from rapidtt.nets import mistral5
from rapidtt.spec import MACHINE
from tests import test_mistral5_speed as speed          # its tests are not those of this file
from tests.mistral5_toy import Toy

KEEP = 64                                               # tokens of a row whose logits the answers have


def summed(logits):
    """The logsumexp of every row."""
    most = logits.max(1)
    return most+np.log(np.exp(logits-most[:, None]).sum(1))


def divergence(logits, sums, got, got_sums):
    """KL(the reference, the cards) of every row, from their logits [rows, KEEP] of the likeliest tokens of the reference, and the logsumexp of all. The
    other tokens count as one."""
    p, q = ((x-s[:, None]).astype('d') for x, s in ((logits, sums), (got, got_sums)))
    p, q = (np.concatenate([x, np.log(np.maximum(1-np.exp(x).sum(1, keepdims=True), 1e-9))], 1) for x in (p, q))
    return (np.exp(p)*(p-q)).sum(1)


class Answers(speed.Speed):
    limits = .02, .95                                   # of the KL against `exact`, and of the share of the same first choices
    expected = ''                                       # what the set gives without the rounding of the cards

    def read(self, how, ids, begin, wanted=None, quiet=0):
        """how: 'steps', 'single' for steps with one row of everybody, or so many rows in a chunk. Of every row: the likeliest token behind it, the logits of the tokens `wanted` [rows, k], and the
        logsumexp of all logits. And how many of all logits are not finite. begin: where the texts begin, and the end of the last one, which is the
        longest. In steps `wanted` can be what they find: the KEEP likeliest tokens of a row. They come last. quiet: of the first rows nothing is asked."""
        e, wrong, valid, find = self.engine, 0, 0, wanted is None
        wanted = np.zeros((len(ids), KEEP), int) if find else wanted
        got, logits, sums = np.zeros(len(ids), int), np.zeros(wanted.shape, 'f'), np.zeros(len(ids), 'f')
        texts = [*zip(begin, begin[1:])]

        def steps(some, most):
            """These texts beside each other, up to so many rows of each in a step."""
            nonlocal wrong
            people = [*zip(self.sequences, some)]
            for s, _ in people:
                s.tokens.clear()
            while True:
                runs, room = [], 32
                for s, (first, end) in people:
                    at = first+len(s.tokens)
                    if n := min(most, end-at, room):
                        runs.append((s, np.arange(at, at+n)))
                        room -= n
                if not runs:
                    return
                if runs[0][1][0] < quiet:
                    e.run([s for s, _ in runs], [ids[at].tolist() for _, at in runs], False)
                    continue
                all_, rows = e.run([s for s, _ in runs], [ids[at].tolist() for _, at in runs], True, full=True), np.concatenate([at for _, at in runs])
                wrong += np.count_nonzero(~np.isfinite(all_))
                if find:
                    wanted[rows] = np.argpartition(-all_, KEEP, 1)[:, :KEEP]
                got[rows], logits[rows], sums[rows] = all_.argmax(1), np.take_along_axis(all_, wanted[rows], 1), summed(all_)

        def counted(x, read=self.mesh.read):            # behind() reads the logits of 32 rows after the other. The last ones can have no token
            nonlocal wrong, valid
            parts = read(x)
            if parts[0].dtype.kind == 'f':
                bad = np.stack([~np.isfinite(part[..., :valid, :]) for part in parts])              # [cards of this host, hosts, 1, rows, words]
                if bad.any() and not wrong:
                    card, host, _, row, word = np.nonzero(bad)
                    tiles = {(int(c), int(h)): np.unique(word[(card == c) & (host == h)]//32) for c, h in set(zip(card, host))}
                    self.say(f'    the first that are not finite: {dict((k, (len(t), int(t[0]), int(t[-1]))) for k, t in tiles.items())} (card, host): tiles, the '
                             f'first, the last; {len(np.unique(row))} rows; {parts[card[0]][host[0], 0, row[0], word[0]]}')
                wrong += np.count_nonzero(bad)
                valid -= 32
            return parts
        if isinstance(how, str):
            steps(texts[:-1], 12 if how == 'steps' else 1)
            steps(texts[-1:], 32 if how == 'steps' else 1)
            return got, logits, sums, wrong, wanted
        s = self.sequences[0]
        for first, end in texts:
            s.tokens.clear()
            for at in range(first, end, how):
                rows = slice(max(at, quiet), min(at+how, end))
                valid = rows.stop-rows.start
                self.fill(s, ids[first:end].tolist(), rows.stop-at)
                if valid <= 0:
                    continue
                with patch.object(self.mesh, 'read', counted):
                    got[rows], logits[rows], sums[rows] = self.behind(rows.stop-at, wanted[rows], rows.start-at)
        return got, logits, sums, wrong, wanted

    def say(self, line):
        if self.mesh.first == 0:                        # the other rank has the same numbers
            print(line, flush=True)

    def apart(self, one, other, places=()):
        """How far apart two ways to read the same rows are: (the first choices, the logits of the same tokens, their logsumexp) of each. places: where parts end."""
        far, same = divergence(*one[1:], *other[1:]), one[0] == other[0]
        parts = ''.join(f' {far[b:e].mean():.4f} {100*same[b:e].mean():.1f}' for b, e in zip((0, *places), places))
        return (f'{len(far)} rows, KL {far.mean():.4f}, 95 % {np.quantile(far, .95):.4f}, most {far.max():.3f}, the same first choice in {100*same.mean():.1f} %'
                +(f'; by parts{parts}' if parts else ''))

    def alone(self, ids, quiet=0):
        """A text without answers: steps and the largest chunks against each other, behind the first `quiet` tokens."""
        start, begin = time.monotonic(), [0, len(ids)]
        *steps, wrong, top = self.read('steps', ids, begin, quiet=quiet)
        *chunks, more, _ = self.read(self.engine.chunk_rows[-1], ids, begin, top, quiet)
        steps, chunks = ([x[quiet:] for x in some] for some in (steps, chunks))
        self.say(f'a text of {len(ids)} tokens that has no answers, {time.monotonic()-start:.0f} s, not finite: {wrong} in steps, {more} in chunks\n'
                 f'  chunks against steps, behind the first {quiet}: {self.apart(steps, chunks, [*range(512, len(steps[0]), 512), len(steps[0])])}')
        self.assertEqual((wrong, more), (0, 0), 'logits that are not finite')
        self.assertGreater((steps[0] == chunks[0]).mean(), .95)

    def table(self, a, title, ways=()):
        """a: texts.npz of tests/reference/mistral5_answers.py. ways: of read(), if not steps and chunks. Every line is there as soon as it is known."""
        names, begin, found, steps = [name for name in ('exact', 'release') if f'{name}_top' in a], [0, *a['ends'].tolist()], [], None
        wanted, say, e = np.concatenate([a[f'{name}_top'] for name in names], 1), self.say, self.engine
        sizes = [n for n in e.chunk_rows if e.net.least(n) <= begin[-1]-begin[-2]]           # the longest text has to be long enough
        say(f'\n{title}, {self.mesh.n} cards{self.expected}\n  {"read in":13s} {"against":7s} {"rows":>5s} {"KL":>7s} {"95 %":>7s} {"most":>7s} {"first":>7s} '
            f'{"not finite":>10s} {"s":>4s}  KL and first of the texts of {", ".join(str(e-b) for b, e in zip(begin, begin[1:]))} tokens')
        for how in ways or ('steps', sizes[0], *sizes[-1:]*(len(sizes) > 1 and begin[-1]-begin[-2] > sizes[0])):
            way, skip = how if isinstance(how, str) else f'{how:,} at once', begin[-2] if how in sizes[1:] else 0
            texts, start = [(b-skip, e-skip) for b, e in zip(begin, begin[1:]) if b >= skip], time.monotonic()
            *there, wrong, _ = self.read(how, a['ids'][skip:], [0, *(e for _, e in texts)], wanted[skip:])
            first, logits, sums = there
            took, worst, rows = time.monotonic()-start, [], []
            for i, name in enumerate(names):
                top, all_ = a[f'{name}_top'][skip:, 0], a[f'{name}_all'][skip:]
                far, same = divergence(a[f'{name}_logits'][skip:], all_, logits[:, i*KEEP:][:, :KEEP], sums), first == top
                found.append((way, name, far.mean(), same.mean(), wrong))
                say(f'  {way:13s} {name:7s} {len(far):5d} {far.mean():7.4f} {np.quantile(far, .95):7.4f} {far.max():7.3f} {100*same.mean():5.1f} % {wrong:10d} '
                    f'{took:4.0f}  '+' '.join(f'{far[b:e].mean():.4f} {100*same[b:e].mean():.1f}' for b, e in texts))
                for row in np.argsort(-np.nan_to_num(far, nan=np.inf))[:3].tolist():
                    text = next(n for n, (_, e) in enumerate(texts) if row < e)
                    worst.append(f'{name} {far[row]:.3f} text {text+len(begin)-1-len(texts)} row {row-texts[text][0]} ({first[row]} for {top[row]})')
                rows.append(f'ROWS {how} {name} {base64.b85encode(zlib.compress(np.where(same, far, -far).astype("<f2").tobytes(), 9)).decode()}')
            there[1] = logits[:, :KEEP]
            if how == 'steps':
                steps = there
            else:
                say(f'    against steps: {self.apart([x[skip:] for x in steps], there)}')
            say('\n'.join([f'    the worst rows: {"; ".join(worst)}', *rows]))        # ROWS: the KL of all rows, negative where the first choice is another one
        self.same_places()
        for way, name, mean, same, wrong in found:
            with self.subTest(way, against=name):
                self.assertEqual(wrong, 0, 'logits that are not finite')
                if name == 'exact':
                    self.assertLess(mean, self.limits[0])
                    self.assertGreater(same, self.limits[1])


class Small(Answers):
    def check(self, name):
        toy = Toy(name)
        self.make(name, toy.model, toy.weights, 64 << 20, 1 << 16, 128, chunks=(64*speed.count(),), together=1)
        begin, logits = [0, *toy.answers['ends'].tolist()], toy.answers['logits']
        # The longest text is the last one, as in the answers of the release
        order = sorted(zip(begin, begin[1:]), key=lambda text: text[1]-text[0])
        rows = np.concatenate([np.arange(*text) for text in order])
        logits, ids = logits[rows], toy.answers['ids'][rows]
        top = np.argsort(-logits, 1, 'stable')[:, :KEEP]
        self.table(dict(ids=ids, ends=np.cumsum([e-b for b, e in order]), exact_top=top, exact_logits=np.take_along_axis(logits, top, 1),
                        exact_all=summed(logits)), name)
        self.alone(ids[-100:])

    def test_nano(self):
        self.check('nano')

    def test_flash(self):
        self.check('flash')


class Nano(Answers):
    NAME = 'mistral-5-nano'
    setUp, start, corpus, block = speed.Release.setUp, speed.Release.start, speed.Release.corpus, 0       # without its tests

    def test_answers(self, positions=8192):
        profile = Path(__file__).resolve().parents[1]/f'config/precision/{self.NAME}/{speed.SET}.json'
        if profile.exists():
            kl, same = json.loads(profile.read_text())['quality'].values()
            self.limits, self.expected = (1.5*kl+.002, same-.02), f'. Its profile says: KL {kl:.4f}, first {100*same:.1f} %'
        a, _, _ = self.start(positions, chunks=None, block=self.block)
        self.table(dict(a), f'{self.NAME} {speed.SET}')


class NanoOne(Nano):
    """On one card, with many of the experts in the RAM of the host: the answers, and with the same engine the time of chunks behind 16,384 tokens and of steps."""
    positions = 1 << 16

    def test_answers(self):
        super().test_answers(self.positions)
        e, homes, s = self.engine, self.engine.net.homes, self.sequences[0]

        def clock(name, work, times, rows, warm=1):
            for _ in range(warm):
                work()
            e.drain()
            came, start = homes.copied() if homes else 0, time.perf_counter()
            for _ in range(times):
                work()
            e.drain()
            took = (time.perf_counter()-start)/times
            self.say(f'  {name}: {1e3*took:.1f} ms, {rows/took:,.0f} tokens/s, {(homes.copied()-came)/times if homes else 0:.0f} experts from RAM, {times} times')
        self.say(f'{sum(512-len(stay) for stay in homes.stay) if homes else 0} experts live in RAM')
        # As a server reads it: chunks and steps for whatever is left. 5,000 rows are too few for a chunk of four parts
        a = np.load(self.folder/'answers/texts.npz')
        first, end = a['ends'][-2:].tolist()
        for n in 5000, 4100:
            s.tokens.clear()
            start = time.perf_counter()
            e.prefill([s], [a['ids'][first:first+n-1].tolist()])
            token, = e.run([s], [a['ids'][first+n-1:first+n].tolist()], True)
            top = a['exact_top'][first+n-1]
            self.say(f'  {n:,} tokens as a prompt: {time.perf_counter()-start:.2f} s, then {token}, place {top.tolist().index(token) if token in top else None} of the reference')
            self.assertIn(token, top[:3])
        text = sum(self.corpus(range(32))[1], [])
        s.tokens.clear()
        while len(s.tokens) < 1 << 14:
            self.fill(s, text, min(e.chunk_rows[-1], (1 << 14)-len(s.tokens)))
        for n in e.chunk_rows:
            clock(f'a chunk of {n:,} rows behind {len(s.tokens)+n:,}', lambda: self.fill(s, text, n), 2, n)
        for n in 1, 8:
            clock(f'a step for {n} x 1 row', self.along(self.corpus(speed.FRESH)[1][:n], 64), 64, n, 16)


class NanoImages(NanoOne):
    """The same on two cards as in a server that takes images: the encoder needs so much of the memory that some experts live in RAM. NanoOne has all of them on
    the cards there."""
    positions, block = 1 << 17, 3

    def setUp(self):
        self.enterContext(patch.object(mistral5, 'ENGINE', mistral5.ENGINE+1941*10**6))
        super().setUp()


class NanoNew(Nano):
    """With the set standard-new, while it is beside `standard` and has not taken its place."""
    def setUp(self):
        if (MACHINE.weights/self.NAME/'standard-new/index.json').exists():
            self.enterContext(patch.object(speed, 'SET', 'standard-new'))
        super().setUp()


class Flash(Nano):
    """On all four cards."""
    NAME, FLOW, flow_of = 'mistral-5-flash', speed.Flash.FLOW, speed.Release.flow_of

    def test_answers(self):
        super().test_answers()
        a = np.load(MACHINE.weights/'mistral-5-nano/answers/texts.npz')             # both have the same tokens
        self.alone(a['ids'][a['ends'][-2]:][:3072], 2048)           # there the attention with an index picks 2,048 rows

    def test_steps(self):
        """For whoever has changed what a step does, with the weights brought once: the answers of steps, also of single rows, as people get them, where the time goes
        (test_flow_steps() of tests/test_mistral5_speed.py), and how long a chunk takes. Nine minutes with tools.measure and the pass `time`."""
        a, _, _ = self.start(**self.FLOW)
        self.table(dict(a), f'{self.NAME} {speed.SET}', ('steps', 'single'))
        speed.Release.test_flow_steps(self)
        self.chunk_speed(sum(self.corpus(range(32))[1], []), 4096, 1 << 14)

    def test_server(self):
        """With as much on the cards as a server has there, the encoder of images too: the answers, how long chunks take, and what steps take for eight, four,
        two and one people with so many rows each, by how many experts come for them from RAM. Then which experts the rows of eight texts take: for whoever wants
        to compute what another way to keep them would do. Nine minutes, three and a half of which bring the weights."""
        begun, until = speed.BEGUN, 440
        with patch.object(mistral5, 'ENGINE', mistral5.ENGINE+1941*10**6):
            a, _, _ = self.start(1 << 17, chunks=None, block=3)
        e, homes, (names, texts) = self.engine, self.engine.net.homes, self.corpus(speed.FRESH)
        self.say(f'{sum(map(len, homes.stay))} experts have seats, there are {len(homes.spots)} places for the others, for {homes.rooms.tolist()} '
                 f'units: {np.bincount([kind for kind, *_ in homes.spots]).tolist()}. {homes.units.size} experts in all, of {homes.units.mean()/homes.rooms[-1]:.3f} of the units')
        self.table(dict(a), f'{self.NAME} {speed.SET}')
        long = sum(self.corpus(range(32))[1], [])
        for rows in e.chunk_rows[-2:]:
            self.chunk_speed(long, rows, 1 << 14)
        self.along(texts, 64)
        for people in 8, 4, 2, 1:
            some = [*zip(self.sequences, texts)][:people]
            for rows, times in (1, 64), (2, 48), (4, 32):
                self.with_copies(f'{people} x {rows} rows', lambda: e.run([s for s, _ in some], [t[len(s.tokens):][:rows] for s, t in some], True),
                                 lambda step: [step() for _ in range(times)])
        s, before = self.sequences[0], homes.counts()
        for name, text in zip(names, texts):
            s.tokens.clear()
            rows = []
            for token in text[:576]:
                e.run([s], [[token]], True)
                now = homes.counts()
                rows.append(now-before)
                before = now
                if len(rows) % 64 == 0 and not self.time_left(begun, until):
                    break
            taken = np.array(rows).astype('<i4')[:, :-1]                                # [rows, layers, experts]: the draft block has no part in it
            if (taken.sum(-1) != 10).any() or taken.max() > 1:
                self.say(f'{name}: {(taken.sum(-1) != 10).sum()} layers of rows without ten experts')
            ids = np.argsort(-taken, -1, 'stable')[..., :10].astype('<u2')
            self.say(f'ROUTES {name} {len(ids)} {base64.b85encode(zlib.compress(ids.transpose(1, 2, 0).tobytes(), 9)).decode()}')
            if not self.time_left(begun, until):
                break

    def time_left(self, begun, until):
        """Whether both hosts are still before this second of the run."""
        left = np.array([until-(time.monotonic()-begun)], '<f4')
        return min(np.frombuffer(said, '<f4')[0] for said in self.engine.link.both(0, 1, left.tobytes())) > 0


if __name__ == '__main__':
    unittest.main()
