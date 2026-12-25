"""What the precision of an encoder of images does to the answers of the model. The same questions about the same pictures are read with the rows of
several encoders in the place of the pictures. All else is the same, to the program and its place in the memory:

    bin/rapidtt python -m tests.on_cards tests.test_image_answers.Released                           # qwen4-35b-a3b in config/active.json

With the rows of `exact` the model answers greedily. Then it reads this answer behind the rows of every encoder, always in the same steps, and what it
says there about the next token is compared with what it says for `exact`, position by position. Where some first choice is another one, the picture is
answered once more with these rows. Muse Glimmer takes 35 ms for a step: it gives itself five minutes (MINUTES). Mistral 5 Nano needs two cards (--cards 2) of a host
that has all of its experts, not only the half that each of two hosts reads for four cards.

Where the weights are on a host (MACHINE.weights), the folder of a model has image-questions.npz. The program that makes it is not here yet. It has 16 pictures
whose content is known (six pages of random characters, four bar charts, six grids of figures), with the prompt and the pixels of each, and its rows: `exact`,
without any rounding, `release`, with BF16 wherever the release has it, and others that imitate cards. Those of `card` come from the encoder of the engine.

The model rounds, too, and other steps round differently. What that does to an answer is measured with the rows of `exact`: `together`, a token of
every answer in a step, as answers() has written them, and `singly`, a token in a step. The same steps once more give the same bits."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import io
import json
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import nets, vision
from rapidtt.engine import Sequence, complete
from rapidtt.images import FIRST, Grid
from rapidtt.link import Alone
from rapidtt.nn.engine import Chunks, StepEngine
from rapidtt.spec import ACTIVE, MACHINE, PRECISION
from tests.nn_fake import Fake
from tests.nn_toy import EOS, Encoder, Toy
from tests.on_cards import cards
from tests.vision_reference import widen

MOST = 400                          # tokens of an answer that are compared
KINDS = 'page', 'grid', 'bars'      # how the names of the pictures begin
OWN = 'together', 'singly'          # with the rows of `exact`: what the rounding of the model does
MINUTES = {'muse-glimmer-1.5': 5}   # that the test gives itself for a model. 3 for the others


def brings_rows(encoder):
    """This class of an encoder, but an image can bring its rows, BF16 bits [tokens, hidden], in the place of its pixels."""
    class Given(encoder):
        def rows(self, grid, pixels):
            return pixels if pixels.ndim == 2 else (yield from super().rows(grid, pixels))
    return Given


def distance(rows, exact):
    """Of every row from the exact one, relative to its length."""
    return np.linalg.norm(rows-exact, axis=1)/np.linalg.norm(exact, axis=1)


def apart(exact, others):
    """Of two sets of logits [rows, vocab] for every row: KL(exact, others) in nats."""
    a, b = (x-x.max(1, keepdims=True) for x in (exact, others))
    p = np.exp(a)
    here, there = p.sum(1, dtype='d'), np.exp(b).sum(1, dtype='d')
    return (p*(a-b)).sum(1, dtype='d')/here+np.log(there/here)


def share(logits, tokens):
    """How likely each row finds its token."""
    a = logits-logits.max(1, keepdims=True)
    return np.exp(a[np.arange(len(a)), tokens])/np.exp(a).sum(1, dtype='d')


class Reader:
    """An engine whose encoder is of brings_rows(), and the questions: {NAME what: array}, of the names in `pictures`."""
    def __init__(self, engine, questions, ends, most=MOST):
        """ends: the tokens that end an answer."""
        self.engine, self.questions, self.ends, self.most = engine, questions, ends, most
        self.chunks, self.next, self.rows, self.pool = Chunks(engine), FIRST, {}, ThreadPoolExecutor(4)
        self.exact = {}             # name -> the logits behind the rows of `exact`, for so many tokens of the answer at a time as a step can have
        self.changed = []           # pictures for which the encoder has given other rows the second time

    def read(self, name, way):
        """A sequence behind the prompt, whose last token comes with the first step, and that token."""
        e, base, grid = self.engine, self.next, Grid(*map(int, self.questions[name+' grid']))
        prompt, given = self.questions[name+' prompt'], self.questions[f'{name} {"pixels" if way == "card" else "exact" if way in OWN else way}']
        self.next += grid.tokens
        ids, s = np.where(prompt >= FIRST, prompt-FIRST+base, prompt).tolist(), Sequence()
        e.add_image(base, grid, given)
        complete(e.encode_image(ids))
        if (self.rows.setdefault((name, way), e.images.ready[base]) != e.images.ready[base]).any():
            self.changed.append((name, way))
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], len(ids)+self.most)
        while (at := len(s.tokens)) < len(ids)-1:
            n = min(len(ids)-1-at, e.chunk_rows[-1])
            complete(self.chunks.run_chunk(ids, at, n, slot=e.slots[s]))
            s.tokens.extend(ids[at:at+n])
        e.drop_image(base)
        return s, ids[-1]

    def leave(self, s):
        self.engine.paged_kv.free_slot(self.engine.slots[s])
        self.engine.retire([s])

    def answers(self, asked, given=None):
        """The greedy answers to [(name, way)], one by one ((name, way), answer): a token of each in a step, as many at a time as there are slots, but
        those of `singly` alone. given: {name: answer} that are read in the same steps instead. Then this gives the logits before each of their tokens,
        [vocab] each, in the place of the answer."""
        slots, many = self.engine.slot_count, [key for key in asked if key[1] != 'singly']
        for here in (*(many[i:i+slots] for i in range(0, len(many), slots)), *([key] for key in asked if key[1] == 'singly')):
            read = [self.read(*key) for key in here]
            tokens, said = [[last] for _, last in read], [[] for _ in read]
            while live := [k for k, t in enumerate(tokens) if len(t) <= self.most and t[-1] not in self.ends or len(t) == 1]:
                out = self.engine.run([read[k][0] for k in live], [tokens[k][-1:] for k in live], True, full=bool(given))
                for k, x in zip(live, out):
                    said[k].append(x)
                    tokens[k].append(given[here[k][0]][len(said[k])-1] if given else x)
            for s, _ in read:
                self.leave(s)
            yield from zip(here, said)

    def logits(self, name, way, answer):
        """What the model says before each token of an answer: [tokens, vocab], for so many at a time as a step can have."""
        s, last = self.read(name, way)
        rows, e = [last, *answer[:-1]], self.engine
        each = 1 if way == 'singly' else e.micro
        for i in range(0, len(rows), e.micro):
            steps = [e.run([s], [rows[j:j+each]], True, full=True) for j in range(i, min(i+e.micro, len(rows)), each)]
            yield np.concatenate(steps) if len(steps) > 1 else steps[0]
        self.leave(s)

    def compare(self, name, answer, way, logits=None):
        """What comes to (KL, first choices, how likely the answer is) of every row. It is computed while the cards go on. logits: of logits(), None: the
        model reads the answer now. The first way of a picture has to be `exact`."""
        def one(exact, logits, tokens):
            logits = np.asarray(logits)
            return apart(exact, logits), logits.argmax(1), share(logits, tokens)
        each, exact, work = self.engine.micro, self.exact.setdefault(name, []), []
        for i, some in enumerate(self.logits(name, way, answer) if logits is None else logits):
            exact += [some] if way == 'exact' else []
            work.append(self.pool.submit(one, exact[i], some, np.array(answer[i*each:(i+1)*each])))
        return lambda: [np.concatenate(x) for x in zip(*(step.result() for step in work))]


def table(found, off):
    """Lines of Markdown: the pictures of each kind, and all together. found: {name: Reader.compare()}. off: {(name, way): how far each row of the
    picture is from the exact one}"""
    base, *ways = dict.fromkeys(way for of in found.values() for way in of)
    kinds = [kind for kind in KINDS if any(name.startswith(kind) for name in found)]
    yield ('| pictures | rows of | off by: the median | 95 % | the most | KL: the mean | 99 % | the most | the same first choice | the likelihood of a token '
           'differs by | the same answers |')
    yield '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    for kind in (*kinds, *['']*(len(kinds) > 1)):
        for way in ways:
            names = [name for name in found if name.startswith(kind) and way in found[name]]
            if not names:
                continue
            (_, first, exact), (kl, chosen, likely) = (map(np.concatenate, zip(*(found[name][w] for name in names))) for w in (base, way))
            same = sum((found[name][way][1] == found[name][base][1]).all() for name in names)
            far = 100*np.concatenate([off[name, way] for name in names])
            yield (f'| {len(names)} {kind or "all"}, {len(kl)} tokens | {way} | {np.median(far):.1f} % | {np.quantile(far, .95):.0f} % | {far.max():.0f} % | '
                   f'{kl.mean():.5f} | {np.quantile(kl, .99):.4f} | {kl.max():.3f} | {100*(chosen == first).mean():.2f} % ({(chosen != first).sum()} others) | '
                   f'{np.abs(likely-exact).mean():.5f} | {same} of {len(names)} |')


class Offline(unittest.TestCase):
    """Without cards and without a model: the tokens of nn_toy.py are hashes of all that they come from."""
    def test_toy(self):
        rng, grid, questions = np.random.default_rng(1), Grid(6, 9), {}
        for i, name in enumerate(('page1', 'grid1', 'bars1')):
            pixels = rng.integers(0, 256, (*grid.size, 3), np.uint8)
            exact = complete(Encoder(None, None).rows(grid, pixels))
            near = exact.copy()
            near[3, 0] ^= 1
            questions |= {name+' grid': (6, 9), name+' pixels': pixels, name+' exact': exact, name+' near': near,
                          name+' prompt': np.array([*rng.integers(100, 9000, 30*i+5), *grid.ids(FIRST), 7, 8])}
        e = StepEngine(Fake(), Alone(), Toy, None, slots=2, pool_tokens=8*4096, encoder=brings_rows(Encoder))
        self.addCleanup(e.close)
        reader, names = Reader(e, questions, (EOS,), most=40), ('page1', 'grid1', 'bars1')
        answers = {name: answer for (name, _), answer in reader.answers([(name, 'exact') for name in names])}
        found = {name: {way: reader.compare(name, answers[name], way)() for way in ('exact', 'singly', 'card', 'near')} for name in names}
        with patch.object(e, 'run', wraps=e.run) as run:
            self.assertEqual(list(reader.answers([(name, 'singly') for name in names])), [((name, 'singly'), answers[name]) for name in names])
            self.assertEqual({len(call.args[0]) for call in run.call_args_list}, {1})
        for (name, way), rows in reader.answers([(name, 'together') for name in names], answers):
            found[name][way] = reader.compare(name, answers[name], way, np.split(np.stack(rows), range(e.micro, len(rows), e.micro)))()
        for name in names:
            self.assertTrue(len(answers[name]) == 40 or answers[name][-1] == EOS)
            for way in 'exact', 'singly', 'card', 'together':
                kl, first, _ = found[name][way]
                self.assertEqual((kl.any(), first.tolist()), (False, answers[name]))
            kl, first, _ = found[name]['near']
            self.assertGreater(kl.min(), .1)                    # one bit of a row, and nothing behind it is the same
            self.assertLess((first == answers[name]).mean(), 1)
        off = {key: np.full(4, .5) for key in reader.rows}
        del found['grid1']['near']
        lines = list(table(found, off))
        self.assertEqual(len(lines), 2+4*4-1)
        self.assertRegex(lines[-3], r'^\| 3 all, \d+ tokens \| card \| 50.0 % \| 50 % \| 50 % \| 0.00000 .* 100.00 % \(0 others\) \| 0.00000 \| 3 of 3 \|$')
        self.assertEqual((e.paged_kv.used_count, reader.changed), (0, []))

    def test_apart(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 3, (2, 5, 900)).astype('f')
        p, q = (np.exp(x.astype('d'))/np.exp(x.astype('d')).sum(1, keepdims=True) for x in (a, b))
        np.testing.assert_allclose(apart(a, b), (p*np.log(p/q)).sum(1), rtol=1e-6)
        np.testing.assert_allclose(share(a, [1, 2, 3, 4, 5]), p[range(5), [1, 2, 3, 4, 5]], rtol=1e-6)
        self.assertEqual(apart(a, a).tolist(), [0]*5)


class Released(unittest.TestCase):
    """Each test prints its table. In JSON the greedy answers, every place where another way would have written something else, and how far its rows are
    off: the median, 95 % and the most. And all numbers of Reader.compare() and distance(), a file of np.savez in base85 for each picture."""
    @classmethod
    def setUpClass(cls):
        from rapidtt.nn.link import MeshLink
        from rapidtt.nn.weights import Weights
        folder = MACHINE.weights/ACTIVE['model']
        if not (folder/'image-questions.npz').exists():
            raise unittest.SkipTest(f'no {folder}/image-questions.npz')
        cls.began = start = time.monotonic()
        cls.questions, net = dict(np.load(folder/'image-questions.npz')), nets.graph()
        net = type(net.__name__, (net,), dict(model=replace(net.model, draft=None), block=0, chunks=net.chunks or (2048,)))
        mesh = cards(trace_bytes=net.trace_bytes, ring=net.ring)
        cls.addClassCleanup(mesh.close)
        link = MeshLink(mesh, None, None) if mesh.hosts > 1 else Alone()
        e = StepEngine(mesh, link, net, Weights(folder/PRECISION.name), pool_tokens=1 << 17, encoder=brings_rows(vision.Converted))
        cls.addClassCleanup(e.close)
        if not e.image_tokens:
            raise ValueError('here this model has no chunks, and only they take images')
        cls.reader = Reader(e, cls.questions, cls.questions['ends'].tolist())
        print(f'\n{ACTIVE["model"]}, {PRECISION.name}, {mesh.n} cards: ready in {time.monotonic()-start:.0f} s. {mesh.room()/1e9:.1f} GB are left on every card',
              flush=True)

    def test_pages(self):
        self.answer('page')

    def test_figures(self):
        self.answer('grid', 'bars')

    def answer(self, *kinds):
        reader, questions, say, start = self.reader, self.questions, partial(print, flush=True), time.monotonic()
        names = [key.removesuffix(' exact') for key in questions if key.endswith(' exact') and key.startswith(kinds)]
        given = dict.fromkeys(key.partition(' ')[2] for key in questions if key.startswith(tuple(names)))
        given = ['card', *(way for way in given if way not in ('prompt', 'grid', 'pixels', 'exact'))]
        answers = {name: answer for (name, _), answer in reader.answers([(name, 'exact') for name in names])}
        say(f'{len(names)} answers: {time.monotonic()-start:.0f} s')
        found, off, parted, each = {}, {}, [], reader.engine.micro
        for name in names:
            ways = ['exact', *(way for way in given if way == 'card' or f'{name} {way}' in questions), 'singly']
            found[name] = {way: reader.compare(name, answers[name], way) for way in ways}
        say(f'read as {", ".join(ways)}: {time.monotonic()-start:.0f} s')
        for (name, way), rows in reader.answers([(name, 'together') for name in names], answers):
            found[name][way] = reader.compare(name, answers[name], way, [rows[i:i+each] for i in range(0, len(rows), each)])
        for name in names:
            found[name] = of = {way: numbers() for way, numbers in found[name].items()}
            first, others, file = of['exact'][1], {}, io.BytesIO()
            for way, (kl, chosen, _) in of.items():
                off[name, way] = distance(widen(reader.rows[name, way]), widen(reader.rows[name, 'exact']))
                if len(at := np.flatnonzero(chosen != first)):
                    others[way] = [(int(i), int(chosen[i]), round(float(kl[i]), 4)) for i in at]
                    parted += [(name, way)]*(way != 'together')
            np.savez_compressed(file, **{way: np.float32(numbers) for way, numbers in of.items()}, **{way+' off': np.float32(off[name, way]) for way in of})
            say(f'{name}: {len(first)} tokens, {(first != answers[name]).sum()} of them not the first choice of a step that has more of them', *(
                f'{way}: rows off by {np.median(off[name, way]):.4f}, at most {off[name, way].max():.3f}; KL {kl.mean():.5f}, at most {kl.max():.3f}; '
                f'{len(others.get(way, ()))} other choices' for way, (kl, *_) in of.items() if way != 'exact'), sep='\n    ')
            far = {way: np.quantile(off[name, way], (.5, .95, 1)).round(5).tolist() for way in of}
            say('ANSWER '+json.dumps(dict(name=name, tokens=answers[name], others=others, off=far)))
            say(f'NUMBERS {name} {base64.b85encode(file.getvalue()).decode()}')
        say(f'{time.monotonic()-start:.0f} s\n\n'+'\n'.join(table(found, off))+'\n')
        more, until = reader.answers(parted), self.began+60*MINUTES.get(ACTIVE['model'], 3)-40
        while time.monotonic() < until and (one := next(more, None)):               # questions_read.py has a ? for an answer that is not there
            (name, way), tokens = one
            say('ANSWER '+json.dumps(dict(name=name, way=way, tokens=tokens)))
        self.assertEqual(reader.changed, [])


if __name__ == '__main__':
    unittest.main()
