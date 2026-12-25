"""Tokens a second of one person, of four and of eight who write at once, as the scheduler of the server lets them (nn/driver.py). There is no server.

What a model says changes with the lowest bits of its logits, and of one text much more can be drafted than of another: for that alone one person gets 20 % more
or less from another version of the code. So here everybody writes what the model has said once, whatever it says now: eight answers for each model, in
fixtures/said. Of them as many drafts are right in every version, and what is left is how fast it is. A broken model would be as fast: `same` tells how many % of
these tokens it would have said itself, and with fewer than 80 the test fails.

    bin/rapidtt python -m tests.on_cards tests.test_nn_said.Speed --cards 2                          # qwen4-35b-a3b, standard in config/active.json

The line SAID has it all. The answers of another model:

    python3 -m tests.test_nn_said questions qwen4-35b-a3b                                   # what it is asked, as tokens. It needs the release here, for the tokenizer
    bin/rapidtt python -m tests.on_cards tests.test_nn_said.Write > write.log 2>&1       # on the cards, that model in config/active.json. Then what it wrote comes into the file:
    python3 -m tests.test_nn_said answers qwen4-35b-a3b write.log
"""
import json
import lzma
import os
from pathlib import Path
import sys
import time
import unittest

TOKENS = 320                        # of an answer
SAID = Path(__file__).parent/'fixtures/said'


def read(model):
    """[{name, prompt, ids}]"""
    return json.loads(lzma.decompress((SAID/f'{model}.json.xz').read_bytes()))


def write(model, texts):
    SAID.mkdir(exist_ok=True)
    (SAID/f'{model}.json.xz').write_bytes(lzma.compress(json.dumps(texts, separators=(',', ':')).encode()))


def questions(model):
    """Those of tests/texts.py in the format of the model. It thinks little, for nobody waits for what comes behind so many tokens."""
    from importlib import import_module
    from rapidtt.chat_format import MODULES
    from rapidtt.spec import CONFIG, MACHINE
    from rapidtt.spec.model import load
    from tests.texts import questions
    tokenizer = import_module(f'rapidtt.formats.{MODULES[load(CONFIG/f"models/{model}.json").name]}').Tokenizer(MACHINE.releases[model])
    write(model, [dict(name=name, prompt=[int(i) for i in tokenizer.render_chat(messages, reasoning_effort='low').ids], ids=[]) for name, messages in questions().items()])


def answers(model, log):
    wrote = [json.loads(line.split('WROTE ', 1)[1]) for line in Path(log).read_text(errors='replace').splitlines() if 'WROTE {' in line]
    said = {w['name']: w['ids'] for w in wrote if w['model'] == model}
    texts = [dict(t, ids=said[t['name']][:TOKENS]) for t in read(model)]
    write(model, texts)
    print(model, {t['name']: (len(t['prompt']), len(t['ids'])) for t in texts})


def scheduler(engine):
    """A Driver that nobody asks anything but admit(). With `texts`, {the id of a request: tokens}, everybody goes on with what stands in his text."""
    from rapidtt.batch_driver import FLAG_IDLE
    from rapidtt.lookup import accepted
    from rapidtt.nn.driver import Driver
    from rapidtt.nn.engine import Chunks

    class Told(Driver):
        texts, steps_, same = {}, (), ()                # same: for the tokens that somebody got from his text, whether the model has chosen it, too

        def decide(self):
            return 0 if self.reqs or self.swapped else FLAG_IDLE, [], [], []

        def emit1(self, kind, **fields):
            if kind == 'error':
                raise RuntimeError(fields)

        def _draw(self, ends, drafts):
            drawn = super()._draw(ends, drafts)
            for l in ends:
                if text := self.texts.get(l.key.rid):
                    some = text[len(l.generated):][:len(drafts.get(l, ()))+1]
                    own, some = drawn[l][0] if drawn[l] else [None], some[:accepted(some, drafts.get(l, ()))]
                    self.same += [a == b for a, b in zip(own, some)]
                    drawn[l] = some, None
            return drawn

        def _finish(self, step):
            lives = [l for l in step.ends]
            super()._finish(step)
            self.steps_.append((time.monotonic(), sum(map(len, step.chunks.values())), {l.key.rid: (len(l.generated), l) for l in lives}))

        def ask(self, some, tokens):
            """some: {id: prompt}. Everybody at once, up to the end of all. Returns the steps: when each was over, its rows, and how much everybody had said"""
            from rapidtt.host_sampler import SamplingParams
            self.steps_, self.same = [], []
            sampling = SamplingParams(temperature=0).to_wire()
            self.admit([(dict(op='generate', id=name, max_tokens=tokens, mode='greedy', cache=False, sampling=sampling), prompt, ()) for name, prompt in some.items()])
            self.batch_loop()
            return self.steps_
    link, quiet = engine.link, open(os.devnull, 'w')
    return Told(engine, link, max_batch=8, dspark_multi=True, chunked_prefill=Chunks(engine) if engine.chunk_rows else None, out=quiet)


def together(d, texts, warm=4):
    """These people write at once. (tokens, s, steps, rows) from where all have said a few up to where the first one is done."""
    d.texts = {t['name']: t['ids'] for t in texts}
    steps, most = d.ask({t['name']: t['prompt'] for t in texts}, min(len(t['ids']) for t in texts)), {}
    told = []                                           # when, and how much each had said by then
    for at, rows, some in steps:
        most.update({name: n for name, (n, _) in some.items()})
        told.append((at, rows, dict(most)))
    begin = next(i for i, (*_, some) in enumerate(told) if len(some) == len(texts) and min(some.values()) >= warm)
    end = next(i for i, (*_, some) in enumerate(told) if max(some.values(), default=0) >= min(len(t['ids']) for t in texts))
    (t0, _, a), (t1, _, b) = told[begin], told[end]
    return sum(b.values())-sum(a.values()), t1-t0, end-begin, sum(rows for _, rows, _ in told[begin+1:end+1])


class Cards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rapidtt import nets
        from rapidtt.link import Alone
        from rapidtt.nn.engine import StepEngine
        from rapidtt.nn.link import MeshLink
        from rapidtt.nn.weights import Weights
        from rapidtt.spec import ACTIVE, MACHINE, MODEL
        from tests.on_cards import cards
        cls.name, cls.level = ACTIVE['model'], ACTIVE['precision']
        if MODEL.name not in nets.GRAPHS:                   # DeepSeek V4.1 has an engine of its own, and there are no answers of it in SAID
            raise unittest.SkipTest(f'{cls.name} is not a model of rapidtt/nn')
        cls.texts = read(cls.name)
        net, start = nets.graph(), time.monotonic()
        cls.addClassCleanup(nets.close, net)
        cls.mesh = cards(trace_bytes=net.trace_bytes, ring=net.ring)
        cls.addClassCleanup(cls.mesh.close)
        link = MeshLink(cls.mesh, None, None) if cls.mesh.hosts > 1 else Alone()
        cls.engine = StepEngine(cls.mesh, link, net, Weights(MACHINE.weights/cls.name/cls.level), slots=8, pool_tokens=1 << 17)
        cls.addClassCleanup(cls.engine.close)
        print(f'{cls.name} {cls.level} on {cls.mesh.n} cards, ready after {time.monotonic()-start:.0f} s', flush=True)


class Write(Cards):
    def write(self):
        """{name: what the model answers}"""
        steps = scheduler(self.engine).ask({t['name']: t['prompt'] for t in self.texts}, TOKENS)
        return {name: list(map(int, l.generated)) for *_, some in steps for name, (_, l) in some.items()}

    def test_write(self):
        said = self.write()
        for name, ids in said.items():
            print('WROTE', json.dumps(dict(model=self.name, name=name, ids=ids)), flush=True)
        self.assertEqual({*said}, {t['name'] for t in self.texts})


class Speed(Cards):
    def test_speed(self):
        d, found = scheduler(self.engine), dict(model=self.name, level=self.level, cards=self.mesh.n, tokens_s={}, a_step={}, ms={}, rows={}, same={})
        for many in 1, 4, 8:
            groups, each, same = [self.texts[i:i+many] for i in range(0, len(self.texts), many)], [], []
            for some in groups:
                each.append(together(d, some))
                same += d.same
            tokens, s, steps, rows = map(sum, zip(*each))
            found['tokens_s'][many], found['a_step'][many] = round(tokens/s, 1), round(tokens/steps, 2)
            found['ms'][many], found['rows'][many] = round(1e3*s/steps, 2), round(rows/steps, 1)
            found['same'][many] = round(100*sum(same)/len(same), 1)
            if many == 1:
                found['texts'] = {t['name']: round(n/s, 1) for (t,), (n, s, *_) in zip(groups, each)}
        print('SAID', json.dumps(found), flush=True)
        self.assertGreater(min(found['same'].values()), 80, 'the model says something else than what it has said once')


class Toy(unittest.TestCase):
    def test_everybody_writes_his_text(self):
        """With a model that would say something else, and drafts that are right now and then."""
        import random
        from tests.test_nn_engine import engine
        rng, e = random.Random(4), engine(slots=8, pool=16*4096)
        texts = [dict(name=str(i), prompt=[rng.randrange(5, 200) for _ in range(20+3*i)], ids=[rng.randrange(5, 200) for _ in range(60)]) for i in range(8)]
        d, drafts, asked = scheduler(e), e.draft_multi, []

        def some_are_right(entries, depth):
            found = drafts(entries, depth)
            for draft, (slot, position, _) in zip(found or (), entries):
                text = next(t for t in texts for l in [d.reqs.get(t['name'])] if l and e.slots[l.live.seq] == slot)
                right = rng.randrange(depth+1)
                draft[:right] = text['ids'][position+1-len(text['prompt']):][:right]
                asked.append(right)
            return found
        e.draft_multi = some_are_right
        for many in 1, 4, 8:
            tokens, seconds, steps, rows = together(d, texts[:many])
            *_, last = d.steps_
            said = {name: l.generated for *_, some in d.steps_ for name, (_, l) in some.items()}
            self.assertEqual(said, {t['name']: t['ids'] for t in texts[:many]})
            self.assertTrue(0 < steps <= tokens <= rows and seconds > 0, (tokens, seconds, steps, rows))
            self.assertLess(sum(d.same)/len(d.same), .5)                # it would say something else
        self.assertGreater(sum(asked), 20)
        d.texts = {}
        *_, last = d.ask({t['name']: t['prompt'] for t in texts[:1]}, 40)
        own = [int(i) for _, l in last[-1].values() for i in l.generated]
        together(d, [dict(texts[0], ids=own)])
        self.assertTrue(len(d.same) >= len(own)-1 and all(d.same), 'it says what it has said')


if __name__ == '__main__':
    dict(questions=questions, answers=answers)[sys.argv[1]](*sys.argv[2:])
