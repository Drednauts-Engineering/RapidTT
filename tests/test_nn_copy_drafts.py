"""Drafts from the text itself (nn/driver.py, Driver._copy) on the cards: what one person gets without and with them when he writes a file again, changes it,
calls tools and explains in Japanese, and that he gets the same words. The texts are from the git history of this repository. Then the answers of
test_nn_said both ways: ordinary text must not get slower.

    bin/rapidtt python -m tests.on_cards tests.test_nn_copy_drafts.Cards                             # qwen4-35b-a3b, standard in config/active.json

    python3 -m tests.test_nn_copy_drafts qwen4-35b-a3b      # makes the texts, as tokens. It needs the release here, for the tokenizer

Cards.test_taken_back: the words and logits behind steps of which most rows are taken back, against steps of one row. A step of another width rounds in
another way, so words that are nearly as likely as each other can change places. A state that has not come back would change much more.
"""
import json
import lzma
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy as np

from tests import test_nn_said

AT = '691b626'                      # the commit whose files are read
TOKENS = 600                        # of an answer at most
TEXTS = Path(__file__).parent/'fixtures/copies'


def read(model):
    """{name: the tokens of a prompt}"""
    return json.loads(lzma.decompress((TEXTS/f'{model}.json.xz').read_bytes()))


def prompts():
    """{name: (messages, tools)}"""
    def git(*args):
        return subprocess.run(['git', *args], check=True, capture_output=True, text=True).stdout

    def tool(name, **parameters):
        return dict(type='function', function=dict(name=name, parameters=dict(
            type='object', required=list(parameters), properties={n: dict(type='string', description=d) for n, d in parameters.items()})))

    def called(n, name, arguments, result):
        return [dict(role='assistant', content='', tool_calls=[dict(id=f'call_{n}', type='function', function=dict(name=name, arguments=json.dumps(arguments)))]),
                dict(role='tool', tool_call_id=f'call_{n}', content=result)]

    def opened(ask, path):
        return [dict(role='user', content=ask), *called(1, 'read_file', dict(path=path), git('show', f'{AT}:{path}'))]
    reading = tool('read_file', path='the file')
    log = git('log', '--format=%h %s', '-8', AT)
    return dict(
        rewrite=(opened('Give every method of rapidtt/nn/next.py that has no docstring a short one, and write the whole file with write_file.',
                        'rapidtt/nn/next.py'), [reading, tool('write_file', path='the file', content='all of it')]),
        edit=(opened('In rapidtt/nn/link.py, give every local variable with a name of one or two letters a longer name. Use edit_file, one call for each '
                     'function, with the whole function as oldText.', 'rapidtt/nn/link.py'),
              [reading, tool('edit_file', path='the file', oldText='as it is now', newText='what it becomes')]),
        tools=([dict(role='user', content='What have the last commits changed? Look at each of them with its own call of shell: git show --stat <hash>. '
                                          'Make all the calls at once.'),
                *called(1, 'shell', dict(command=f"git log --format='%h %s' -8 {AT}"), log)], [tool('shell', command='the command')]),
        japanese=([dict(role='user', content='次のコミットは何をどう速くしたのか、日本語で順を追って説明してください。\n\n'+git('show', 'ad498bf'))], None))


def make(model):
    from importlib import import_module
    from rapidtt.chat_format import MODULES
    from rapidtt.spec import CONFIG, MACHINE
    from rapidtt.spec.model import load
    tokenizer = import_module(f'rapidtt.formats.{MODULES[load(CONFIG/f"models/{model}.json").name]}').Tokenizer(MACHINE.releases[model])
    texts = {name: [int(i) for i in tokenizer.render_chat(messages, tools=tools, reasoning_effort='off').ids] for name, (messages, tools) in prompts().items()}
    TEXTS.mkdir(exist_ok=True)
    (TEXTS/f'{model}.json.xz').write_bytes(lzma.compress(json.dumps(texts, separators=(',', ':')).encode()))
    print({name: len(ids) for name, ids in texts.items()})


def alone(d, name, prompt, tokens):
    """One person: the tokens of his answer, and what its steps were like, from the first token on."""
    steps, finish = [], d._finish

    def counted(step):
        before = {l: len(l.generated) for l in step.ends}
        finish(step)
        for l, n in before.items():
            steps.append((time.monotonic(), len(step.ends[l])-1, len(l.generated)-n-1, l in step.quoted, l))
    d._finish, d.texts = counted, {}
    try:
        d.ask({name: prompt}, tokens)
    finally:
        del d._finish
    said, seconds = list(map(int, steps[-1][4].generated)), steps[-1][0]-steps[0][0]
    drafts = {copied: [(proposed, right) for _, proposed, right, c, _ in steps[1:] if c == copied] for copied in (False, True)}
    return said, dict(tokens=len(said), tokens_s=round((len(said)-1-max(0, steps[0][2]))/seconds, 1) if seconds else 0, steps=len(steps)-1,
                      ms=round(1e3*seconds/max(1, len(steps)-1), 2), copy_steps=len(drafts[True]), copied=sum(r for _, r in drafts[True]),
                      copy_rows=sum(p for p, _ in drafts[True]), model_right=sum(r for _, r in drafts[False]), model_rows=sum(p for p, _ in drafts[False]))


def four(d, texts, tokens=TOKENS):
    """{name: {'without': ..., 'with': ..., 'differs': the first token that is another one, or None}}"""
    found, said = {}, {}
    for copying in False, True:
        d.copying = copying
        for name, prompt in texts.items():
            said[name, copying], found.setdefault(name, {})['with' if copying else 'without'] = alone(d, name, prompt, tokens)
    for name in texts:
        a, b = said[name, False], said[name, True]
        found[name]['differs'] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
    return found


def speeds(d, texts, many=(1, 8)):
    """test_nn_said.Speed, without and with."""
    found = {}
    for copying in False, True:
        d.copying = copying
        for n in many:
            groups = [texts[i:i+n] for i in range(0, len(texts), n)]
            tokens, seconds, steps, rows = map(sum, zip(*(test_nn_said.together(d, some) for some in groups)))
            found[f'{"with" if copying else "without"} {n}'] = dict(tokens_s=round(tokens/seconds, 1), a_step=round(tokens/steps, 2),
                                                                    ms=round(1e3*seconds/steps, 2), rows=round(rows/steps, 1))
    return found


def taken_back(e, prompt, tokens, ways):
    """Greedy steps of one row say `tokens` words behind the prompt. Then for each of `ways`, {name: (rows of a step, least and most of them that are
    right)}, another sequence reads these words in such steps, and takes back the rows behind those. {name: how its logits differ from those of the first}"""
    from rapidtt.engine import Sequence

    def rows_of(chunk, s):
        e.paged_kv.allocate_for_slot(e.slots[s], len(s.tokens)+len(chunk))
        return e.run([s], [chunk], True, full=True)

    def started():
        s = Sequence()
        e.prefill([s], [prompt[:-1]])
        return s

    def ended(s):
        slot = e.slots[s]
        e.retire([s])
        e.paged_kv.free_slot(slot)

    def chances(y):
        y = y.astype(float)-y.max()
        return y-np.log(np.exp(y).sum())
    s, words, first = started(), [prompt[-1]], []
    for _ in range(tokens):
        first.append(chances(rows_of([words[-1]], s)[0]))
        words.append(int(first[-1].argmax()))
    ended(s)
    best = [np.sort(np.partition(y, -2)[-2:]) for y in first]
    found = dict(smallest_margin=round(float(min(b-a for a, b in best)), 4))
    for name, (rows, least, most) in ways.items():
        s, rng, at, kl, other = started(), np.random.default_rng(1), 0, [], []
        while at < tokens:
            right = min(int(rng.integers(least, most+1)), tokens-at)
            wrong = [int(w) for w in rng.integers(5, e.vocab, rows-right)]
            y = rows_of(words[at:at+right]+wrong, s)
            for i in range(right):
                mine = chances(y[i])
                kl.append(float((np.exp(first[at+i])*(first[at+i]-mine)).sum()))
                if mine.argmax() != first[at+i].argmax():
                    other.append((at+i, round(float(best[at+i][1]-best[at+i][0]), 4)))
            if rows > right:
                del s.tokens[right-rows:]
            at += right
        ended(s)
        found[name] = dict(kl_mean=float(f'{np.mean(kl):.2e}'), kl_max=float(f'{np.max(kl):.2e}'), other_words=len(other),
                           where_and_margin_there=other[:6])
    return found


class Cards(test_nn_said.Cards):
    def test_taken_back(self):
        ways = {'model drafts: 5 rows, 1-5 right': (5, 1, 5), 'a copy missed: 32 rows, 1-8 right': (32, 1, 8), 'a copy: 32 rows, all right': (32, 32, 32)}
        print('BACK', json.dumps(taken_back(self.engine, read(self.name)['japanese'], 256, ways)), flush=True)

    def test_copies(self):
        d = test_nn_said.scheduler(self.engine)
        texts = read(self.name)
        alone(d, 'warm', texts['tools'], 32)
        for name, found in four(d, texts).items():
            print('COPY', json.dumps(dict(model=self.name, cards=self.mesh.n, text=name, **found)), flush=True)
        print('SAID', json.dumps(speeds(d, self.texts)), flush=True)


class Toy(unittest.TestCase):
    def test_taken_back(self):
        from tests.test_nn_engine import engine
        e = engine(slots=8, pool=16*4096)
        found = taken_back(e, [5+i % 90 for i in range(200)], 40, dict(a=(16, 1, 8), b=(4, 1, 4)))
        self.assertEqual([(found[n]['other_words'], found[n]['kl_max']) for n in 'ab'], [(0, 0), (0, 0)])

    def test_the_measurement(self):
        import random
        from tests.test_nn_engine import engine
        rng, e = random.Random(4), engine(slots=8, pool=16*4096)
        d = test_nn_said.scheduler(e)
        text = [rng.randrange(5, 200) for _ in range(50)]
        found = four(d, dict(a=text*3, b=text), 40)
        self.assertEqual([found[name]['differs'] for name in found], [None, None])
        self.assertEqual(found['a']['without']['tokens'], 40)
        said = [dict(name=str(i), prompt=[rng.randrange(5, 200) for _ in range(20+3*i)], ids=[rng.randrange(5, 200) for _ in range(60)]) for i in range(8)]
        self.assertEqual([*speeds(d, said)], ['without 1', 'without 8', 'with 1', 'with 8'])


if __name__ == '__main__':
    make(*sys.argv[1:])
