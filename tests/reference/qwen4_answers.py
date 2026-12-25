"""Answers of the release of Qwen4-35B-A3B, to compare the cards with, and what rounding its weights costs.

    python -m tests.reference.qwen4_answers RELEASE OUT                         the answers: texts.npz, layer-NN.npz
    python -m tests.reference.qwen4_answers RELEASE OUT --quality SET TABLE     how other numbers answer the same texts: quality.json. With --name NAME
                                                                                only the weights of SET, which get this name there
    python -m tests.reference.qwen4_answers RELEASE OUT --draft                 how often the draft layer is right, one to four tokens ahead
    python -m tests.reference.qwen4_answers RELEASE OUT --greedy FILE           whether the answers in FILE are the greedy ones: a list of
                                                                                [tokens of the prompt, tokens of the answer] in JSON

texts.npz has for every row of the texts in qwen4_texts.py
    ids; ends [texts], the row behind the last one of each text; names
    top, logits [rows, 20]      the likeliest next tokens, and their logits
    all [rows]                  the logarithm of the sum of e^logit over all tokens
    loss [rows]                 -log p of the token that follows, NaN in the last row of a text
    rows [rows, hidden]         what the head reads
streams.npy the residual streams behind the last layer, for the rows of the short texts, and layer-NN.npz for the first 64 rows of the
texts in PARTS
    streams                     behind the layer; those before it are in the file of the layer before
    mixer_x, mixer_y, mixer_take, moe_x, moe_y, moe_take
                                what a part reads and gives, and how much of that every stream takes
    experts, weights            that the router chose, the best first
    ngram_rows, ngram_y         layer 1: the rows of the table, and what they add to the streams first of all

The first needs the tokenizer of the release and so the environment with PyTorch, the second librapidtt.so. All is computed with NumPy. A
run over all texts takes some minutes and less than 10 GB: the weights come from the disk layer by layer.
"""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from rapidtt.spec import CONFIG
from rapidtt.spec.precision import Formats, load
from tests import qwen4_reference as parts
from tools.convert.release import Release

from . import qwen4
from .qwen4 import Exact, Model, Rounded, Sequence, Set, bf16, by_rows

KEEP, ROWS = 20, 64
PARTS = 1, 3                        # the numbers of the texts whose parts are kept


def log_sum(x):
    top = x.max(-1, keepdims=True)
    return top[..., 0]+np.log(np.exp(x-top).sum(-1))


class Answers:
    """What this file made, for the tests of the cards."""
    def __init__(self, folder):
        self.folder = Path(folder)
        with np.load(self.folder/'texts.npz') as t:
            self.texts = {name: t[name] for name in t.files if name != 'rows'}
        self.names = self.texts['names'].tolist()

    def span(self, text):
        """The rows of a text. text: its number, or its name."""
        i, ends = self.names.index(text) if isinstance(text, str) else text, self.texts['ends']
        return slice(int(ends[i-1]) if i else 0, int(ends[i]))

    def ids(self, text):
        return self.texts['ids'][self.span(text)]

    def layer(self, number):
        return np.load(self.folder/f'layer-{number:02d}.npz')

    def compare(self, text, logits, first=0):
        """logits [rows, vocab]: what the cards say for the rows of a text from `first` on. top1: the share of rows with the same first
        choice. kl: of the two distributions, with the tokens beyond the best 20 taken as one, so the true one is a little larger."""
        at = self.span(text)
        at = slice(at.start+first, at.start+first+len(logits))
        ids, logits = self.texts['top'][at], np.asarray(logits, 'd')
        p = self.texts['logits'][at]-self.texts['all'][at, None].astype('d')
        q = np.take_along_axis(logits, ids, 1)-log_sum(logits)[:, None]
        rest = [np.log(np.maximum(1-np.exp(x).sum(1), 1e-12)) for x in (p, q)]
        kl = (np.exp(p)*(p-q)).sum(1)+np.exp(rest[0])*(rest[0]-rest[1])
        return dict(top1=float((logits.argmax(1) == ids[:, 0]).mean()), kl=float(kl.mean()), first=(logits.argmax(1) == ids[:, 0]), kls=kl)


def run(model, texts):
    """The rows that the head reads, for all rows of the texts."""
    return model.read(model([Sequence(model) for _ in texts], texts))


def beside(model, texts, processes=3):
    """The same, faster: in processes that each have some of the texts, about as many rows. Threads of one Python wait for each other."""
    rows, mine = [0]*processes, [[] for _ in range(processes)]
    for i in sorted(range(len(texts)), key=lambda i: -len(texts[i])):
        to = int(np.argmin(rows))
        mine[to].append(i)
        rows[to] += len(texts[i])
    with get_context('fork').Pool(processes, _begin, [model, texts]) as pool:       # they have them already: nothing of it is sent
        got = pool.map(_some, mine, 1)
    parts = {i: part for some, x in zip(mine, got) for i, part in zip(some, np.split(x, np.cumsum([len(texts[i]) for i in some])[:-1]))}
    return np.concatenate([parts[i] for i in range(len(texts))])


def _begin(*work):
    global WORK
    WORK, qwen4.THREADS, parts.THREADS = work, 2, 2


def _some(which):
    model, texts = WORK
    return run(model, [texts[i] for i in which])


def progress(label):
    start = time.time()

    def note(name, value):
        if name.startswith('layers.') and name.count('.') == 1:
            print(f'{label}: {time.time()-start:5.0f} s  layer {name.split(".")[1]}', flush=True)
    return note


def answers(exact, out, texts, names):
    out.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(t) for t in texts])
    kept, seen, tell = np.concatenate([np.arange(ends[i]-len(texts[i]), ends[i])[:ROWS] for i in PARTS]), {}, progress('answers')

    def note(name, value):
        _, layer, *part = name.split('.')
        tell(name, value)
        if part[:1] == ['ngram']:
            seen.setdefault('ngram_'+part[1], []).append(value)     # text by text
            return
        seen[part[0] if part else 'streams'] = value[kept].copy()
        if not part:
            for key in [key for key in seen if key.startswith('ngram_')]:
                seen[key] = np.concatenate(seen[key])[kept]
            np.savez(out/f'layer-{int(layer):02d}.npz', **seen)
            seen.clear()
    model = Model(exact, note=note)
    streams = model([Sequence(model) for _ in texts], texts)
    np.save(out/'streams.npy', streams[:ends[-2]])
    rows, head, ids = model.read(streams), exact('head'), np.concatenate(texts)

    def ask(part):
        logits = rows[part] @ head
        top = np.argpartition(-logits, KEEP, 1)[:, :KEEP]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(logits, top, 1), 1, kind='stable'), 1)
        all_, after = log_sum(logits.astype('d')), np.minimum(np.arange(part.start, part.stop)+1, len(ids)-1)
        return top.astype(np.int32), np.take_along_axis(logits, top, 1), all_, all_-logits[np.arange(len(logits)), ids[after]]
    top, best, all_, loss = by_rows(ask, len(rows), 32)
    loss[ends-1] = np.nan
    np.savez(out/'texts.npz', ids=ids.astype(np.int32), ends=ends, names=np.array(names), kept=kept, rows=rows, loss=loss, top=top,
             logits=best, all=all_)
    made = Answers(out)
    for name in names:
        at = made.span(name)
        right = made.texts['top'][at][:-1, 0] == ids[at][1:]
        print(f'{name:18s} {at.stop-at.start:5d} tokens: loss {np.nanmean(loss[at]):.3f}, first choice right {right.mean():.3f}',
              flush=True)


# ---- what rounding costs -----------------------------------------------------------------------------------------------
def distance(rows, head, others, other_head):
    """For every row whether both have the same first choice, and KL(rows, others) over all tokens."""
    def ask(part):
        a, b = (rows[part] @ head).astype('d'), (others[part] @ other_head).astype('d')
        same = a.argmax(1) == b.argmax(1)
        a, b = (x-log_sum(x)[:, None] for x in (a, b))
        return same, (np.exp(a)*(a-b)).sum(1)
    return by_rows(ask, len(rows), 32)


def quality(exact, out, sets, only=None):
    """only: the name of the set, if nothing else shall be tried."""
    made, head = Answers(out), exact('head')
    with np.load(out/'texts.npz') as t:
        rows = t['rows']
    texts = [made.ids(name) for name in made.names]
    high, standard = (load(CONFIG/f'precision/qwen4-35b-a3b/{name}.json', None) for name in ('high', 'standard'))
    low = Formats('low', {k: 'bfp4' if v == 'bfp8' else v for k, v in high.value.items()}, None)
    gates = Formats('gates', {'*read.down': 'bfp4', '*read.up': 'bfp4', **standard.value}, None)
    models = {'BF16 between the parts': Model(exact, keep=bf16), '8 bits': Model(Rounded(exact, high)),
              'standard: experts 4 bits, others 8': Model(Set(*sets)), '4 bits': Model(Rounded(exact, low)),
              'standard, and BF16 between the parts': Model(Set(*sets), keep=bf16),
              'standard, the gates 4 bits, too': Model(Rounded(exact, gates))}
    if only:
        models = {only: Model(Set(*sets))}
    path = out/'quality.json'
    table = json.loads(path.read_text()) if path.exists() else {}
    for name, model in models.items():
        if name not in table:
            model.note = progress(name)
            got = beside(model, texts)
            np.save(out/f'rows-{len(table)}.npy', got)
            same, kl = distance(rows, head, got, model.w('head'))
            spans = {text: made.span(text) for text in made.names}
            spans['all short ones'] = slice(0, spans[made.names[-1]].start)
            table[name] = {text: dict(top1=float(same[at].mean()), kl=float(kl[at].mean())) for text, at in spans.items()}
            path.write_text(json.dumps(table, indent=1))
        print(name, *(f'{text:18s} first choice {v["top1"]:.4f}  KL {v["kl"]:.5f}' for text, v in table[name].items()), sep='\n    ',
              flush=True)


# ---- the draft layer ---------------------------------------------------------------------------------------------------
def acceptance(proposals, tokens, choices):
    """How many proposals behind the rows of a text could be checked, and how many of them were right [2, depth]. tokens: the text.
    choices: the first choice of the model behind every row. The proposals behind a row start with the token of the text there. One further
    ahead counts only where all before it were right, and the text goes on with them: only then `choices` says what the model would say."""
    n, depth = proposals.shape
    counts, alive = np.zeros((2, depth), int), np.arange(n)
    for d in range(depth):
        alive = alive[alive+d+1 < len(tokens)]
        right = proposals[alive, d] == choices[alive+d+1]
        counts[:, d] = len(alive), right.sum()
        alive = alive[right]
        alive = alive[alive+d+2 < len(tokens)]
        alive = alive[tokens[alive+d+2] == choices[alive+d+1]]
    return counts


def draft(weights, out, depth=4):
    made = Answers(out)
    texts, choices, ends = [made.ids(name) for name in made.names[:-1]], made.texts['top'][:, 0], np.cumsum([0, *made.texts['ends'][:-1]])
    found = Model(weights).proposals(texts, np.load(out/'streams.npy'), depth)
    counts, first = [], 0
    for name, ids in zip(made.names, texts):
        counts.append(acceptance(found[first:first+len(ids)-1], ids, choices[made.span(name)]))
        first += len(ids)-1
    for name, c in zip((*made.names[:-1], 'all'), (*counts, sum(counts))):
        rate = c[1]/np.maximum(c[0], 1)
        print(f'{name:18s} right one to {depth} ahead, if those before are:', ' '.join(f'{r:.3f} ({n})' for r, n in zip(rate, c[0])),
              ' tokens of a step:', ' '.join(f'{x:.2f}' for x in 1+np.cumsum(np.cumprod(rate))), flush=True)
    return counts


# ---- greedy answers ----------------------------------------------------------------------------------------------------
def greedy(model, pairs):
    """Whether answers are what the model says greedily: every token has to be the first choice behind those before it, so one run over
    prompt and answer is enough. pairs: [(tokens of the prompt, tokens of the answer)]. Returns for each of them a list of the tokens
    that are not: (number of the token in the answer, the token, the first choice, how much larger its logit is)."""
    texts = [np.concatenate([prompt, answer[:-1]]).astype(np.int64) for prompt, answer in pairs]
    rows, head, wrong = run(model, texts), model.w('head'), []
    for end, (_, answer) in zip(np.cumsum([len(t) for t in texts]), pairs):
        mine, answer = rows[end-len(answer):end], np.asarray(answer)

        def ask(part):
            logits = mine[part] @ head
            return logits.argmax(1), logits.max(1)-logits[np.arange(len(logits)), answer[part]]
        first, less = by_rows(ask, len(answer), 32)
        wrong.append([(int(i), int(answer[i]), int(first[i]), float(less[i])) for i in np.flatnonzero(less > 0)])
    return wrong


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('release', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--quality', nargs=2, metavar=('SET', 'TABLE'))
    p.add_argument('--name', help='with --quality')
    p.add_argument('--draft', action='store_true')
    p.add_argument('--greedy', type=Path)
    a = p.parse_args()
    exact = Exact(Release(a.release))
    if a.quality:
        quality(exact, a.out, a.quality, a.name)
    elif a.draft:
        draft(exact, a.out)
    elif a.greedy:
        pairs = json.loads(a.greedy.read_text())
        for i, wrong in enumerate(greedy(Model(exact, note=progress('greedy')), pairs)):
            print(f'answer {i}: {len(pairs[i][1])-len(wrong)} of {len(pairs[i][1])} tokens are the first choice', *wrong[:5], sep='\n    ')
    else:
        from .qwen4_texts import NAMES, texts
        answers(exact, a.out, [np.asarray(t) for t in texts(a.release)], NAMES)


if __name__ == '__main__':
    main()
