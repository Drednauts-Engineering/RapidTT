"""Answers of the release of Mistral 5, to compare the cards with: python -m tests.reference.mistral5_answers RELEASE OUT

For eight short texts and a long one, whose attention picks its 2,048 rows, rounded as the release does (release_*) and not at all
(exact_*). For Nano each takes 5 to 10 minutes and 8 GB of memory. A run that was stopped goes on behind its last block. OUT gets:

    texts.npz       ids of all texts behind one another, and their ends. After every row the likeliest tokens (top, logits), the logsumexp of
                    all logits (all) and log p of the token that does follow (next). rows: `kept` of them, after the last norm
    block-NN.npz    exact, for the `kept` rows, the first of three texts: what goes into and comes out of every part of a block, and the
                    streams after it
    draft.npz       exact, the draft block after every row of the trunk [stage, rows]: tokens and rows are its input, `out` is what it gives
                    and what the next stage reads, with the token after. top, logits, all, next as above, for all rows: a proposal for the
                    token stage+2 places after the row. Rows whose tokens are behind the end of a text read token 0: do not use them
    greedy.npz      (--greedy) exact, how every text goes on for 64 tokens when the likeliest one is taken, one row at a time: tokens [texts, 64], and top,
                    logits, all [texts, 64] of the row before each. right [stages, texts, 64]: whether the draft block, after the row before the
                    token and with the tokens that follow, proposes the token stage+1 places after it. False where that is not known

An existing texts.npz says what the texts are, for the documents of the long one change.
"""
import argparse
import base64
import json
from pathlib import Path
import time

import numpy as np
import torch

from .mistral5 import Sequence
from .mistral5_fast import Fast, FastRelease

ROOT = Path(__file__).resolve().parents[2]
KEEP = 64                           # likeliest tokens of a row
ROWS = 64                           # of a text whose parts are kept
TEXTS = ["""The lighthouse at Cape Arden was built in 1857 after three ships were lost on the reef in a single winter. Its first keeper, a retired sailor named Thomas Hale, kept a diary in which he recorded the weather, the ships that passed and the price of oil. The diary was found in 1931 behind a loose board in the kitchen, and historians have used it since to reconstruct trade along the coast. According to Hale, the busiest month was September, when the grain ships came down from the north. He also describes how the lamp was cleaned: every morning the lens was wiped with vinegar and then polished with a soft cloth until""",
         """江戸時代の町人は、朝早くから仕事を始めた。日の出とともに長屋の木戸が開き、豆腐屋や納豆売りの声が路地に響く。当時の一日は、日の出から日の入りまでを六つに分けて数えたので、夏と冬では一刻の長さが違った。だから、時計を作る職人は、季節によって文字盤を取り替えなければならなかった。このような不定時法は、明治六年に太陽暦とともに廃止され、現在の二十四時間制に""",
         """def merge(left, right):
    \"\"\"Merge two sorted lists into one sorted list.\"\"\"
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(items):
    \"\"\"Sort a list by splitting it in half and merging the sorted halves.\"\"\"
    if len(items) <= 1:
        return items
    middle = len(items) // 2
    return merge(merge_sort(items[:middle]), merge_sort(items[middle:]))


if __name__ == "__main__":
    numbers = [38, 27, 43, 3, 9, 82, 10]
    print(merge_sort(numbers))  # [3, 9, 10,""",
         """[INST]A train leaves Lyon at 9:40 and arrives in Marseille at 11:25. The distance is 315 km. What was its average speed in km/h? Think step by step.[/INST]The journey lasts from 9:40 to 11:25, which is 1 hour and 45 minutes, or 1.75 hours.

Average speed = distance / time = 315 km / 1.75 h = 180 km/h.

**The average speed was 180 km/h.**</s>[INST]And if it had stopped for 15 minutes on the way, what was its average speed while it was moving?[/INST]If the train stood still for 15 minutes, it was moving for""",
         """Die Photosynthese ist der Vorgang, bei dem Pflanzen, Algen und einige Bakterien Lichtenergie in chemische Energie umwandeln. Dabei werden aus Kohlenstoffdioxid und Wasser Glucose und Sauerstoff gebildet. Die Lichtreaktion findet in den Thylakoidmembranen der Chloroplasten statt, während der Calvin-Zyklus im Stroma abläuft. Le chat était assis sur le rebord de la fenêtre et regardait la pluie tomber sur les toits de Paris. Il attendait, comme chaque soir, que sa maîtresse rentre du travail et lui ouvre la""",
         """{"order": {"id": 10482, "customer": {"name": "Maria Alvarez", "email": "maria.alvarez@example.com"}, "items": [{"sku": "KB-201", "title": "Mechanical keyboard", "quantity": 1, "price": 89.90}, {"sku": "MS-077", "title": "Wireless mouse", "quantity": 2, "price": 24.50}], "currency": "EUR", "total": 138.90, "shipping": {"method": "express", "address": {"street": "Calle Mayor 12", "city": "Madrid", "zip": "28013", "country": "ES"}}, "status": "paid"}}
{"order": {"id": 10483, "customer": {"name": "Jonas Weber", "email": "jonas.weber@example.com"}, "items": [{"sku":""",
         """水的沸点随着海拔的升高而降低。在海平面上，水在一百摄氏度时沸腾；而在海拔八千米以上的高山上，水在大约七十摄氏度时就会沸腾，因此食物很难煮熟。登山者通常使用高压锅来解决这个问题，因为锅内的压力越高，水的沸点也就""",
         """Proof. Suppose that $\\sqrt{2}$ is rational, so that $\\sqrt{2} = p/q$ with integers $p, q$ that have no common factor. Then $p^2 = 2q^2$, so $p^2$ is even, and therefore $p$ is even. Write $p = 2k$. Then $4k^2 = 2q^2$, hence $q^2 = 2k^2$, so $q$ is even as well. This contradicts the assumption that $p$ and $q$ have no common factor. $\\qquad\\blacksquare$

Theorem 2. There are infinitely many prime numbers.

Proof. Suppose that there are only finitely many primes $p_1, \\dots, p_n$. Consider the number $N = p_1 p_2 \\cdots p_n + 1$. It is not divisible by any""",
         ]
LONG = 'README.md', 'docs/engine.md', 'docs/spec.md'
LONG_ROWS = 5000


class Tokenizer:
    """tekken.json with tiktoken: special tokens first, then the ranks. Enough for texts without a system prompt or tools."""
    def __init__(self, path):
        import tiktoken
        t = json.loads(Path(path).read_text())
        first, size = t['config']['default_num_special_tokens'], t['config']['default_vocab_size']
        self.special = {s['token_str']: s['rank'] for s in t['special_tokens']}
        self.first = first
        self.ranks = tiktoken.Encoding('tekken', pat_str=t['config']['pattern'], special_tokens={},
                                       mergeable_ranks={base64.b64decode(v['token_bytes']): v['rank'] for v in t['vocab'][:size-first]})

    def encode(self, text):
        ids, marks = [1], sorted(m for m in self.special if m in text and m[0] in '<[')
        while text:
            at, mark = min(((text.find(m), m) for m in marks if m in text), default=(len(text), ''))
            ids += [i+self.first for i in self.ranks.encode(text[:at], disallowed_special=())]
            if mark:
                ids.append(self.special[mark])
            text = text[at+len(mark):]
        return ids

    def decode(self, ids):
        names = {i: s for s, i in self.special.items()}
        return b''.join(names[i].encode() if i < self.first else self.ranks.decode_single_token_bytes(i-self.first) for i in ids).decode(errors='replace')


def texts(tokenizer):
    long = '\n\n'.join((ROOT/name).read_text() for name in LONG)
    return [tokenizer.encode(t) for t in TEXTS]+[tokenizer.encode(long)[:LONG_ROWS]]


def likeliest(model, x, following):
    """After every row: the KEEP likeliest tokens, their logits, the logsumexp of all logits, and log p of the token that does follow."""
    out = []
    for rows, token in zip(x.split(512), following.split(512)):
        logits = model.logits(rows)
        top, all_ = logits.topk(KEEP), logits.logsumexp(-1)
        out.append((top.indices.int(), top.values, all_, logits.gather(1, token[:, None])[:, 0]-all_))
    return [torch.cat(part).numpy() for part in zip(*out)]


def short(x):
    """FP32 without its last 8 bits: 1e-5 of the value, and a file that is a third smaller."""
    return ((np.ascontiguousarray(x).view('<u4')+0x80) & 0xffffff00).view('<f4')


def answers(folder, out, kinds, blocks):
    """blocks: those whose parts are written, or None for all of them."""
    release, made = FastRelease(folder), dict(np.load(out/'texts.npz')) if (out/'texts.npz').exists() else {}
    ids = np.split(made['ids'], made['ends'][:-1]) if made else texts(Tokenizer(release.folder/'tekken.json'))   # the documents change
    ids = [torch.as_tensor(i).long() for i in ids]
    ends = np.cumsum([len(i) for i in ids])
    kept = torch.cat([torch.arange(end-len(i), end-len(i)+min(ROWS, len(i))) for i, end in list(zip(ids, ends))[:3]])
    made |= dict(ids=torch.cat(ids).int().numpy(), ends=ends, kept=kept.numpy())

    def following(n):                                   # the n-th token after every row, 0 behind the end
        return torch.cat([torch.cat([i, i.new_zeros(n)])[n:] for i in ids])
    for kind in kinds:
        start, notes = time.time(), {}

        def note(name, value):
            part = name.rsplit('.', 1)[1]
            if name.startswith('streams.'):
                print(f'{kind} {time.time()-start:6.0f} s  block {part}', flush=True)
                if kind == 'exact' and (blocks is None or int(part) in blocks):
                    np.savez_compressed(out/f'block-{int(part):02d}.npz', streams=short(value[:, kept]), **{k: v[0] for k, v in notes.items()})
                notes.clear()
            elif part == 'route':
                notes.setdefault('route_ids', []).append(value[0][kept].numpy()), notes.setdefault('route_share', []).append(value[1][kept].numpy())
            else:
                notes.setdefault(part, []).append(short(value[kept]))
        model, unfinished = Fast(release, rounded=kind == 'release', note=note), out/f'{kind}.streams.npz'
        x = model([Sequence(model.c) for _ in ids], ids, unfinished)
        for name, value in zip(('top', 'logits', 'all', 'next'), likeliest(model, x, following(1))):
            made[f'{kind}_{name}'] = value
        made[f'{kind}_rows'] = x[kept].numpy()
        np.savez(out/'texts.npz', **made)
        for i, end in zip(ids, ends):
            rows = slice(end-len(i), end-1)
            hit = made[f'{kind}_top'][rows, 0] == i[1:].numpy()
            print(f'{kind}: {len(i)} tokens, loss {-made[f"{kind}_next"][rows].mean():.3f}, first choice right {hit.mean():.3f}', flush=True)
        if kind == 'exact':
            draft = model.drafts([Sequence(model.c) for _ in ids], ids, x, model.c.depth)
            tokens = [following(n) for n in range(1, model.c.depth+2)]
            top = [likeliest(model, *stage) for stage in zip(draft, tokens[1:])]
            np.savez_compressed(out/'draft.npz', rows=made['exact_rows'], tokens=torch.stack(tokens[:-1])[:, kept].int().numpy(), out=short(draft[:, kept]),
                                **{k: np.stack(v) for k, v in notes.items()}, **{k: np.stack(v) for k, v in zip(('top', 'logits', 'all', 'next'), zip(*top))})
        unfinished.unlink()


def greedy(folder, out, steps=64):
    texts, start = np.load(out/'texts.npz'), time.time()
    ids = [torch.from_numpy(i).long() for i in np.split(texts['ids'], texts['ends'][:-1])]
    model = Fast(FastRelease(folder), rounded=False)
    sequences, rows, made = [Sequence(model.c) for _ in ids], [], []
    chunks = ids
    for step in range(steps+1):
        x = model(sequences, chunks).split([len(chunk) for chunk in chunks])
        rows.append(x)
        made.append(likeliest(model, torch.stack([part[-1] for part in x]), torch.zeros(len(x), dtype=torch.long))[:3])
        chunks = torch.from_numpy(made[-1][0][:, :1]).long()
        print(f'{time.time()-start:6.0f} s  {step} tokens', flush=True)
    top, logits, all_ = (np.stack(part, 1)[:, :steps] for part in zip(*made))
    whole = [torch.cat([i, torch.from_numpy(t[:, 0]).long()]) for i, t in zip(ids, top)]
    x = torch.cat([torch.cat(parts) for parts in zip(*rows)])
    drafts, ends = model.drafts(sequences, whole, x, model.c.depth), np.cumsum([len(i) for i in whole])
    before = torch.from_numpy(ends-steps-1)[:, None]+torch.arange(steps)        # the row before every token
    right = np.zeros((len(drafts), len(ids), steps), bool)
    for stage, draft in enumerate(drafts):
        proposed = likeliest(model, draft[before.flatten()], torch.zeros(before.numel(), dtype=torch.long))[0][:, 0].reshape(len(ids), steps)
        right[stage, :, :steps-stage-1] = proposed[:, :steps-stage-1] == top[:, stage+1:, 0]
    np.savez(out/'greedy.npz', tokens=top[..., 0], top=top, logits=logits, all=all_, right=right)
    tokenizer = Tokenizer(Path(folder)/'tekken.json')
    for text, tokens, r in zip(ids, top[..., 0], right.transpose(1, 0, 2)):
        place, blocks = 0, 0                            # a step gives its first token and those of the draft that are right
        while place < steps-len(r):
            place, blocks = place+1+int(np.cumprod(r[:, place]).sum()), blocks+1
        print(f'{place/blocks:.2f} tokens a step: {tokenizer.decode(text[-20:].tolist())!r} -> {tokenizer.decode(tokens.tolist())!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('release', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--kinds', default='release,exact')
    p.add_argument('--blocks', help='only write the parts of these: 0,1,2')
    p.add_argument('--greedy', action='store_true', help='write greedy.npz, after the others')
    a = p.parse_args()
    torch.set_grad_enabled(False)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.greedy:
        greedy(a.release, a.out)
    else:
        answers(a.release, a.out, a.kinds.split(','), a.blocks and {int(i) for i in a.blocks.split(',')})


if __name__ == '__main__':
    main()
