"""Answers of the release of Muse Glimmer 1.5, to compare the cards with: python -m tests.reference.glimmer_answers RELEASE OUT

Eight short texts and a long one, which reaches beyond the window of 2,048 rows and once around the ring of 4,096. Twenty minutes
with six threads, more on a busy machine, and 3 GB of memory. Started again after it was stopped, it goes on from rows.npz.

texts.npz: ids, the texts one after the other, and ends, where each of them ends. For every row top and logits, its likeliest
tokens and their logits (after the softcap), and all, the logsumexp of the whole vocabulary. kept, the rows whose parts are
kept, and rows, what the last norm gives for them.
layer-NN.npz: for the rows `kept` x, q, k, v, gate, mixed and ffn, as the Model of tests/reference/glimmer.py notes them.
"""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .glimmer import Model, Release, Sequence
from .mistral5_answers import LONG, ROOT, TEXTS

KEEP = 20                           # likeliest tokens of a row
LONG_ROWS = 4500
KEPT = {0: range(64), 1: range(64), 2: range(64),       # rows of a text whose parts are kept: in the long one also where the window
        8: (*range(16), *range(2040, 2072), *range(4090, 4122))}                    # begins to move, and where the ring begins anew
MORE = ('改められた。\n\n'
        '不定時法に合わせて作られた時計は、和時計と呼ばれる。西洋から伝わった機械時計は、一時間の長さがいつも同じになるように作られていたので、'
        'そのままでは日本の暮らしに合わなかった。そこで職人たちは、昼と夜で針の進む速さを変える工夫をした。代表的なものが二挺天符である。'
        '天符とは、左右に振れて時を刻む棒のことで、両端に小さなおもりを掛け、その位置を動かすと振れる速さが変わる。'
        '二挺天符の時計には昼用と夜用の二本の天符があり、明け六つと暮れ六つに自動で切り替わった。'
        'それでも、季節が進めば昼と夜の長さも変わるから、おもりの位置は約半月ごとに直す必要があった。\n\n'
        '時計を持てない人々に時刻を知らせたのは、寺や町の鐘である。江戸では、日本橋の石町をはじめ、上野や浅草などに時の鐘が置かれ、'
        '鐘つきの費用は、音の届く範囲の町が分担して払った。鐘は、まず注意を促すために三度つき、それから時の数だけついた。'
        '数え方は独特で、真夜中と正午を九つとし、そこから八つ、七つ、六つ、五つ、四つと減っていく。'
        '昼の八つごろに食べる間食を「おやつ」と呼ぶのは、この数え方の名残である。'
        'また、落語の「時そば」は、勘定の途中で時刻を尋ねて一文ごまかす男の話で、それをまねた別の男は、'
        '早い時刻に出かけたために、かえって多く払うことに')
CHAT = [dict(role='user', content='A train leaves Lyon at 9:40 and arrives in Marseille at 11:25. The distance is 315 km. '
                                  'What was its average speed in km/h?'),
        dict(role='assistant', reasoning_content='The train leaves at 9:40 and arrives at 11:25. From 9:40 to 10:40 is one hour, and '
                                                 'from 10:40 to 11:25 is 45 minutes, so the journey takes 1 hour 45 minutes = 1.75 hours. '
                                                 'Speed = 315 / 1.75. 1.75 × 180 = 315, so it is 180 km/h.',
             content='The journey lasts from 9:40 to 11:25, which is 1 hour and 45 minutes, or 1.75 hours.\n\n'
                     'Average speed = distance / time = 315 km / 1.75 h = 180 km/h.\n\n'
                     '**The average speed was 180 km/h.**'),
        dict(role='user', content='And if it had stopped for 15 minutes on the way, what was its average speed while it was moving?'),
        dict(role='assistant', reasoning_content='Now 15 of the 105 minutes were spent standing still. Time in motion: 105 - 15 = 90 '
                                                 'minutes = 1.5 hours. The distance is the same, so the speed is 315 / 1.5 = 210 km/h. '
                                                 'That is higher than 180 km/h, as it should be.',
             content='If the train stood still for 15 minutes, it was moving for 1 hour and 30 minutes, or 1.5 hours.\n\n'
                     'Average speed while moving = 315 km / 1.5 h = 210 km/h.\n\n'
                     '**While it was moving, its average speed was 210 km/h.** '
                     'Over the whole journey, stop included, it is still 180 km/h.')]


def texts(folder):
    """Token IDs, as the tokenizer of the release gives them: a text begins with <|begin_of_text|>."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder)
    plain = [*TEXTS, '\n\n'.join((ROOT/name).read_text() for name in LONG)]
    plain[1] += MORE
    ids = [tokenizer(text)['input_ids'][:LONG_ROWS] for text in plain]
    ids[3] = tokenizer.apply_chat_template(CHAT, current_date='2026-12-23', return_dict=False)
    return ids


class Lasting(Model):
    """Leaves the rows that come out of a layer in a file, and begins after the layer whose rows are there, if the texts are the same."""
    def __init__(self, weights, note, path, ids):
        super().__init__(weights, note)
        self.path, self.ids, self.done = path, ids, -1
        if path.exists():
            with np.load(path) as f:
                if np.array_equal(f['ids'], ids):
                    self.done, self.rows = int(f['layer']), torch.from_numpy(f['rows'])

    def layer(self, i, x, cuts, pasts):
        if i <= self.done:
            return self.rows
        x, part = super().layer(i, x, cuts, pasts), self.path.with_suffix('.part.npz')
        np.savez(part, layer=i, ids=self.ids, rows=x.numpy())
        os.replace(part, self.path)
        return x


def main(folder, out):
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    ids, out, start, parts = texts(folder), Path(out), time.time(), {}
    out.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(i) for i in ids])
    firsts = ends-[len(i) for i in ids]
    kept = np.concatenate([firsts[text]+np.array(rows) for text, rows in KEPT.items()])

    def note(layer, name, value):
        parts[name] = value[kept].numpy()
        if name == 'ffn':                               # the last of a layer
            np.savez(out/f'layer-{layer:02d}.npz', **parts)
            print(f'{time.time()-start:6.0f} s  layer {layer}', flush=True)
    flat = np.concatenate(ids).astype(np.int32)
    model = Lasting(Release(folder), note, out/'rows.npz', flat)
    x = model([Sequence(model.c) for _ in ids], ids)
    top, logits, all_, own = [], [], [], []             # own: the logit of the token that follows in the text
    for part, following in zip(x.split(512), torch.tensor(np.roll(flat, -1), dtype=torch.long).split(512)):
        y = model.logits(part)
        best = y.topk(KEEP)
        top.append(best.indices.int()), logits.append(best.values)
        all_.append(y.logsumexp(-1)), own.append(y.gather(1, following[:, None])[:, 0])
    top, logits, all_, own = (torch.cat(values).numpy() for values in (top, logits, all_, own))
    np.savez(out/'texts.npz', ids=flat, ends=ends, top=top, logits=logits, all=all_, kept=kept, rows=x[kept].numpy())
    model.path.unlink()
    print(f'{time.time()-start:6.0f} s  texts')
    for first, end in zip(firsts, ends):
        rows = slice(first, end-1)                      # the last row has no token after it
        loss, right = (all_-own)[rows].mean(), (top[rows, 0] == flat[first+1:end]).mean()
        print(f'{end-first} tokens, loss {loss:.3f}, first choice right {right:.3f}')


if __name__ == '__main__':
    main(*sys.argv[1:])
