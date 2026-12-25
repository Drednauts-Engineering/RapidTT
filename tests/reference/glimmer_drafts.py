"""Drafts of DFlash-2 for texts that Muse Glimmer 1.5 has written itself, to compare the cards with: greedy, eight kinds of text.

    python -m tests.reference.glimmer_drafts prompts RELEASE DIR                -> prompts.json
    tests/test_glimmer_release.py, Continue, on a card                          -> texts.json, what it prints: [{name, prompt, ids}]
    python -m tests.reference.glimmer_drafts residuals RELEASE DIR              -> residual-LL.npy, in FP32: an hour on a busy machine
    python -m tests.reference.glimmer_drafts blocks RELEASE DRAFTER DIR         -> blocks.pt: four minutes
    python -m tests.reference.glimmer_drafts drafts RELEASE DRAFTER DIR INDEX   -> drafts.npz, draft.npz: four more. INDEX: the index.json of the set
                                                                                   with which a card had these residuals; if they are in FP32, -

How many of the drafts the model accepts is what tests/test_glimmer_release.py, Drafts, measures on a card.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .glimmer import Model, Release, Sequence
from .glimmer_answers import Lasting
from .glimmer_dflash import Config, Drafter
from ..texts import questions

TAPS = 1, 13, 25, 37, 49
AHEAD = 15                          # tokens that have to follow an anchor


def prompts(release, folder):
    from transformers import AutoTokenizer
    tokenizer, out = AutoTokenizer.from_pretrained(release), {}
    for name, messages in questions().items():
        out[name] = tokenizer.apply_chat_template(messages, add_generation_prompt=True, current_date='2026-12-23', return_dict=False,
                                                  reasoning_effort='xhigh' if name == 'mathematics' else 'low')
    (Path(folder)/'prompts.json').write_text(json.dumps(out))


def residuals(release, folder):
    """That of the target after the layers TAPS, for all rows of all texts one after the other."""
    folder, start = Path(folder), time.time()
    ids = [text['prompt']+text['ids'] for text in json.loads((folder/'texts.json').read_text())]

    def note(layer, name, value):
        if name == 'x':
            print(f'{time.time()-start:6.0f} s  layer {layer}', flush=True)
            if layer-1 in TAPS:
                np.save(folder/f'residual-{layer-1:02d}.npy', value.numpy())
    model = Lasting(Release(release), note, folder/'rows.npz', np.concatenate(ids))
    model([Sequence(model.c) for _ in ids], ids)
    model.path.unlink()


def made_with(about):
    """What tells one converted set from another here. about: from its index.json."""
    return json.dumps({k: about[k] for k in ('formats', 'rounding')})


def blocks(release, drafter, folder):
    """The rows of the drafter behind every 16th token of the answers, after the last norm."""
    folder, d, row = Path(folder), Drafter(Release(drafter, Config), Model(Release(release))), 0
    after = [np.load(folder/f'residual-{i:02d}.npy', mmap_mode='r') for i in d.c.taps]
    texts, contexts, places, noted = [], [], [], {}
    for text in json.loads((folder/'texts.json').read_text()):
        ids = text['prompt']+text['ids']
        contexts.append(d.context([torch.tensor(x[row:row+len(ids)]) for x in after]))
        places += [(len(texts), p) for p in range(len(text['prompt']), len(ids)-AHEAD, 16)]
        texts.append(ids)
        row += len(ids)
    long = max(range(len(texts)), key=lambda t: len(texts[t]))
    few = [0, len(places)//3, next(i for i, (t, _) in enumerate(places) if t == long)]
    d.note = lambda layer, name, value: noted.setdefault(name, []).append(value.unflatten(0, (len(places), -1))[few])
    anchors, positions, seen, said = zip(*((texts[t][p], p, contexts[t], texts[t][p+1:p+1+AHEAD]) for t, p in places))
    x, near = d.rows(anchors, positions, seen), slice(d.c.window-32, d.c.window+32)
    torch.save(dict(x=x, text=[t for t, _ in places], position=positions, anchor=anchors, said=said, place=few, context_position=near.start, noted=noted,
                    context=[torch.stack([layer[i][near] for layer in contexts[long]]) for i in range(2)]), folder/'blocks.pt')


def drafts(release, drafter, folder, index):
    """What the drafter proposes there. drafts.npz: text, position and anchor of these places; words and
    logits [places, 15, 16], the candidates; drafts [places, 15]; accepted, how many of them the text goes on with; made_with: of the set.
    draft.npz: of the places `place`, the last one where the window is full, x, q, k, v, mixed and ffn as Drafter notes them, [5 layers, 3,
    16, ...], and rows, after the last norm. And what the drafter sees of the text of the last one at the positions from context_position
    on, context_k and context_v [5 layers, 64, 8, 128]."""
    folder, d = Path(folder), Drafter(Release(drafter, Config), Model(Release(release)))
    b = torch.load(folder/'blocks.pt')
    words, logits = d.target.best(b['x'][:, 1:], d.c.candidates)
    found = d.walk(b['anchor'], b['x'][:, 1:], words, logits).numpy()
    np.savez(folder/'drafts.npz', **{name: b[name] for name in ('text', 'position', 'anchor')}, words=words.int().numpy(),
             logits=logits.numpy(), drafts=found.astype(np.int32), accepted=np.cumprod(found == np.array(b['said']), 1).sum(1),
             made_with='FP32' if index == '-' else made_with(json.loads(Path(index).read_text())['about']))
    np.savez(folder/'draft.npz', place=b['place'], rows=b['x'][b['place']].numpy(), context_position=b['context_position'],
             **{f'context_{name}': value.numpy() for name, value in zip('kv', b['context'])},
             **{name: torch.stack(values).numpy() for name, values in b['noted'].items()})
    (folder/'blocks.pt').unlink()


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    globals()[sys.argv[1]](*sys.argv[2:])
