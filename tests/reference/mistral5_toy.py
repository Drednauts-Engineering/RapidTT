"""Small Mistral 5 with random weights and the answers of the reference, for tests that have no PyTorch:

    python -m tests.reference.mistral5_toy [OUT]            # build/mistral5-toy; 2 minutes. RAPIDTT_LIB has to name a librapidtt.so that this Python can load

makes OUT/nano, OUT/flash, and OUT/nano-mxfp4, whose experts have the format of the large models. In each are
    release/        what write_toy() makes, like a release of Mistral. params.json is the description of the model
    set/            the weights that tools/convert makes of it, the experts in the format of EXPERTS: TT-NN, and so tests/nn_plain.py, has the first two
    answers.npz     what the reference computes with the numbers of `set`, without any other rounding: `ids`, the tokens of a few texts one
                    behind the other; `ends`, where each of them ends; for every row `last`, the row behind the last norm, and `logits`;
                    for block B `B.streams` [streams, rows, hidden] behind it, and what its parts got and gave: `B.x`, `B.mixer`, `B.y`,
                    `B.ffn` (the sum), and with experts `B.z`, `B.route_ids`, `B.route_share`, `B.latent`, `B.experts`, `B.routed`, `B.shared`.
                    `B.picked` [rows, positions] of a sparse attention: which positions of its text a row attends to.
                    What the draft block proposes behind a row and the token after it, for every row but the last one of a text:
                    `draft.tokens` [rows, depth], of the tokens that draft.head has, and `draft.rows` [rows, depth, hidden], the rows that they
                    were chosen from. `draft.shaken` [rows, SHAKEN, depth]: the tokens again, but the rows of the trunk have as much noise as
                    a chunk on the cards gives them. With random weights that is enough for another expert, and for another token
"""
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import torch

from rapidtt.nn.weights import Weights, pack
from rapidtt.spec.precision import Formats
from tools.convert import mistral5 as convert, tiles
from tools.convert.release import Set

from . import mistral5
from .mistral5 import Release, Sequence, toy_params, write_toy

ROOT = Path(__file__).resolve().parents[2]
EXPERTS = {'nano': 'bfp4', 'flash': 'bfp8', 'nano-mxfp4': 'mxfp4'}
PATTERN = 'M-M*EME'                 # every kind of block, and every kind in front of another that it meets in the large models
TEXTS = 100, 70, 45                 # tokens. The sparse attention of the small model takes 64 positions
SHAKEN, NOISE = 24, .02             # so many times, with so much of the size of a row
# The same bytes without librapidtt.so, which may need a newer glibc than the Python with PyTorch has
tiles.pack, tiles.alone = pack, lambda: None


class Converter(convert.Converter):
    """It remembers what became of the matrices of the release."""
    def __init__(self, *args):
        super().__init__(*args)
        self.where, self.experts = {}, {}

    def matrix(self, name, *sources, file):
        super().matrix(name, *sources, file=file)
        first = 0
        for source in sources:
            columns = slice(first, first+len(self.r.raw(source+'.weight')))
            self.where[source+'.weight'], first = (name, columns), columns.stop

    def moe(self, name, at, file):
        super().moe(name, at, file)
        self.experts[at] = name


class Stored:
    """The release with the numbers of a set in its matrices, for the reference."""
    def __init__(self, release, weights, converter):
        self.release, self.config, self.weights = release, release.config, weights
        self.where, self.experts, self.read = converter.where, converter.experts, {}

    def __contains__(self, name):
        return name in self.release

    def values(self, name):
        if name not in self.read:
            self.read[name] = torch.from_numpy(self.weights.values(name)).T         # [outputs, inputs]
        return self.read[name]

    def __call__(self, name):
        if name not in self.where:
            return self.release(name)
        stored, outputs = self.where[name]
        return self.values(stored)[outputs]

    def expert(self, at, i):
        up, down = (self.values(f'{self.experts[at]}.{x}') for x in ('up', 'down'))
        c = self.config
        return up[:, i*c.latent:(i+1)*c.latent], down[:, i*c.inner:(i+1)*c.inner]


class Model(mistral5.Model):
    """It also notes which positions the rows of a sparse attention see."""
    def attend(self, at, x, cuts, pasts, coarse, wanted=None):
        first, wanted = [len(p.k) for p in pasts], []
        y = super().attend(at, x, cuts, pasts, coarse, wanted)
        picked = torch.zeros(len(x), max(first)+max(r.stop-r.start for r in cuts), dtype=torch.bool)
        for rows, begin in zip(cuts, first):
            for i, row in enumerate(range(rows.start, rows.stop)):
                picked[row, :begin+i+1] = True
        for row, best, _ in wanted:
            picked[row] = False
            picked[row, best] = True
        self.note(at.replace('attention.', 'picked'), picked)
        return y


def drafts(model, ids, last):
    """Every proposal goes on from the row of the one before. Only the first row of the draft block stays: its token is of the text."""
    model.note, depth, head = lambda name, value: None, model.c.depth, model.w.values('draft.head')
    tokens, rows = torch.full((len(ids), depth), -1), torch.zeros(len(ids), depth, model.c.dim)
    for text in torch.arange(len(ids)).split(TEXTS):
        sequence = Sequence(model.c)
        for i, row in enumerate(text[:-1].tolist()):
            x, token = last[row:row+1], ids[row+1:row+2]
            for d in range(depth):
                x = model.draft([sequence], [token], x)
                token = (x @ head.T).argmax(-1)
                tokens[row, d], rows[row, d] = token, x
            sequence.draft.cut(i+1)
    return tokens, rows


def shaken(model, ids, last):
    """The tokens of drafts() if the rows of the trunk have some noise: how sure they are."""
    model.note, depth, head = lambda name, value: None, model.c.depth, model.w.values('draft.head')
    tokens, rng = torch.full((len(ids), SHAKEN, depth), -1), torch.Generator().manual_seed(3)
    for text in torch.arange(len(ids)).split(TEXTS):
        sequences = [Sequence(model.c) for _ in range(SHAKEN)]
        for i, row in enumerate(text[:-1].tolist()):
            x, token = last[row], ids[row+1:row+2].repeat(SHAKEN)
            x = x+NOISE*x.square().mean().sqrt()*torch.randn(SHAKEN, len(x), generator=rng)
            for d in range(depth):
                x = model.draft(sequences, list(token.split(1)), x)
                token = tokens[row, :, d] = (x @ head.T).argmax(-1)
            for s in sequences:
                s.draft.cut(i+1)
    return tokens


def make(name, out):
    toy, name = name, name.split('-')[0]
    params = json.loads((ROOT/f'config/models/mistral-5-{name}.json').read_text())
    # Every sparse attention has an index of its own: the description of the model says it for each layer of the pattern.
    sharing = ','.join('full' if kind == '*' else 'off' for kind in PATTERN)
    # A chunk has at least 256 columns between its parts. Then the least that a card has of an expert (moe.Shape.columns) is 128 inner values.
    params = toy_params(params, **{'hybrid_layer_pattern': PATTERN, 'dsa.sharing': sharing, 'moe.expert_latent_dim': 256,
                                   'moe.expert_hidden_dim': 512})
    shutil.rmtree(out, ignore_errors=True)
    write_toy(out/'release', params)
    (out/'release/REVISION').write_text(f'mistral-5-{name}-toy 0')
    formats = json.loads((ROOT/f'config/precision/mistral-5-{name}/standard.json').read_text())['value']
    # A profile numbers the blocks of the large model, where 0 has the linear attention and 3 the sparse one
    large = Formats(name, formats, None)
    mixers = {f'layers.{i}.mixer.q': large.of(f'layers.{3*(kind[0] == "*")}.mixer.q') for i, kind in enumerate(re.findall('[M*][E-]?', PATTERN))}
    formats = {**mixers, **formats, '*.mlp.up': EXPERTS[toy], '*.mlp.down': EXPERTS[toy]}
    made = Set(out/'set', dict(model=f'{name} toy'))
    converter = Converter(convert.Release(out/'release'), made, Formats('toy', formats, None))
    converter.run(range(len(converter.blocks)))
    made.close()

    made, rows = {}, {b.at: i for i, b in enumerate(Release(out/'release').config.blocks)}
    rows |= {b.dense: i for i, b in enumerate(Release(out/'release').config.blocks) if b.ffn == '-'}

    def note(at, value):
        if at.startswith('streams.'):
            made[f'{at[8:]}.streams'] = value
            return
        prefix, part = at.rsplit('.', 1)
        name = f'{rows[prefix+"."]}.{part}'
        if part == 'route':
            made[name+'_ids'], made[name+'_share'] = value
        else:
            made[name] = value
    model = Model(Stored(Release(out/'release'), Weights(out/'set'), converter), rounded=False, note=note)
    ids = torch.randint(0, model.c.vocab, (sum(TEXTS),), generator=torch.Generator().manual_seed(1))
    last = model([Sequence(model.c) for _ in TEXTS], ids.split(TEXTS))
    made.update(zip(('draft.tokens', 'draft.rows'), drafts(model, ids, last)))
    made['draft.shaken'] = shaken(model, ids, last)
    np.savez(out/'answers.npz', ids=ids.numpy(), ends=np.cumsum(TEXTS), last=last.numpy(), logits=model.logits(last).numpy(),
             **{k: v.numpy() for k, v in made.items()})


def main(out=ROOT/'build/mistral5-toy'):
    torch.set_grad_enabled(False)
    for name in EXPERTS:
        make(name, Path(out)/name)


if __name__ == '__main__':
    main(*sys.argv[1:])
