"""Compare tests/reference/qwen4.py, the whole model, with the official code (transformers, qwen4_moe) in FP32. Needs PyTorch:

    pip install numpy torch transformers
    python -m tests.check_qwen4_model TOY --rows 600
    python -m tests.check_qwen4_model RELEASE --answers ANSWERS

TOY is a release that write_toy() made, ANSWERS what tests/reference/qwen4_answers.py made of the real one. That takes minutes: every layer
is read when it computes.
"""
import argparse
from functools import partial
import gc
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from rapidtt.spec.model import load
from tests.reference import qwen4 as ours
from tests.reference.qwen4_answers import Answers
from tools.convert.release import Release

TOP = 'model.language_model.'
# Groups of positions without a head above zero all score 0. Where that decides who is last, the earliest ones are taken, as we do;
# without this it is any of them.
hf.select_topk_indices = partial(hf.select_topk_indices, deterministic=True)


class Files:
    """The tensors of a release, in FP32 but for integers."""
    def __init__(self, folder):
        files = [safe_open(path, 'pt') for path in sorted(Path(folder).glob('*.safetensors'))]
        self.where = {name: f for f in files for name in f.keys()}

    def __call__(self, name):
        x = self.where[name].get_tensor(name)
        return x.float() if x.is_floating_point() else x


class Table(torch.nn.Module):
    """The rows of the n-grams, from the shards on the disk."""
    def __init__(self, files, prefix):
        super().__init__()
        self.shards = [files.where[n].get_slice(n) for n in sorted((n for n in files.where if n.startswith(prefix+'.shard_')),
                                                                  key=lambda n: int(n.split('_')[-1].split('.')[0]))]
        self.weight, self.ids = torch.zeros(1), []

    def forward(self, ids):
        self.ids.append(ids)
        each = self.shards[0].get_shape()[0]
        rows = [self.shards[i//each][i % each:i % each+1] for i in ids.flatten().tolist()]
        return torch.cat(rows).float().view(*ids.shape, -1)


class Layer(torch.nn.Module):
    """A layer that is in memory only while it computes."""
    def __init__(self, files, config, number, note):
        super().__init__()
        self.files, self.config, self.number, self.note = files, config, number, note

    def forward(self, h, **kw):
        at = f'{TOP}layers.{self.number}.'
        with torch.device('meta'):
            layer = hf.Qwen4MoeTextDecoderLayer(self.config, self.number)
        ngrams = 'ple.ple_embedding.ngram_embedding'
        names = [n for n in layer.state_dict() if not n.startswith(ngrams)]
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Table(self.files, at+ngrams)
        layer.load_state_dict({n: self.files(at+n) for n in names}, strict=False, assign=True)
        assert not [n for n, p in layer.named_parameters() if p.is_meta]
        h = layer.eval()(h, **kw)
        self.note(self.number, h)
        return h


class Embedding(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, ids):
        return torch.cat([self.table[i:i+1] for i in ids.flatten().tolist()]).float().view(*ids.shape, -1)


def official(folder, note=lambda layer, h: None):
    """The model of the official code: ids [rows] -> the rows that the head reads."""
    files, config = Files(folder), Qwen4MoeConfig.from_pretrained(folder).text_config
    config._attn_implementation = config._experts_implementation = 'eager'
    depth, config.num_hidden_layers = config.num_hidden_layers, 0
    with torch.device('meta'):
        model = hf.Qwen4MoeTextModel(config)
    config.num_hidden_layers = depth
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config)
    name = 'embed_tokens.weight'
    model.embed_tokens = Embedding(files.where[TOP+name].get_slice(TOP+name))
    state = {n: files(TOP+n) for n in model.state_dict() if n.startswith('hyper_connection_mixer')}
    model.load_state_dict(state, strict=False, assign=True)
    model.layers = torch.nn.ModuleList(Layer(files, config, l, note) for l in range(depth))
    model.eval()

    @torch.no_grad()
    def run(ids):
        return model(input_ids=torch.as_tensor(np.asarray(ids), dtype=torch.long)[None], use_cache=False).last_hidden_state[0]
    return run, files


def compare(name, rows, head, mine, my_head):
    """The logits of both for every row that the head reads."""
    same, worst, spread, lead = 0, 0, 0, []
    for i in range(0, len(rows), 256):
        want, got = rows[i:i+256] @ head.T, torch.from_numpy(np.ascontiguousarray(mine[i:i+256])) @ my_head.T
        same += int((want.argmax(1) == got.argmax(1)).sum())
        worst, spread = max(worst, float((want-got).abs().max())), max(spread, float(want.abs().max()))
        best = want.topk(2).values
        lead.append(best[:, 0]-best[:, 1])
    print(f'{name}: {len(rows)} rows, first choice the same in {same}; logits differ by {worst:.1e} at most, the largest is {spread:.1f}; '
          f'smallest lead of a first choice {torch.cat(lead).min():.1e}', flush=True)
    assert same == len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('release', type=Path)
    p.add_argument('--answers', type=Path, help='what reference/qwen4_answers.py made of the release. Without it: random tokens, for a toy')
    p.add_argument('--texts', nargs='*', default=['japanese', 'long'])
    p.add_argument('--rows', type=int, default=3000, help='of a text at most')
    a = p.parse_args()
    streams, off = {}, []

    def note(layer, want):
        if len(streams[layer]):                         # the answers have the streams of the first rows of some texts only
            got, want = streams[layer], want[0].numpy()[:len(streams[layer])]
            off.append(np.abs(got.reshape(want.shape)-want).max()/np.abs(want).max())
        gc.collect()

    def ask(name, ids, mine, my_head):
        off.clear()
        start = time.time()
        run, files = official(a.release, note)
        rows = run(ids)
        print(f'{name}: the official code took {time.time()-start:.0f} s; streams behind the layers differ by',
              ' '.join(f'{x:.0e}' for x in off) or '- (not kept)', flush=True)
        compare(name, rows, files('lm_head.weight'), mine, my_head)
    if a.answers:
        made, kept = Answers(a.answers), 0
        with np.load(a.answers/'texts.npz') as t:
            rows = t['rows']
        for name in a.texts:
            at = made.span(name)
            kept = np.flatnonzero((made.texts['kept'] >= at.start) & (made.texts['kept'] < at.stop))
            streams.update({l: made.layer(l)['streams'][kept] for l in range(40)})
            ask(name, made.ids(name)[:a.rows], rows[at][:a.rows], Files(a.release)('lm_head.weight'))
        return
    model = ours.Model(ours.Exact(Release(a.release)), load(a.release/'config.json'))
    model.note = lambda name, value: streams.__setitem__(int(name.split('.')[1]), value) if name.count('.') == 1 else None
    rng, vocab, eos = np.random.default_rng(1), model.spec.vocab, model.spec.eos
    some = rng.integers(1, vocab, (2, a.rows))
    some[1, rng.random(a.rows) < .2] = eos
    some[1, [0, 5, 6]] = eos
    for name, ids in zip(('random', 'with ends'), some):
        x = model.read(model([ours.Sequence(model)], [ids]))
        ask(name, ids, x, torch.from_numpy(np.ascontiguousarray(model.w('head').T)))


if __name__ == '__main__':
    main()
