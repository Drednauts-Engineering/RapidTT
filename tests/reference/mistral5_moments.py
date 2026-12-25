"""Rounds the matrices of Mistral 5 for the inputs that they get from texts (tools/convert/fit.py): all but those of the experts and the draft.

    python -m tests.reference.mistral5_moments collect RELEASE CORPUS OUT MINUTES       the second moments of the inputs, for fit.Moments
    python -m tests.reference.mistral5_moments fit RELEASE MOMENTS OUT FORMAT           a set of these matrices alone, all in FORMAT

CORPUS is a JSON file with `seqs`, lists of tokens. They all go through one block of the reference before any goes through the next, and then OUT
gets its moments, up to 600 MB each, and in the end last.npy, the rows behind the last norm. collect always does one block, but after so many
MINUTES it begins no other one and ends with 3: called again, it goes on there.
"""
import json
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':          # before NumPy is there, for fit.py
    os.environ.setdefault('OPENBLAS_CORETYPE', 'Haswell')
import numpy as np

# The matrices whose inputs are kept, by the last part of their names, and what these are called. Others multiply the same ones.
INPUTS = dict(wq='x', wo='mixed', routed_expert_down_proj='z', routed_expert_up_proj='sum', w1='y', w2='h')
USES = dict(x='mixer.q mixer.k mixer.v mixer.kv mixer.z mixer.a mixer.b', mixed='mixer.out', z='mlp.into mlp.router', sum='mlp.outof',
            y='shared.up dense.up', h='shared.down dense.down')             # the names of the converter


def collect(release, corpus, out, minutes):
    import torch
    from .mistral5 import Sequence
    from .mistral5_fast import Fast, FastRelease, second
    torch.set_grad_enabled(False)
    out, ids, end = Path(out), [torch.tensor(s) for s in json.loads(Path(corpus).read_text())['seqs']], time.monotonic()+60*float(minutes)
    out.mkdir(parents=True, exist_ok=True)

    class Seen(Fast):
        parts, begun = {}, False

        def given(self, name, x):
            if part := INPUTS.get(name.rsplit('.', 1)[-1]):
                self.parts.setdefault(part, []).append(x)
            return x

        def block(self, i, *rest):
            if self.begun and time.monotonic() > end:
                sys.exit(3)
            self.begun, start, y = True, time.monotonic(), super().block(i, *rest)
            for part in [*self.parts]:
                write(f'layers.{i}.{part}', self.parts.pop(part))
            print(f'{time.monotonic()-start:4.0f} s  block {i}', flush=True)
            return y

    def write(name, parts):
        np.save(out/'part.npy', second([x for part in parts for x in part.split(2048)]).numpy())
        os.replace(out/'part.npy', out/f'{name}.npy')
    model = Seen(FastRelease(release), rounded=False)
    last = model([Sequence(model.c) for _ in ids], ids, out/'streams.npz')
    np.save(out/'last.npy', last.numpy())
    write('head', [last])
    files = {f'layers.{i}.{name}': f'layers.{i}.{part}.npy' for i in range(len(model.c.blocks)) for part, names in USES.items() for name in names.split()
             if (out/f'layers.{i}.{part}.npy').exists()}
    (out/'index.json').write_text(json.dumps(dict(about=dict(texts=Path(corpus).name, rows=sum(map(len, ids))),
                                              files=files | {'head': 'head.npy', 'head.few': 'head.npy'})))
    (out/'streams.npz').unlink()


def fit(release, moments, out, format):
    from rapidtt.spec.precision import Formats
    from tools.convert import mistral5 as convert
    from tools.convert.fit import Moments
    from tools.convert.release import Set

    class Fitted(convert.Converter):
        """Only what has moments."""
        def write(self, name, *rest, **more):
            if name in self.moments:
                super().write(name, *rest, **more)

        def place(self, *_):
            pass

        def vectors(self, *_, **__):
            pass
    moments = Moments(moments)
    c = Fitted(convert.Release(release), Set(out, dict(moments=moments.about)), Formats('fitted', {'*': format}, None), moments)
    for i in range(len(c.blocks)):
        c.block(i)
    c.matrix('head', 'output', file='head')
    c.out.close()


if __name__ == '__main__':
    dict(collect=collect, fit=fit)[sys.argv[1]](*sys.argv[2:])
