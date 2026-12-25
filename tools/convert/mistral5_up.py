"""BFP2 for the transposed Up of Mistral 5. Run the release once, rounding every expert on its own inputs as we go.

A checkpoint has the residual streams after a whole block and the tiles of every Up through that block. It is independent of the
number of hosts. No need to run the reference, or fit, twice for two hosts. The ordinary converter writes the sets, as for MXFP4.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import warnings

import numpy as np
import torch

from tests.reference import mistral5 as ref, mistral5_fast as fast
from tests.reference.mistral5_answers import Tokenizer
from tests.reference.mistral5_moments import INPUTS, USES
from tools.weights import ldlq
from . import calibration_inputs as calibration, often, texts as reading, tiles

LENGTH, PRIOR, DAMP = 1024, 512, .30


def up(w, h):
    """w [inner, latent], h its damped moment. Six or twelve blocks of 128 inputs, with feedback within and across blocks."""
    rows, n = w.shape
    u = torch.linalg.solve_triangular(torch.linalg.cholesky(h.flip((0, 1))), torch.eye(n), upper=False).flip((0, 1)).contiguous()
    a, q = w.clone(), torch.empty_like(w)
    bits, error = np.full(rows, 2, 'u1'), torch.empty(rows, ldlq.BLOCK)
    for i in range(0, n, ldlq.BLOCK):
        j = min(i+ldlq.BLOCK, n)
        ldlq.step(a[:, i:j].numpy(), None, u[i:j, i:j].numpy(), bits, q[:, i:j].numpy(), error[:, :j-i].numpy(), up=True)
        if j < n:
            a[:, j:].addmm_(error, u[i:j, j:], alpha=-1.)
    # Inside a tile, 16 inputs of one output share an exponent. Between tiles it is the input tile that comes first.
    packed = tiles.pack(q.numpy(), 'bfp2')
    return packed.reshape(rows//32, n//32, -1).transpose(1, 0, 2).copy()


class Reader(fast.FastRelease):
    """Use the mapping that the converter already has. Don't keep hundreds of GB mapped into the resident set."""
    def __init__(self, release):
        self.source, self.where, self.config = release, release.where, ref.Config(release.params)

    def raw(self, name):
        x = self.source.raw(name)
        if self.where[name][1] == 'BF16':
            return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(x)


class Fitting(fast.Fast):
    def __init__(self, release, cache):
        super().__init__(Reader(release), rounded=False)
        self.cache, self.parts, self.worker = cache, {}, threading.local()

    def given(self, name, x):
        """Also collect moments of the trunk, as in mistral5_moments. The 256-row parts of a dense feed-forward may finish in
        any order: before summing them put them back in source order. w1 and w2 of a part run on the same thread."""
        if part := INPUTS.get(name.rsplit('.', 1)[-1]):
            if part == 'y':
                self.worker.row = x.storage_offset()
            index = self.worker.row if part in ('y', 'h') else 0
            self.parts.setdefault(part, []).append((index, x))
        return x

    def moments(self, i):
        for part in list(self.parts):
            chunks = sorted(self.parts.pop(part), key=lambda pair: pair[0])
            h = fast.second([piece for _, x in chunks for piece in x.split(2048)])
            np.save(self.cache/f'layers.{i}.{part}.npy', h.numpy())

    def experts(self, prefix, latent, ids, share):
        path = self.cache/f'{prefix}bin'
        write = not path.exists()
        part = path.with_suffix('.part')
        if write:
            part.write_bytes(b'')
        shared, out = latent.T @ latent/len(latent), torch.zeros_like(latent)
        on = np.empty((self.c.experts, self.c.inner), np.uint16) if often.collect(self.w.source.params) else None
        count = torch.bincount(ids.flatten(), minlength=self.c.experts).tolist()
        order = ids.flatten().argsort(stable=True).split(count)

        def one(e):
            places = order[e]
            rows, weight = places//ids.shape[1], share.flatten()[places, None]
            w1, w2 = self.w.expert(prefix, e)
            x = latent[rows]
            # The release, not what we just rounded, supplies the calibration of the following layers.
            h = self.relu2(x @ w1.T)
            y = (h @ w2.T)*weight
            if on is not None:                         # as in tests/reference/mistral5_often.py; at most 8192 rows
                on[e] = ((h > 0).sum(0) * (w2 != 0).any(0)).numpy()
            if write:
                data = up(w1, calibration.moment(shared, x, weight, PRIOR, DAMP))
                with part.open('r+b') as f:
                    f.seek(e*data.nbytes)
                    f.write(data.data)
            return rows, y

        for rows, y in fast.POOL.map(one, range(self.c.experts)):
            out.index_add_(0, rows, y)
        if on is not None:
            np.save(self.cache/f'{prefix}on.npy', on)
        if write:
            part.replace(path)
        return out


def alone():
    torch.set_num_threads(1)
    tiles.alone()


def fit(release, cache, texts=None, say=print):
    """Return the recipe, leaving the tiles of all experts (including the draft) under cache. Resume only for the same inputs."""
    tokenizer = Tokenizer(release.folder/'tekken.json')
    if texts is None:
        texts = reading.standard('mistral5')
    chunks, about = calibration.inputs(texts, tokenizer.encode, LENGTH)
    recipe = dict(**about, method='ldlq', exponents=[0, 1], prior=PRIOR, damping=DAMP, release=release.revision)
    if often.collect(release.params):
        recipe['counts'] = 'nonzero'                # an earlier cache of Flash without these cannot finish a set
    meta = cache/'recipe.json'
    if not cache.exists():
        cache.mkdir(parents=True)
        meta.write_text(json.dumps(recipe))
    if not meta.exists() or json.loads(meta.read_text()) != recipe:
        raise ValueError(f'{cache}: another calibration or release, use a new directory')
    if (cache/'index.json').exists():
        return recipe
    threads, old = torch.get_num_threads(), fast.POOL
    torch.set_num_threads(1)
    with ThreadPoolExecutor(int(os.getenv('OMP_NUM_THREADS', os.cpu_count())), initializer=alone) as pool, warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
        fast.POOL = pool
        try:
            model = Fitting(release, cache)
            run(model, [torch.tensor(ids) for ids in chunks], say)
            files = {f'layers.{i}.{name}': f'layers.{i}.{part}.npy' for i in range(len(model.c.blocks)) for part, names in USES.items()
                     if (cache/f'layers.{i}.{part}.npy').exists() for name in names.split()}
            index = dict(about=about, files=files | {'head': 'head.npy', 'head.few': 'head.npy'})
            part = cache/'index.part'
            part.write_text(json.dumps(index))
            part.replace(cache/'index.json')
            (cache/'streams.npz').unlink(missing_ok=True)
        finally:
            fast.POOL = old
            torch.set_num_threads(threads)
    return recipe


def run(model, ids, say):
    c, state = model.c, model.cache/'streams.npz'

    def embed(tokens):
        return model.embed(tokens).expand(c.streams, -1, -1)

    def advance(i, streams, cuts):
        kind = ref.Delta if c.blocks[i].mixer == 'M' else ref.Past
        result = model.block(i, streams, cuts, [kind(c) for _ in cuts])
        model.w.source.forget()
        model.moments(i)
        say(f'calibrated block {i}', flush=True)
        return result

    streams = calibration.blocks(ids, len(c.blocks), embed, advance, state, fast.save)
    x = model.read(streams, 'wide_residual_readout.read_logit', 'norm')
    np.save(model.cache/'head.npy', fast.second(x.split(2048)).numpy())
    following = [torch.nn.functional.pad(seq[1:], (0, 1)) for seq in ids]
    model.draft([SimpleNamespace(draft=ref.Past(c)) for _ in ids], following, x)
    model.w.source.forget()
    say('calibrated draft', flush=True)
