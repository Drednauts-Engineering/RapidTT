"""The second moments of Muse Glimmer 1.5 on the CPU, in NumPy: what moments.py makes on a card, from the official weights in FP32.
glimmer_layers.py has the same layer for a card, and says which matrix reads which input (reads()).

The weights of one layer are in memory at a time. The texts go through it in groups of about ROWS rows, their attention one by one; a text is not longer
than the window of a layer, so every row sees all rows of its text before it. After every layer the moments of that layer and the residuals behind it go to
the disk: called again, collect() goes on there. OMP_NUM_THREADS threads compute, each with a BLAS of its own, as in fit.py. For 8,192 rows that takes
about 6 GB.
"""
import json
import os
from pathlib import Path
import time

import numpy as np

from tools.weights.ldlq import threads

from .glimmer_layers import Glimmer as OnCards
from .release import fp32
from .tiles import workers

ROWS = 4096                         # tokens that go through a layer together
ALONG, SIDE = 256, 1024             # rows of a product and inputs of a block of a moment that a thread takes at a time
AT = 'model.language_model.'


def mul(x, w):
    """x @ w.T in the threads."""
    out = np.empty((len(x), len(w)), 'f')

    def some(i):
        np.matmul(x[i:i+ALONG], w.T, out=out[i:i+ALONG])
    list(workers().map(some, range(0, len(x), ALONG)))
    return out


def gram(x, out):
    """Adds x.T @ x to out. It is symmetric, so each block above the diagonal is computed once."""
    cuts = [slice(i, i+SIDE) for i in range(0, x.shape[1], SIDE)]

    def some(at):
        a, b = at
        h = x[:, cuts[a]].T @ x[:, cuts[b]]
        out[cuts[a], cuts[b]] += h
        if a != b:
            out[cuts[b], cuts[a]] += h.T
    list(workers().map(some, [(a, b) for a in range(len(cuts)) for b in range(a, len(cuts))]))


def rms(x, eps, scale=None):
    y = x*(1/np.sqrt(np.square(x).mean(-1, keepdims=True)+eps))
    return y if scale is None else y*scale


class Glimmer:
    reads = OnCards.reads           # {name of a matrix in the set: name of its inputs} of layer l; l = depth is the head

    def __init__(self, release, model):
        """release: release.Release of the model."""
        self.r, self.model, self.depth = release, model, model.depth

    def matrix(self, name):
        """[outputs, inputs], as the release has it: read from the disk in one piece."""
        return fp32(np.array(self.r.raw(name+'.weight')))

    def begin(self, ids):
        table = self.r.raw(AT+'embed_tokens.weight')
        return rms(fp32(table[ids]), self.model.norm_eps)

    def layer(self, l):
        """Reads the weights of layer l. Returns step(x, texts, see): x [rows, hidden] of some texts, one behind the other, goes through the layer.
        texts: a slice for each. see(part, inputs) is told what is multiplied."""
        model, eps = self.model, self.model.norm_eps
        if l == self.depth:
            last = 1+fp32(self.r.raw(AT+'norm.weight'))

            def finish(x, texts, see):
                x = rms(x, eps, last)
                see('head', x)
                return x
            return finish
        layer, at = model.layers[l], f'{AT}layers.{l}.'
        m, post = layer.mixer, layer.residual.post_eps
        norms = [1+fp32(self.r.raw(f'{at}{x}_layernorm.weight')) for x in ('input', 'post_attention', 'pre_feedforward', 'post_feedforward')]
        q, k, v, gate, out = (self.matrix(f'{at}self_attn.{x}_proj') for x in ('q', 'k', 'v', 'gate', 'o'))
        up = [self.matrix(f'{at}mlp.{x}_proj') for x in ('gate', 'up')]
        down = self.matrix(at+'mlp.down_proj')
        dim, scale = m.head_dim, np.float32(m.norm.queries/m.head_dim**.5)

        def turned(h, position):
            """RoPE: number i of a head turns with number i+dim/2."""
            angle = np.outer(position, m.rope.theta**-(np.arange(0, dim, 2)/dim)).astype('f')[:, None]
            a, b, cos, sin = h[..., :dim//2], h[..., dim//2:], np.cos(angle), np.sin(angle)
            return np.concatenate([a*cos-b*sin, b*cos+a*sin], -1)

        def attend(queries, keys, values):
            """[rows, heads, dim] of one text. The heads of the queries share those of the keys."""
            n, each = len(queries), m.heads//m.kv_heads
            found = np.empty_like(queries)
            for g in range(m.kv_heads):
                part = queries[:, g*each:(g+1)*each].transpose(1, 0, 2).reshape(each*n, dim)
                for first in range(0, n, 256):              # so many rows at a time, or the scores take too much memory
                    rows = np.arange(first, min(first+256, n))
                    scores = (part.reshape(each, n, dim)[:, rows].reshape(-1, dim)*scale) @ keys[:rows[-1]+1, g].T
                    scores = scores.reshape(each, len(rows), -1)
                    scores = np.where(np.arange(scores.shape[-1]) <= rows[:, None], scores, -np.inf).astype('f')
                    scores -= scores.max(-1, keepdims=True)
                    np.exp(scores, out=scores)
                    scores /= scores.sum(-1, keepdims=True)
                    got = scores.reshape(-1, scores.shape[-1]) @ values[:rows[-1]+1, g]
                    found[rows, g*each:(g+1)*each] = got.reshape(each, len(rows), dim).transpose(1, 0, 2)
            return found.reshape(n, -1)

        def step(x, texts, see):
            y = rms(x, eps, norms[0])
            see('mixer', y)
            queries, keys, values, gates = (mul(y, w) for w in (q, k, v, gate))
            a = np.empty((len(x), m.heads*dim), 'f')

            def one(text):
                n = text.stop-text.start
                qs, ks = (rms(h[text].reshape(n, -1, dim), eps) for h in (queries, keys))
                if m.rope:
                    qs, ks = turned(qs, np.arange(n)), turned(ks, np.arange(n))
                a[text] = attend(qs, ks, values[text].reshape(n, -1, dim))
            list(workers().map(one, texts))
            a *= 1/(1+np.exp(-gates))
            see('out', a)
            x = x+rms(mul(a, out), post, norms[1])
            y = rms(x, eps, norms[2])
            see('ffn', y)
            h = mul(y, up[0])
            h *= 1/(1+np.exp(-h))
            h *= mul(y, up[1])
            see('down', h)
            return x+rms(mul(h, down), post, norms[3])
        return step


def groups(sizes):
    """[texts that go through a layer together], each a list of their numbers. In the order of the texts."""
    out, rows = [[]], 0
    for i, n in enumerate(sizes):
        if rows+n > ROWS and rows:
            out, rows = [*out, []], 0
        out[-1].append(i)
        rows += n
    return out


def collect(layers, folder, about, ids, ends, counts, say=print):
    """The moments of all layers in a directory that fit.Moments reads. ids, ends, counts: as in moments.Layers. A row counts as if it were as large
    as any other, as in moments.Moment."""
    folder, depth = Path(folder), layers.depth
    files = {}
    for l in range(depth+1):
        file = lambda part: f'layers.{l}.{part}.npy' if l < depth else f'{part}.npy'
        files |= {name: file(part) for name, part in layers.reads(l).items()}
    index = json.loads(json.dumps(dict(about=about, files=files)))
    folder.mkdir(parents=True, exist_ok=True)
    began, done = folder/'about.json', folder/'done'
    if began.exists() and json.loads(began.read_text()) != index['about']:
        raise ValueError(f'{folder} has the moments of other texts')
    began.write_text(json.dumps(index['about']))
    begun = int(done.read_text()) if done.exists() else 0
    if begun > depth:
        return
    sizes = np.diff(ends, prepend=0)
    starts = ends-sizes                             # cuts: (the rows of a group, where each of its texts is in them)
    cuts = [(slice(starts[g[0]], ends[g[-1]]), [slice(starts[i]-starts[g[0]], ends[i]-starts[g[0]]) for i in g]) for g in groups(sizes)]
    hidden = layers.model.hidden
    rows = lambda l, mode='r+': np.memmap(folder/f'rows-{l % 2}.bin', '<f4', mode, shape=(len(ids), hidden))
    if not begun:
        x = rows(0, 'w+')
        for span, _ in cuts:
            x[span] = layers.begin(ids[span])
        rows(1, 'w+')
        x.flush()
    with threads(1), np.errstate(over='ignore'):
        for l in range(begun, depth+1):
            start, step, sums = time.monotonic(), layers.layer(l), {}
            have, make = rows(l, 'r'), rows(l+1)
            for span, texts in cuts:
                count = np.sqrt(counts[span]).astype('f')[:, None]

                def see(part, x):
                    if part not in sums:
                        sums[part] = np.zeros((x.shape[1],)*2, 'f')
                    gram(x*(count/np.sqrt(np.square(x).mean(-1, keepdims=True)+1e-12)), sums[part])
                make[span] = step(np.array(have[span]), texts, see)
            make.flush()
            for part, h in sums.items():
                name = f'layers.{l}.{part}.npy' if l < depth else f'{part}.npy'
                np.save(folder/'part.npy', h)
                os.replace(folder/'part.npy', folder/name)
            done.write_text(str(l+1))
            say(f'calibration: layer {l} of {depth}, {len(ids)} rows, {time.monotonic()-start:.0f} s')
    for i in range(2):
        (folder/f'rows-{i}.bin').unlink(missing_ok=True)
    (folder/'index.json').write_text(json.dumps(index))
