"""mistral5.py, fast enough for 64,000 rows: the same numbers but for the last bits of FP32 (tests/test_mistral5_reference.py).

The recurrence of the linear attention and the decoding of the experts are in C++, the sparse attention takes many rows at once, and
every expert goes to one of THREADS threads. A run through Nano takes the experts from the disk once and about 100 KB a row.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import c_int64, c_void_p
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np
import torch
from torch.nn.functional import silu, softplus

from .mistral5 import Model, Past, Release, fp8, unit

THREADS = 6
SOME = 8192                         # rows that the linear attention takes at once
torch.set_num_threads(THREADS)
POOL = ThreadPoolExecutor(THREADS, initializer=torch.set_num_threads, initargs=(1,))


def library():
    """mistral5_fast.cpp, compiled once for every content."""
    source = Path(__file__).with_suffix('.cpp')
    built = Path(tempfile.gettempdir())/f'mistral5-{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.so'
    if not built.is_file():
        part = built.with_suffix(f'.{os.getpid()}')
        subprocess.run(['c++', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', part, source], check=True)
        part.replace(built)
    return ctypes.CDLL(built)


LIB = library()


def at(x):
    return c_void_p(x.data_ptr())


def save(path, **arrays):
    """np.savez(), after which the file is there as a whole or as it was before."""
    part = path.with_suffix('.part.npz')
    np.savez(part, **arrays)
    part.replace(path)


class FastRelease(Release):
    mine = threading.local()

    def expert(self, prefix, i):
        """As there, but in memory that the next expert of the same thread takes again."""
        return [self.decode(f'{prefix}experts.{i}.{w}.weight', w) for w in ('w1', 'w2')]

    def decode(self, name, place):
        codes, scales = self.raw(name), self.raw(name+'_scale')
        shape = len(codes), 2*codes.shape[1]
        out = vars(self.mine).get(place)
        if out is None or out.shape != shape:
            out = vars(self.mine)[place] = torch.empty(shape)
        LIB.mxfp4(at(codes), at(scales), at(out), c_int64(scales.numel()))
        return out


class Fork(Past):
    """Of the later stages of a draft, for every row at once: each goes on from its own row of `past`, and sees the rows up to that one and
    what its own stages have added."""
    def __init__(self, past):
        self.k, self.v, self.index, self.rows = past.k, past.v, past.index, len(past.k)


def large(x, w):
    """x @ w.T for a matrix of so many outputs in BF16 that it would need too much memory in FP32."""
    return torch.cat(list(POOL.map(lambda part: x @ part.float().T, w.split(8192))), 1)


def spread(f, x, rows):
    """f of every `rows` rows of x, in the threads. That is faster than one operation in several threads, which wait for the last one."""
    return torch.cat(list(POOL.map(f, x.split(rows))))


def second(pieces, side=768):
    """The sum of x x' over all rows of these pieces [rows, n], [n, n]. A row counts as if all were of the same size, as in tools/convert/moments.py."""
    n = pieces[0].shape[1]
    out, sides = torch.empty(n, n), [slice(i, min(i+side, n)) for i in range(0, n, side)]
    share = list(POOL.map(lambda x: 1/(x.square().mean(1, keepdim=True)+1e-12), pieces))

    def one(job):                                       # it is symmetric
        down, across = job
        h = torch.zeros(down.stop-down.start, across.stop-across.start)
        for x, counts in zip(pieces, share):
            h.addmm_(x[:, down].T, x[:, across]*counts)
        out[down, across], out[across, down] = h, h.T
    list(POOL.map(one, [(a, b) for i, a in enumerate(sides) for b in sides[i:]]))
    return out


class Fast(Model):
    def given(self, name, x):
        """What the product with this matrix gets for x: as it is. mistral5_quality.py rounds it."""
        return x

    def linear(self, name, x):
        w, coarse = self.matrix(name)
        return spread(lambda x: self.keep((fp8(x, 32) if coarse else x) @ w.T), self.given(name, x), 512)

    def route(self, prefix, z):
        return super().route(prefix, self.given(prefix+'gate', z))

    def read(self, streams, logit, norm):
        return torch.cat(list(POOL.map(lambda some: super(Fast, self).read(some, logit, norm), streams.split(1024, 1))))

    def write(self, streams, prefix, update):
        out = torch.empty_like(streams)

        def some(a):
            rows = slice(a, a+1024)
            out[:, rows] = super(Fast, self).write(streams[:, rows], prefix, update[rows])
        list(POOL.map(some, range(0, len(update), 1024)))
        return out

    def relu2(self, x):
        """As there, but in place."""
        return self.keep(x.div_(self.c.clamp).tanh_().relu_().mul_(self.c.clamp).square_())

    def delta(self, prefix, x, cuts, states):
        c, h, n = self.c, self.c.delta_heads, len(cuts)//2
        if n and len(x) > SOME:                         # a row has 17,000 numbers on the way
            middle = cuts[n].start
            return torch.cat([self.delta(prefix, x[:middle], cuts[:n], states[:n]),
                              self.delta(prefix, x[middle:], [slice(r.start-middle, r.stop-middle) for r in cuts[n:]], states[n:])])
        q, k, v = (self.linear(prefix+name, x) for name in ('wq', 'wk', 'wv'))
        kernels = [self.w(f'{prefix}{name}_conv1d.weight') for name in 'qkv']
        gate = silu(self.linear(prefix+'wo_gate', x)).view(-1, h, c.value)
        forget = -torch.exp(self.w(prefix+'decay.A_log'))*softplus(self.linear(prefix+'w_decay', x)+self.w(prefix+'decay.dt_bias'))
        stay = torch.exp(forget if c.floor is None else forget.clamp_min(c.floor))
        beta = torch.sigmoid(self.linear(prefix+'w_beta', x)).view(-1, h, c.updates)
        out, norm, ago = torch.empty(len(x), h, c.value), self.w(prefix+'o_norm.weight').view(h, c.value), c.conv-1
        last = [state.last.split([t.shape[1] for t in (q, k, v)], -1) for state in states]       # the rows before these

        def one(job):
            """A head for the rows of a sequence."""
            rows, state, before, i = job
            made = []
            for raw, kernel, first in zip((q, k, v), kernels, before):
                some = slice(i*raw.shape[1]//h, (i+1)*raw.shape[1]//h)
                past = torch.cat([first[:, some], raw[rows, some]])
                made.append(self.keep(silu(sum(past[t:len(past)-ago+t]*kernel[some, t] for t in range(c.conv)))))
            own, y = [unit(made[0]), unit(made[1].unflatten(-1, (c.updates, -1))), made[2]], torch.empty(rows.stop-rows.start, c.value)
            own += [stay[rows, i].contiguous(), beta[rows, i].contiguous(), y]
            LIB.delta(*map(at, own), at(state.s[i]), *map(c_int64, (len(y), 1, c.updates, c.value, c.key)))
            y = self.keep(y)*gate[rows, i]
            out[rows, i] = self.keep(y*torch.rsqrt(y.square().mean(-1, keepdim=True)+c.eps)*norm[i])
        list(POOL.map(one, [(rows, state, before, i) for rows, state, before in zip(cuts, states, last) if rows.stop > rows.start for i in range(h)]))
        for rows, state in zip(cuts, states):
            state.last = torch.cat([state.last, torch.cat([t[rows][-ago:] for t in (q, k, v)], -1)])[-ago:]
        return self.linear(prefix+'wo', out.flatten(1))

    def attend(self, prefix, x, cuts, pasts, coarse):
        c = self.c
        q = self.linear(prefix+'wq', x).view(-1, c.heads, c.head).transpose(0, 1)
        k, v = self.linear(prefix+'wk', x), self.linear(prefix+'wv', x)
        if coarse and self.rounded:
            k, v = fp8(k, 128), fp8(v, 128)
        iq, share = self.index(prefix+'indexer.', x, cuts, pasts)
        out, jobs = torch.empty(c.heads, len(x), c.head), []
        for rows, past in zip(cuts, pasts):
            first = len(past.k)-rows.start
            past.k, past.v = torch.cat([past.k, k[rows]]), torch.cat([past.v, v[rows]])
            n = past.rows if isinstance(past, Fork) else len(past.k)
            jobs += [(slice(a, min(a+256, rows.stop)), past, first, n) for a in range(rows.start, rows.stop, 256)]

        def one(job):
            part, past, first, n = job
            last = first+part.stop
            own, all_ = torch.arange(first+part.start, last)[:, None], torch.arange(last)
            seen = (all_ <= own % n) | (all_ % n == own % n) & (all_ <= own)                    # [rows, rows so far]
            if last > c.top:
                score = torch.einsum('rh,rhp->rp', share[part], torch.relu(iq[part] @ past.index[:last].T)).masked_fill_(~seen, -math.inf)
                seen &= torch.zeros_like(seen).scatter_(1, score.argsort(descending=True, stable=True)[:, :c.top], True)
            score = (q[:, part] @ past.k[:last].T/math.sqrt(c.head)).masked_fill_(~seen, -math.inf)
            out[:, part] = torch.softmax(score, -1) @ past.v[:last]
        list(POOL.map(one, jobs))
        return self.linear(prefix+'wo', self.keep(out).transpose(0, 1).flatten(1))

    def feed(self, prefix, x):
        (w1, coarse), (w2, _) = self.matrix(prefix+'w1'), self.matrix(prefix+'w2')

        def some(x):
            x = self.given(prefix+'w1', x)
            y = self.given(prefix+'w2', self.relu2(self.keep((fp8(x, 32) if coarse else x) @ w1.T)))
            return self.keep((fp8(y, 32) if coarse else y) @ w2.T)
        return spread(some, x, 256)

    def experts(self, prefix, latent, ids, share):
        out, x = torch.zeros_like(latent), fp8(latent, 32) if self.rounded else latent
        order, count = ids.flatten().argsort(stable=True), torch.bincount(ids.flatten(), minlength=self.c.experts).tolist()

        def one(job):
            e, places = job
            rows, (w1, w2) = places//ids.shape[1], self.w.expert(prefix, e)
            y = self.relu2(self.keep(self.given(prefix+'experts.up', x[rows]) @ w1.T))
            y = self.keep(self.given(prefix+'experts.down', fp8(y, 32) if self.rounded else y) @ w2.T)
            return rows, y*share.flatten()[places, None]
        for rows, y in POOL.map(one, [(e, places) for e, places in enumerate(order.split(count)) if len(places)]):
            out.index_add_(0, rows, y)
        return self.keep(out)

    def embed(self, ids):
        return self.w.raw('tok_embeddings.weight')[ids].float()

    def logits(self, x):
        return large(x, self.w.raw('output.weight'))

    def __call__(self, sequences, chunks, kept=None):
        """As there. kept: a file for the streams after every block. When it is there, another process has begun: this one goes on behind the
        last block of that, and what the blocks before leave in the sequences is missing."""
        ends = torch.tensor([len(chunk) for chunk in chunks]).cumsum(0).tolist()
        cuts, first = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)], 0
        if kept and kept.exists():
            with np.load(kept) as z:
                first, streams = int(z['blocks']), torch.from_numpy(z['streams'])
        else:
            streams = self.embed(torch.cat([torch.as_tensor(chunk) for chunk in chunks])).expand(self.c.streams, -1, -1)
        for i in range(first, len(self.c.blocks)):
            streams = self.block(i, streams, cuts, [s.blocks[i] for s in sequences])
            self.note(f'streams.{i}', streams)
            if kept:
                save(kept, blocks=i+1, streams=streams.numpy())
        return self.read(streams, 'wide_residual_readout.read_logit', 'norm')

    def drafts(self, sequences, chunks, x, stages):
        """Draft after every row of the trunk at once: [stages, rows, dim]. chunks: all tokens of the sequences, x: their rows after the last
        norm. Stage s of row i reads token i+s+1 and what the stage before gave, so its logits propose token i+s+2. Token 0 stands for
        those behind the end."""
        out = []
        for s in range(stages):
            x = self.draft(sequences, [torch.cat([ids, ids.new_zeros(s+1)])[s+1:] for ids in map(torch.as_tensor, chunks)], x)
            if not s:
                for sequence in sequences:
                    sequence.draft = Fork(sequence.draft)
            out.append(x)
        return torch.stack(out)
