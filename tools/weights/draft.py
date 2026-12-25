"""The draft model in BFP2 or BFP4, fitted to recorded inputs of its own layers.

Dense matrices: LDLQ with the Gram matrix of their inputs. Experts: Gate and Up with the inputs routed to them and a
share of the layer's mean, for experts that are seldom chosen. Then Down is solved again for what the rounded Gate and Up
give it, and rounded too. The pages go into one file for every layer and one for the dense matrices, with store.json as
their index (rapidtt/v41/draft_converted.py reads them).
"""
from functools import cache, partial
import json

import numpy as np

from rapidtt.spec import MODEL, PRECISION
from rapidtt.v41 import bfp, expert_store, release_weights
from rapidtt.v41.draft_weights import DraftWeights
from tests.kv_formats import bf16

from . import ldlq
from .pages import exact, rounded, signs

PARTS = 'attention', 'shared', 'head', 'experts'                    # of the profile, that come from the converted set
DAMP, PRIOR, RIDGE = .04, 64., .2
EXPERT_THREADS, DENSE_THREADS = 3, 8                                # of BLAS, see ldlq.threads
DRAFT = MODEL.draft
FFN = DRAFT.layers[0].ffn
HIDDEN, INNER = MODEL.hidden, FFN.inner
H32 = np.sign(expert_store.hadamard()).astype(np.float32)*bf16(np.float32(1/np.sqrt(32)))    # as the cards have it
GAIN = float(32*np.float64(H32[0, 0])**2)                           # it is not quite orthogonal


class Weights:
    """The official matrices in FP32. head: that of the model, of which the draft has a copy in its own format."""
    def __init__(self, store):
        self.store, self.draft = store, DraftWeights(store)

    def shape(self, name):
        return self.store.specs['output.weight']['shape'] if name == 'head' else self.draft._entries[name][3]

    def __call__(self, name):
        if name == 'head':
            return (self.store._whole('output.weight').astype('<u4') << 16).view(np.float32)
        w = self.draft.tensor(name)
        # The inputs of wq_b were recorded before the learned scale of the norm.
        return w*self.draft.tensor(name.replace('wq_b', 'q_norm')) if name.endswith('.wq_b.weight') else w


def dense():
    """(name in the index, tensors that are rounded together, file and name of the Gram matrix), in the order of the pages."""
    markov, layers = 'mtp.2.markov_head.head.weight', range(len(DRAFT.layers))
    out = [('head', ['head'], 'dense_head.npz', 'head'), (markov, [markov], 'dense_head.npz', 'markov')]
    for l in layers:
        for k, gram in ((1, 'shared_gu'), (2, 'shared_down'), (3, 'shared_gu')):
            name = f'mtp.{l}.ffn.shared_experts.w{k}.weight'
            out.append((name, [name], f'dense_L{l}.npz', gram))
    for role, gram in (('wo_a', 'oa'), ('wo_b', 'ob'), ('wq_a', 'qkva'), ('wq_b', 'qb')):
        for l in layers:
            name = f'mtp.{l}.attn.{role}.weight'
            out.append((name, [name, *([name.replace('wq_a', 'wkv')] if role == 'wq_a' else [])], f'dense_L{l}.npz', gram))
    return out


def fit_dense(parts, grams, name, gram):
    def rounded(w, key):
        u = ldlq.card_factor(f'{name} ({key})', grams[key].astype('d'), DAMP, ldlq.by_lu)
        return ldlq.quantize(w, u, 4)
    w = np.concatenate(parts)
    if gram == 'oa':
        q = np.concatenate([rounded(g, f'oa{i}') for i, g in enumerate(np.split(w, 8))])
    else:
        q = rounded(w, gram)
    return np.split(q, np.cumsum([len(p) for p in parts])[:-1])


def swiglu(x, gate, up):
    a = np.minimum(x @ gate.T, 10)
    return a*(1/(1+np.exp(np.clip(-a, -80, 80))))*np.clip(x @ up.T, -10, 10)


class Recorded:
    """The inputs of the experts of a layer: rows of BF16, the experts of every row and their weights. Every tenth of the
    positions is held out and never used to fit."""
    def __init__(self, layer, recorded):
        self.layer = layer
        self.x, self.experts, self.weights = (np.load(recorded(f'{n}{layer}.npy'), mmap_mode='r') for n in ('act', 'idx', 'w'))
        self.fit = ~np.repeat(np.load(recorded('held.npy')), DRAFT.block)

    def rows(self, which):
        return (self.x[which].astype('<u4') << 16).view(np.float32)

    def of(self, expert):
        rows, slot = np.nonzero(self.experts == expert)
        used = self.fit[rows]
        return self.rows(rows[used]), self.weights[rows[used], slot[used]]

    def mean(self, count=16384):
        rows = np.flatnonzero(self.fit)
        rows = np.sort(np.random.default_rng(self.layer).choice(rows, min(count, len(rows)), replace=False))
        x, share = self.rows(rows), (self.weights[rows]**2).sum(1)
        return (x*share[:, None]).T @ x / share.sum()


def fit_expert(gate, up, down, layer, x, share, mean, gate_up_bits, down_bits):
    """The rounded matrices as the pages hold them: Up with the signs of Down, Down in the basis that its format has."""
    sign, n = signs(MODEL.depth+layer, INNER), len(x)
    h = ((x*(share**2)[:, None]).T @ x if n else np.zeros_like(mean)).astype('d')
    h += PRIOR*mean*max((share**2).sum()/max(n, 1), 1e-12)
    u = ldlq.factor(h if h.any() else mean.astype('d'), DAMP, ldlq.by_lu)
    g, a = (ldlq.quantize(w, u, gate_up_bits) for w in (gate, up))
    # The hidden layer as BFP2 Down gets it: with its signs and rotated by H32. BFP4 Down needs neither.
    def turn(m):
        return ((m*sign).reshape(len(m), INNER//32, 32) @ H32).reshape(m.shape) if down_bits == 2 else m
    start = turn(down)/GAIN if down_bits == 2 else down
    if n:
        want = bf16(swiglu(x, gate, up)*share[:, None])
        have = bf16(swiglu(x, g, a)*share[:, None])
        if down_bits == 2:
            have = bf16(turn(have))
        hh, cross = (have.T @ have).astype('d'), (want.T @ have).astype('d')
    else:
        hh, cross = np.eye(INNER), np.zeros((INNER, INNER))
    ridge = RIDGE*max(np.mean(np.diag(hh)), 1e-12)
    solved = np.linalg.solve(hh+ridge*np.eye(INNER), (down.astype('d') @ cross + ridge*start.astype('d')).T).T.astype('f')
    d = ldlq.quantize(solved, ldlq.factor(hh, DAMP, ldlq.by_lu), down_bits)
    return g, a*sign[:, None], d if down_bits == 2 else d*sign


@cache
def inputs(layer, recorded):
    r = Recorded(layer, recorded.file)
    return r, r.mean()


def dense_bits(name):
    return PRECISION.bits('draft.'+('attention' if '.attn.' in name else 'shared' if '.shared_experts.' in name else 'head'))


@cache
def _weights(config):
    """Each process opens and checks its own mappings. Only the file names travel to it."""
    return Weights(release_weights.Store(config))


def dense_pages(config, recorded, name, tensors, file, gram):
    weights = _weights(config)
    parts = [weights(t) for t in tensors]
    if dense_bits(name) == 8:
        return np.concatenate([rounded(name, (bf16(w).view('<u4') >> 16).astype('<u2'), 8) for w in parts])
    with ldlq.threads(DENSE_THREADS), np.load(recorded.file(file)) as grams:
        return np.concatenate([exact(name, w, 4) for w in fit_dense(parts, grams, name, gram)])


def expert_pages(config, recorded, layer, expert, bits):
    weights = _weights(config)
    with ldlq.threads(EXPERT_THREADS):
        r, mean = inputs(layer, recorded)
        name = f'mtp.{layer}.ffn.experts.{expert}.'
        fitted = fit_expert(*(weights(f'{name}w{k}.weight') for k in (1, 3, 2)), layer, *r.of(expert), mean, bits, bits)
        return np.concatenate([exact(name, w, bits).reshape(-1) for w in fitted])


def files(config, recorded):
    """[(name, size, functions that make the bytes)] of a converted set, the index last."""
    weights, bits = Weights(release_weights.Store(config)), PRECISION.bits('draft.experts')
    index, out = dict(version=1, layers={}, dense={}), []

    def place(at, shapes, bits):
        """[first word, words, words of a page] of matrices that follow each other, and the end."""
        page, words = (expert_store.PAGE[2] if bits == 2 else bfp.page_bytes(bits))//4, []
        for n, k in shapes:
            words.append([at, n//32*(k//256 | 1)*page, page])
            at += words[-1][1]
        return words, at
    for l in range(len(DRAFT.layers)):
        at, index['layers'][l] = 0, {}
        for e in range(FFN.experts):
            words, at = place(at, [(INNER, HIDDEN), (INNER, HIDDEN), (HIDDEN, INNER)], bits)
            index['layers'][l][e] = dict(gu=bits, dn=bits, file=f'L{l}.bin', words=words)
        out.append((f'L{l}.bin', 4*at, tuple(partial(expert_pages, config, recorded, l, e, bits) for e in range(FFN.experts))))
    at = 0
    for name, tensors, *_ in dense():
        words, at = place(at, map(weights.shape, tensors), dense_bits(name))
        index['dense'][name] = dict(bits=dense_bits(name), file='dense.bin', words=words)
    out.append(('dense.bin', 4*at, tuple(partial(dense_pages, config, recorded, *m) for m in dense())))
    index = json.dumps(index).encode()
    return [*out, ('store.json', len(index), (partial(bytes, index),))]
