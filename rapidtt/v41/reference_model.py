"""The reference: the text model computed on the CPU, in one process or on two hosts, without anything of the cards."""
from functools import lru_cache, partial

import numpy as np

from ..engine import Sequence as Tokens
from ..images import FIRST
from ..spec import MODEL
from ..timing import mark, start
from .reference_attention import Cache, attend_batch, rms
from .reference_experts import ParallelExperts
from .reference_weights import CPU

# engram_ids runs for every row of a step.
NGRAM_ORDER, NGRAM_HEADS = MODEL.ngram.order, MODEL.ngram.heads


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def mixes(device, prefix, h):
    flat = h.reshape(len(h), -1)
    norm = np.sqrt(np.mean(flat*flat, axis=1, keepdims=True) + 1e-20)
    z = device.linear(prefix+'fn.weight', flat) / norm
    factors = device.weight(prefix+'scale.weight')
    z = z * np.repeat(factors, (4, 4, 16)) + device.weight(prefix+'base.weight')
    pre, post = sigmoid(z[:, :4]) + 1e-6, 2 * sigmoid(z[:, 4:8])
    a = z[:, 8:].reshape(-1, 4, 4)
    a = np.exp(a - a.max(axis=-1, keepdims=True))
    a = a / a.sum(axis=-1, keepdims=True) + 1e-6
    for i in range(20):
        if i:
            a /= a.sum(axis=-1, keepdims=True) + 1e-6
        a /= a.sum(axis=-2, keepdims=True) + 1e-6
    return pre, post, a


def engram_ids(hash, layer, tokens):
    """The rows of the n-gram table for the last token (spec/ngram.py). An image is like the start of the text: no n-gram
    has one of its tokens or reaches over it."""
    remap, pad = hash.tokens, hash.pad
    factors, primes, offsets = hash.factors[layer], hash.primes[layer], hash.offsets[layer]
    code, ids = 0, []
    for lag in range(NGRAM_ORDER):
        token = tokens[-1-lag] if len(tokens) > lag else pad
        if token >= FIRST:
            token, tokens = pad, ()
        code ^= remap[token] * factors[lag]
        if lag:
            start = (lag-1)*NGRAM_HEADS
            ids.extend(offsets[i] + code % primes[i] for i in range(start, start+NGRAM_HEADS))
    return ids


def engram(device, layer, table, h):
    prefix = f'blk.{layer}.engram_'
    kv = device.linear(prefix+'kv.weight', table).reshape(len(h), 5, 5120)
    k, v = kv[:, :4], kv[:, 4:5]
    corr = (rms(h, 1) * rms(k, 1) * device.weight(prefix+'gate.weight')).sum(axis=-1)
    signed = np.copysign(np.sqrt(np.maximum(np.abs(corr) * (5120 ** -0.5), 1e-6)), corr)
    return h + sigmoid(signed)[..., None] * v


class Sequence(Tokens):
    """With its KV: the model on the CPU keeps none itself."""
    def __init__(self):
        super().__init__()
        self.cache = Cache()

    def fork(self):
        """Share sealed prefix pages. Appends must have private writable tails."""
        if self.failed or self.cache.checkpoints is not None:
            raise ValueError("cannot share an incomplete step")
        child = Sequence()
        child.tokens = self.tokens.copy()
        child.cache.window = [w.copy() for w in self.cache.window]
        for layer, source in self.cache.global_kv.items():
            target = child.cache.global_kv[layer]
            target.count, target.partial = source.count, source.partial
            target.pages = source.pages.copy()
            if source.count % 256:
                target.pages[-1] = target.pages[-1].copy()
        return child


class Model:
    def __init__(self, store, link=None, profile=False):
        self.store = store
        self.link = link
        self.device = CPU(store)
        # Immutable 256-float rows. Bound the decoded working set to 16 MiB per model.
        self.engram_row = lru_cache(16384)(partial(self.device.weight, 'per_layer_token_embd.weight'))
        self.experts = ParallelExperts(self.device, link)
        self.profiles = [] if profile else None

    def close(self):
        self.experts.close()
        self.engram_row.cache_clear()

    def step(self, sequences, token_ids, trace=None, logits=True, kv_only=False):
        return self._forward(sequences, [[t] for t in token_ids], trace, logits, kv_only)

    def prefill(self, sequences, chunks, trace=None, kv_only=False):
        """One contiguous causal chunk per sequence with shared projections."""
        return self._forward(sequences, chunks, trace, False, kv_only)

    def verify(self, seq, inputs, trace=None):
        if not 2 <= len(inputs) <= 128:
            raise ValueError('verification needs a current token and 1–127 proposals')
        return self.verify_batch([seq], [inputs], trace)

    def verify_batch(self, sequences, chunks, trace=None):
        if any(not 1 <= len(chunk) <= 128 for chunk in chunks):
            raise ValueError('invalid verification width')
        return self._forward(sequences, chunks, trace, True, False, verify=True)

    def _forward(self, sequences, chunks, trace, logits, kv_only, verify=False):
        if kv_only and logits:
            raise ValueError("decoder replay required for logits")
        if not sequences or len(sequences) != len(chunks) or len(set(sequences)) != len(sequences):
            raise ValueError('expected one chunk per independent sequence')
        for seq, chunk in zip(sequences, chunks):
            if (seq.failed or seq.cache.checkpoints is not None or not len(chunk) or len(seq.tokens)+len(chunk) > 1048576
                    or any(not 0 <= t < 129280 for t in chunk)):
                raise ValueError("invalid sequence state, token or context length")
        rank = self.link.rank if self.link else None
        rec = None
        if self.profiles is not None:
            rec = dict(step=self.link.step if self.link else len(self.profiles),
                       logits=logits, kv_only=kv_only, owners=[], peers=[])
            self.profiles.append(rec)
        t = start(rec)
        token_ids, positions, caches = [], [], []
        rows = {} if rank == 1 else {1: [], 14: []}
        for seq, chunk in zip(sequences, chunks):
            seq.failed = True
            if verify and len(chunk)>1:
                seq.cache.begin_verify()
            for token in chunk:
                positions.append(len(seq.tokens))
                caches.append(seq.cache)
                token_ids.append(token)
                seq.tokens.append(token)
                for layer, indices in rows.items():
                    indices.extend(engram_ids(self.store.ngram, layer, seq.tokens))
        dev = self.device
        batch = len(token_ids)
        if rec is not None:
            rec['batch'] = batch
        selections = [(None, None, None)] * batch if batch > len(sequences) else None
        if rank == 1:
            for layer in range(20):
                self.link.serve(self.experts, layer, batch, rec)
            h, pre = self.link.recv_state(batch)
        else:
            h = np.empty((batch, 4, 5120), np.float32)
            for dest, token in zip(h, token_ids):
                dest[:] = dev.weight('token_embd.weight', token)
            table = np.empty((batch, 24*256), np.float32)
            pre = np.zeros((batch, 4), np.float32)
            pre[:, 0] = 1
            mark(rec, 'embedding', t)
        for layer in range(20 if rank == 1 else 0, 20 if rank == 0 or kv_only else 40):
            timing = None
            if rec is not None:
                timing = dict(layer=layer)
                rec['owners'].append(timing)
            t = start(timing)
            prefix = f'blk.{layer}.'
            if layer in rows:
                h = engram(dev, layer, table, h)
            t = mark(timing, 'engram', t)
            x = rms((pre[:,None,:] @ h)[:,0], dev.weight(prefix+'attn_norm.weight'))
            # The gates come from h before the residual changes it. x used those of the layer before.
            att_pre, post, comb = mixes(dev, prefix+'hc_attn_', h)
            t = mark(timing, 'attn_pre', t)
            y = attend_batch(dev, layer, x, caches, positions, selections, timing)
            t = mark(timing, 'attn', t)
            h = comb.swapaxes(1, 2) @ h + post[:, :, None] * y[:, None, :]
            inputs = rms((att_pre[:,None,:] @ h)[:,0], dev.weight(prefix+'ffn_norm.weight'))
            t = mark(timing, 'ffn_pre', t)
            values, ids = self.experts(layer, inputs, timing)
            t = mark(timing, 'ep', t)
            pre, post, comb = mixes(dev, prefix+'hc_ffn_', h)
            t = mark(timing, 'hc_ffn', t)
            if layer + 1 in rows:       # one buffer for both n-gram layers
                for dest, index in zip(table.reshape(-1, 256), rows[layer+1], strict=True):
                    dest[:] = self.engram_row(index)
                t = mark(timing, 'v41_engram_gather', t)
            h = comb.swapaxes(1, 2) @ h + post[:, :, None] * values[:, None, :]
            if not np.isfinite(h).all():
                raise FloatingPointError(f"nonfinite residual in layer {layer}")
            if trace:
                trace(layer, ids, h)
            mark(timing, 'residual', t)
        result = None
        if rank == 0:
            self.link.send_state(h, pre)
            if not kv_only:
                for layer in range(20, 40):
                    self.link.serve(self.experts, layer, batch, rec)
        elif kv_only:
            # All decoder global KV is a projection of L20's attention input.
            # Keep the last 2560 inputs on the ordinary path to rebuild all SWAs.
            scale = dev.weight("blk.20.attn_norm.weight")
            for i, cache in enumerate(caches):
                x = rms(pre[i] @ h[i], scale)
                cache.compress(dev, 20, x, positions[i])
        elif logits:
            t = start(rec)
            x = np.einsum('bh,bhd->bd', pre, h)
            x = rms(x, dev.weight('output_norm.weight'))
            result = dev.linear('output.weight', x)
            if not np.isfinite(result).all():
                raise FloatingPointError("nonfinite logits")
            mark(rec, 'head', t)
        for seq in sequences:
            seq.failed = False
        if self.link:
            self.link.step += 1
        return result
