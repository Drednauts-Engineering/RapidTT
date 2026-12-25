"""A calibration pass over the official weights of V4.1, layer by layer. One card does the projections and moments.

The pieces of text are no longer than the number of values the index chooses: Cache.index in the CPU reference takes
all visible compressed rows. Keep those until the next layer which makes them, not a KV cache of all layers. The draft
attends instead to a window of the target and its own five rows. Neither pass uses any already converted weights.
"""
import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41 import reference_attention, reference_experts, reference_model
from rapidtt.v41.reference_attention import rms
from tests.kv_formats import bf16

from .card import free

A, D = MODEL.attention, MODEL.draft
ROWS = 2048                 # of a projection on the card
LENGTH = MODEL.index.keep   # 512, of one piece of text
GRAM_ROWS = 16384


def widen(x):
    return (x.astype('<u4') << 16).view('f') if x.dtype == np.uint16 else x


def narrow(x):
    return (bf16(x).view('<u4') >> 16).astype('<u2')


def rotate(x, positions, compressed, inverse=False):
    """RoPE of all rows of the queries, keys or answers. x: [rows, (heads,) dim]."""
    c, s = reference_attention.all_phases(positions, compressed)
    if inverse:
        s = -s
    if x.ndim == 3:
        c, s = c[:, None], s[:, None]
    a, b = x[..., -2*c.shape[-1]::2], x[..., -2*c.shape[-1]+1::2]
    a[...], b[...] = a*c-b*s, a*s+b*c
    return x


def mix(q, keys, mask, sink):
    """Queries [rows, heads, dimension]. There is one more score per head, of a value of zero."""
    scores = (q.reshape(-1, q.shape[-1]) @ keys.T).reshape(*q.shape[:2], len(keys))
    scores *= np.float32(q.shape[-1]**-.5)
    scores.swapaxes(1, 2)[~mask] = -np.inf
    high = np.maximum(scores.max(-1), sink)
    np.exp(scores-high[..., None], out=scores)
    scores /= (scores.sum(-1)+np.exp(sink-high))[..., None]
    return (scores.reshape(-1, len(keys)) @ keys).reshape(q.shape)


def causal(q, kv, sink, records=None, ratio=1):
    """One independent text. At position i, the last record that is visible ends at i or before it."""
    out = np.empty_like(q)
    for start in range(0, len(q), 64):
        stop = min(len(q), start+64)
        first = max(0, start+1-A.window)
        keys = kv[first:stop]
        p = np.arange(start, stop)[:, None]
        lag = p-np.arange(first, stop)
        mask = (lag >= 0) & (lag < A.window)
        if records is not None:
            count = stop//ratio
            keys = np.concatenate([keys, records[:count]])
            mask = np.concatenate([mask, np.arange(count) < (p+1)//ratio], 1)
        out[start:stop] = mix(q[start:stop], keys, mask, sink)
    return out


def chunks(sizes):
    """Slices of the texts, and of each text in that slice. Pieces never cross the boundary between two batches."""
    start, used, batch = 0, 0, []
    for n in sizes:
        if not 0 < n <= LENGTH:
            raise ValueError(f'a text for calibration has {n} rows, expected 1..{LENGTH}')
        if used+n > ROWS:
            yield slice(start, start+used), batch
            start, used, batch = start+used, 0, []
        batch.append(slice(used, used+n))
        used += n
    if batch:
        yield slice(start, start+used), batch


def gram(card, x):
    if len(x) % 32:
        x = np.pad(x, ((0, -len(x) % 32), (0, 0)))
    return card.gram(x).astype('f')


def expert(card, x, share, gate, up, down):
    """Rows routed to one expert. Unrounded weights from the release, not the LDLQ result."""
    g, u, d = (card.put(w.T, bf16=True) for w in (gate, up, down))
    y = np.empty_like(x)
    for start in range(0, len(x), ROWS):
        r = slice(start, start+ROWS)
        h = reference_experts.swiglu(card.linear(x[r], g), card.linear(x[r], u), share[r])
        y[r] = card.linear(h, d)
    free(g, u, d)
    return y


class Block:
    """Shared by the target and DSpark. read(name) returns the matrix or vector of this layer, in the names of model.py."""
    def __init__(self, card, read, draft=False):
        self.card, self.read, self.draft = card, read, draft
        self.matrices, self.grams = {}, {}
        self.count = ROWS

    def close(self):
        free(*self.matrices.values())
        self.matrices.clear()

    def weight(self, name):
        return self.read(name)

    def linear(self, name, x, group=None):
        if name.endswith('_fn.weight'):              # 24 outputs of mHC, in FP32
            return x @ self.read(name).T
        key = name, group
        if key not in self.matrices:
            w = self.read(name)
            if group is not None:
                w = np.split(w, A.out_groups)[group]
            self.matrices[key] = self.card.put(w.T, bf16=True)
        return self.card.linear(x, self.matrices[key])

    def see(self, name, x):
        if self.count:
            h = gram(self.card, x[:self.count])
            if name in self.grams:
                self.grams[name] += h
            else:
                self.grams[name] = h

    def project(self, x, positions, compressed):
        if self.draft:
            self.see('qkva', x)
        qa = self.linear('attn_q_a.weight', x)
        self.see('qb', qa)               # the scale is folded into the matrix in both converted models
        q = self.linear('attn_q_b.weight', rms(qa, self.read('attn_q_a_norm.weight')))
        kv = rms(self.linear('attn_kv.weight', x), self.read('attn_kv_a_norm.weight'))
        return rotate(q.reshape(len(x), A.heads, A.head_dim), positions, compressed), rotate(kv, positions, compressed)

    def output(self, o, positions, compressed):
        heads = rotate(o, positions, compressed, inverse=True).reshape(len(o), A.out_groups, -1)
        groups = []
        for g in range(A.out_groups):
            x = heads[:, g]
            self.see(f'oa{g}', x)
            groups.append(self.linear('attn_output_a.weight', x, g))
        x = np.concatenate(groups, 1)
        self.see('ob', x)
        return self.linear('attn_output_b.weight', x)

    def shared(self, x):
        self.see('shared_gu' if self.draft else 'gu', x)
        h = reference_experts.swiglu(self.linear('ffn_gate_shexp.weight', x), self.linear('ffn_up_shexp.weight', x))
        self.see('shared_down' if self.draft else 'down', h)
        return self.linear('ffn_down_shexp.weight', h)

    def attend(self, h, pre, positions, attend, compressed=False):
        """The CPU reference's two residual updates. The second one waits for the routed experts."""
        x = rms((pre[:, None] @ h)[:, 0], self.read('attn_norm.weight'))
        qa, kv = self.project(x, positions, compressed)
        o = attend(x, qa, kv, self.read('attn_sinks.weight'))
        y = self.output(o, positions, compressed)
        before, post, comb = reference_model.mixes(self, 'hc_attn_', h)
        h = comb.swapaxes(1, 2) @ h + post[..., None]*y[:, None]
        x = rms((before[:, None] @ h)[:, 0], self.read('ffn_norm.weight'))
        pre, post, comb = reference_model.mixes(self, 'hc_ffn_', h)
        return comb.swapaxes(1, 2) @ h, pre, post, x, self.shared(x)


class Target(Block):
    def __init__(self, card, store, layer):
        self.layer, self.store = layer, store
        prefix = f'blk.{layer}.'
        values = {}

        def read(name):
            if name not in values:
                values[name] = widen(store._whole(name if name.startswith('blk.') else prefix+name))
            return values[name]
        super().__init__(card, read)

    def rows(self, h, pre, tokens, cuts, records):
        lookup = MODEL.layers[self.layer].mixer.lookup
        if self.layer in MODEL.ngram_layers:
            ids = [k for r in cuts for i in range(r.start, r.stop)
                   for k in reference_model.engram_ids(self.store.ngram, self.layer, tokens[max(r.start, i+1-MODEL.ngram.order):i+1])]
            table = self.store.rows_f32(ids).reshape(len(h), -1)
            h = reference_model.engram(self, self.layer, table, h)
        positions = np.concatenate([np.arange(r.stop-r.start) for r in cuts])

        def attend(x, q, kv, sink):
            if lookup and lookup.source == self.layer:
                latent = self.linear('attn_compressor_kv.weight', x)
                if lookup.ratio == 2:
                    gates = self.linear('attn_compressor_gate.weight', x)
            out = np.empty_like(q)
            for r in cuts:
                if not lookup:
                    out[r] = causal(q[r], kv[r], sink)
                    continue
                n = (r.stop-r.start)//lookup.ratio
                saved = records[r.start:r.start+n]
                if self.layer == lookup.source and n:
                    z = latent[r]
                    if lookup.ratio == 2:
                        g = gates[r]
                        p = reference_model.sigmoid(g[:2*n:2]-g[1::2])
                        z = p*z[:2*n:2]+(1-p)*z[1::2]
                    value = rms(z, self.read('attn_compressor_norm.weight'))
                    saved[:] = rotate(value, np.arange(n)*lookup.ratio, True)
                out[r] = causal(q[r], kv[r], sink, saved, lookup.ratio)
            return out
        return self.attend(h, pre, positions, attend, lookup is not None)
