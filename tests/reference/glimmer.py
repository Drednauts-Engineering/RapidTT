"""The text part of Muse Glimmer 1.5 in PyTorch on the CPU: what the cards must compute. To be read, not to be fast.

Written from modeling_muse_glimmer.py of transformers (Apache-2.0, Copyright 2026 the HuggingFace Team); tests/test_glimmer_reference.py
compares the two. Everything is computed in FP32. The weights of the release are BF16.

Rows of several sequences go through a layer together, so that its weights are read once. They are dropped after it.
"""
import json
import math
from pathlib import Path

import torch
from torch.nn.functional import silu

BLOCK = 512                         # rows whose scores are held at once
PART = 1 << 14                      # tokens whose rows of the head are held at once
AT = 'model.language_model.'


class Config:
    """The numbers of a config.json."""
    def __init__(self, params):
        t = params['text_config']
        self.dim, self.inner, self.vocab = t['hidden_size'], t['intermediate_size'], t['vocab_size']
        self.heads, self.kv_heads, self.head = t['num_attention_heads'], t['num_key_value_heads'], t['head_dim']
        self.eps, self.post_eps, self.q_scale = t['rms_norm_eps'], t['post_norm_eps'], t['qk_scale_factor']
        self.gain, self.cap = t['output_multiplier'], t['final_logit_softcapping']
        self.layers, self.theta = t['num_hidden_layers'], t['rope_parameters']['rope_theta']
        # Of each layer: how many positions a row sees, its own included, and whether queries and keys are rotated.
        sees = {'sliding_attention': t['sliding_window'], 'full_attention': t['max_position_embeddings']}
        self.sees = [sees[kind] for kind in t['layer_types']]
        self.rotary = [theta != 0 for theta in t['layer_rope_theta']]
        for name, value in {'attention_bias': False, 'hidden_activation': 'silu', 'tie_word_embeddings': False}.items():
            if t[name] != value:
                raise ValueError(f'{name} is {t[name]}, not {value}')
        if t['rope_parameters']['rope_type'] != 'default' or not set(t['layer_rope_theta']) <= {0, self.theta}:
            raise ValueError('the rotary embedding')


class Release:
    """The tensors of a release, read when they are needed. release('lm_head.weight'): FP32, [outputs, inputs] for a matrix."""
    def __init__(self, folder, config=Config):
        from safetensors import safe_open
        self.folder = Path(folder)
        self.config = config(json.loads((self.folder/'config.json').read_text()))
        files = [safe_open(path, 'pt') for path in sorted(self.folder.glob('*.safetensors'))]
        self.where = {name: f for f in files for name in f.keys()}

    def raw(self, name):
        return self.where[name].get_tensor(name)

    def __call__(self, name):
        return self.raw(name).float()


class Past:
    """Of a sequence in a layer: key and value of every row, [rows, KV heads, head]. The keys are normalized and rotated."""
    def __init__(self, c):
        self.k = self.v = torch.zeros(0, c.kv_heads, c.head)


class Sequence:
    def __init__(self, c):
        self.layers = [Past(c) for _ in range(c.layers)]

    def cut(self, n):
        """Only the first n rows stay, as when the drafts after them are rejected."""
        for past in self.layers:
            past.k, past.v = past.k[:n], past.v[:n]


def rms(x, eps):
    return x*torch.rsqrt(x.square().mean(-1, keepdim=True)+eps)


def rotate(x, first, theta):
    """x [rows, heads, head] of the positions from `first` on. Number i of a head turns with number i+head/2."""
    half = x.shape[-1]//2
    angle = torch.arange(first, first+len(x)).float()[:, None, None]*(1/theta**(torch.arange(half).float()/half))
    a, b = x.split(half, -1)
    return torch.cat([a*angle.cos()-b*angle.sin(), b*angle.cos()+a*angle.sin()], -1)


def look(q, k, v, hidden):
    """What the queries [rows, heads, head] take from the values. k, v: [positions, KV heads, head], for so many heads together.
    hidden [rows, positions]: what a row does not see."""
    score = torch.einsum('rgqh,pgh->gqrp', q.unflatten(1, (k.shape[1], -1)), k)/math.sqrt(q.shape[-1])
    return torch.einsum('gqrp,pgh->rgqh', torch.softmax(score.masked_fill(hidden, -math.inf), -1), v).flatten(1, 2)


class Model:
    def __init__(self, weights, note=lambda layer, name, value: None):
        """weights: as Release. note(layer, name, value) is told of every layer, for all rows: x, what goes into it; q and k,
        normalized (q scaled as well) and rotated; v; gate, before the sigmoid; mixed and ffn, what the attention and the
        feed-forward give, before the norm that follows."""
        self.w, self.c, self.note = weights, weights.config, note

    def linear(self, name, x):
        return x @ self.w(name+'.weight').T

    def norm(self, name, x, eps):
        return rms(x, eps)*(1+self.w(name+'.weight'))

    def read(self, q, past, sees):
        """What the last rows of a sequence, whose queries are q, take from it. A row sees `sees` positions, the last its own."""
        out, end = torch.empty_like(q), len(past.k)
        for first in range(end-len(q), end, BLOCK):
            rows = torch.arange(first, min(first+BLOCK, end))
            seen = torch.arange(max(0, first-sees+1), len(rows)+first)
            behind = rows[:, None]-seen
            out[rows-end] = look(q[rows-end], past.k[seen], past.v[seen], (behind < 0) | (behind >= sees))
        return out

    def attend(self, i, x, cuts, pasts):
        """cuts: the rows of each sequence as a slice, pasts: its keys and values, which grow."""
        c, at = self.c, f'{AT}layers.{i}.self_attn.'
        q, k, v = (self.linear(f'{at}{name}_proj', x).unflatten(1, (-1, c.head)) for name in 'qkv')
        q, k = c.q_scale*rms(q, c.eps), rms(k, c.eps)
        out = torch.empty_like(q)
        for rows, past in zip(cuts, pasts):
            if c.rotary[i]:
                q[rows], k[rows] = rotate(q[rows], len(past.k), c.theta), rotate(k[rows], len(past.k), c.theta)
            past.k, past.v = torch.cat([past.k, k[rows]]), torch.cat([past.v, v[rows]])
            out[rows] = self.read(q[rows], past, c.sees[i])
        gate = self.linear(at+'gate_proj', x)
        for name, value in (('q', q), ('k', k), ('v', v), ('gate', gate)):
            self.note(i, name, value)
        return self.linear(at+'o_proj', out.flatten(1)*torch.sigmoid(gate))

    def feed(self, at, x):
        return self.linear(at+'down_proj', silu(self.linear(at+'gate_proj', x))*self.linear(at+'up_proj', x))

    def layer(self, i, x, cuts, pasts):
        at, c = f'{AT}layers.{i}.', self.c
        self.note(i, 'x', x)
        mixed = self.attend(i, self.norm(at+'input_layernorm', x, c.eps), cuts, pasts)
        self.note(i, 'mixed', mixed)
        x = x+self.norm(at+'post_attention_layernorm', mixed, c.post_eps)
        ffn = self.feed(at+'mlp.', self.norm(at+'pre_feedforward_layernorm', x, c.eps))
        self.note(i, 'ffn', ffn)
        return x+self.norm(at+'post_feedforward_layernorm', ffn, c.post_eps)

    def __call__(self, sequences, chunks):
        """Feed chunks[i], token IDs, to sequences[i]. The rows after the last norm, those of all chunks one after the other."""
        ends = torch.tensor([len(chunk) for chunk in chunks]).cumsum(0).tolist()
        cuts = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)]
        ids = torch.cat([torch.as_tensor(chunk, dtype=torch.long) for chunk in chunks])
        x = rms(self.w.raw(AT+'embed_tokens.weight')[ids].float(), self.c.eps)
        for i in range(self.c.layers):
            x = self.layer(i, x, cuts, [s.layers[i] for s in sequences])
        return rms(x, self.c.eps)*self.w(AT+'norm.weight')

    def logits(self, x):
        """[rows, vocabulary]. The matrix, 5.4 GB in FP32, is taken in parts."""
        y = torch.cat([x @ part.float().T for part in self.w.raw('lm_head.weight').split(PART)], -1)
        return self.c.cap*torch.tanh(self.c.gain*y/self.c.cap)

    def best(self, x, k):
        """The k likeliest tokens of rows [..., dim], and what the head gives for them: neither scaled nor capped."""
        some = []
        for i, part in enumerate(self.w.raw('lm_head.weight').split(PART)):
            top = (x @ part.float().T).topk(min(k, len(part)))
            some.append((top.values, top.indices+i*PART))
        logits, tokens = (torch.cat(parts, -1) for parts in zip(*some))
        top = logits.topk(k)
        return tokens.gather(-1, top.indices), top.values
