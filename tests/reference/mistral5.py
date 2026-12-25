"""Mistral 5 Nano and Flash (NemoChonk) in PyTorch on the CPU: what the cards must compute. To be read, not to be fast.

Written from the release for vLLM (models/mistral/mistral_large5/nvidia; Apache-2.0, Copyright contributors to the vLLM project),
which computes with kernels of the GPU, and compared line by line with nemochonk.cpp and conversion/nemochonk.py of llama.cpp
(MIT, a1798ca), which has plain operations. Both say the same, but for what they round:

- The release computes with weights and inputs in MXFP8, where a matrix has a qscale_weight, and stores K and V of the sparse
  attention, and Q and K of its index, in FP8. llama.cpp takes the BF16 weights as they are and keeps BF16 or FP16.
- In the release the updates of a head stand together, [heads, updates, width]. llama.cpp reorders them when it converts.

rounded=True computes as the release does, BF16 between two operations. rounded=False has no rounding but that of the weights:
the distance between the two is what the rounding of the release itself is worth.

Rows of several sequences go through a layer together, so that the experts of a layer are read once.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import torch
from torch.nn.functional import softplus

FP8 = torch.float8_e4m3fn


@dataclass(frozen=True)
class Block:
    """One mixer and what follows it. The numbers are those of the release, which counts mixers and feed-forwards alike."""
    mixer: str                      # M: linear attention. *: sparse attention
    ffn: str                        # E: experts. -: dense. '': none
    at: str                         # prefix of the mixer's tensors, and of the experts'
    dense: str                      # prefix of the dense feed-forward's


class Config:
    def __init__(self, params):
        p, moe, dsa, gdp, residual = params, params['moe'], params['dsa'], params['gdp'], params['residual']['wide_residual']
        fixed = dict(p, **{f'moe.{k}': v for k, v in moe.items()}, **{f'dsa.{k}': v for k, v in dsa.items()},
                     **{f'gdp.{k}': v for k, v in gdp.items()}, **{f'mtp.{k}': v for k, v in p['mtp'].items()})
        for name, value in {'n_kv_heads': 1, 'nope': 'nope', 'ffn_type': 'squared_relu', 'softmax_tanh_gating': None, 'tied_embeddings': False,
                            'ssmax_scaling': False, 'moe.renorm_strategy': 'NORMALIZED_SIGMOID', 'moe.num_shared_experts': 1,
                            'moe.expert_latent_rms_norm': True, 'moe.shortcut_moe_pos1': True, 'moe.use_load_balancing_bias': True,
                            'dsa.rope_head_dim': 0, 'dsa.ssmax_scaling': False, 'gdp.output_gate': 'mamba2', 'mtp.n_layers': 1,
                            'mtp.is_moe': True, 'mtp.norm_strategy': 'megatron', 'mtp.target_activation_layers': '-1'}.items():
            if fixed[name] != value:
                raise ValueError(f'{name} is {fixed[name]}, not {value}')
        self.dim, self.vocab, self.eps, self.clamp = p['dim'], p['vocab_size'], p['norm_eps'], p['squared_relu_tanh_clamp_scale']
        self.heads, self.head = p['n_heads'], p['head_dim']
        self.index_heads, self.index_dim, self.top, self.index_eps = dsa['n_heads'], dsa['head_dim'], dsa['topk'], dsa['norm_eps']
        self.kv_in_fp8, self.draft_kv_in_fp8 = dsa['fp8_kv_cache'], p['mtp']['dsa']['fp8_kv_cache']
        self.delta_heads, self.key, self.value, self.updates = gdp['n_qk_heads'], gdp['qk_head_dim'], gdp['v_head_dim'], gdp['num_householder']
        self.conv, self.floor = gdp['conv_kernel_size'], gdp['decay']['lower_bound']
        self.dense, self.inner, self.latent = p['hidden_dim'], moe['expert_hidden_dim'], moe['expert_latent_dim']
        self.experts, self.used, self.scale = moe['num_experts'], moe['num_experts_per_tok'], moe['routed_scale']
        self.bias_on_logits = {'logit': True, 'score': False}[moe['router_bias_space']]
        self.streams, self.forget = residual['num_residuals'], residual['retention']['max_forget']
        self.draft_shortcut, self.depth = bool(p['mtp'].get('shortcut_moe')), p['mtp']['depth']
        pattern = p['hybrid_layer_pattern']
        found = list(re.finditer(r'[M*][-E]?', pattern))
        if ''.join(m[0] for m in found) != pattern or gdp['n_v_heads'] != self.delta_heads:
            raise ValueError(f'the pattern {pattern}')
        self.blocks = [Block(m[0][0], m[0][1:], f'layers.{m.start()}.', f'layers.{m.start()+1}.') for m in found]


# ---- weights ---------------------------------------------------------------------------------------------------------
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
PAIRS = torch.view_as_complex(torch.stack((E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]), -1))   # looked up at once


def mxfp4(codes, scales):
    """[outputs, inputs/2] in bytes, the even input in the low bits, and an exponent for 32 inputs of an output -> FP32."""
    values = torch.view_as_real(PAIRS[codes.int()]).reshape(*scales.shape, 32)
    return (values*torch.exp2(scales.float()-127)[..., None]).flatten(-2)


class Release:
    """The tensors of a release, read when they are needed. release('norm.weight'): FP32, [outputs, inputs] for a matrix."""
    def __init__(self, folder):
        from safetensors import safe_open
        self.folder = Path(folder)
        self.config = Config(json.loads((self.folder/'params.json').read_text()))
        files = {path.name: safe_open(path, 'pt') for path in sorted(self.folder.glob('*.safetensors'))}
        self.where = {name: f for f in files.values() for name in f.keys()}

    def __contains__(self, name):
        return name in self.where

    def raw(self, name):
        return self.where[name].get_tensor(name)

    def __call__(self, name):
        return self.raw(name).float()

    def expert(self, at, i):
        """w1 [inner, latent] and w2 [latent, inner] of expert i of the block with the prefix `at`."""
        return [mxfp4(self.raw(f'{at}experts.{i}.{w}.weight'), self.raw(f'{at}experts.{i}.{w}.weight_scale')) for w in ('w1', 'w2')]


# ---- numbers ---------------------------------------------------------------------------------------------------------
def bf16(x):
    return x.bfloat16().float()


def fp8(x, group):
    """The last dimension in groups that share a power of two, the smallest with which the largest value fits in FP8 (448)."""
    y = x.unflatten(-1, (-1, group))
    scale = torch.exp2(torch.ceil(torch.log2(y.abs().amax(-1, keepdim=True).clamp_min(1e-10)/448)))
    return ((y/scale).clamp(-448, 448).to(FP8).float()*scale).flatten(-2)


def unit(x):
    return x/torch.sqrt(x.square().sum(-1, keepdim=True)+1e-6)


# ---- what a sequence keeps -------------------------------------------------------------------------------------------
class Delta:
    """Of a linear attention: the inputs of the convolution for the last rows, and the state [heads, value, key]."""
    def __init__(self, c):
        self.last = torch.zeros(c.conv-1, c.delta_heads*(c.key+c.updates*(c.key+c.value)))
        self.s = torch.zeros(c.delta_heads, c.value, c.key)


class Past:
    """Of a sparse attention: key, value and index key of every row."""
    def __init__(self, c):
        self.k, self.v, self.index = torch.zeros(0, c.head), torch.zeros(0, c.head), torch.zeros(0, c.index_dim)

    def cut(self, n):
        self.k, self.v, self.index = self.k[:n], self.v[:n], self.index[:n]


class Sequence:
    def __init__(self, c):
        self.blocks = [Delta(c) if b.mixer == 'M' else Past(c) for b in c.blocks]
        self.draft = Past(c)


# ---- the model -------------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, weights, config=None, rounded=True, note=lambda name, value: None):
        """weights: as Release. note(name, value) is told what goes into and comes out of the parts."""
        self.w, self.c, self.rounded, self.note = weights, config or weights.config, rounded, note
        self.keep = bf16 if rounded else (lambda x: x)

    def matrix(self, name):
        """The weight, and whether its input is in MXFP8 as well."""
        w, scales = self.w(name+'.weight'), name+'.qscale_weight'
        if not (self.rounded and scales in self.w):
            return w, False
        s = self.w(scales).repeat_interleave(32, 1)
        return (w/s).clamp(-448, 448).to(FP8).float()*s, True

    def linear(self, name, x):
        w, coarse = self.matrix(name)
        return self.keep((fp8(x, 32) if coarse else x) @ w.T)

    def rms(self, name, x):
        x = self.keep(x)
        return self.keep(x*torch.rsqrt(x.square().mean(-1, keepdim=True)+self.c.eps)*self.w(name+'.weight'))

    def layer_norm(self, name, x):
        x = x-x.mean(-1, keepdim=True)
        x = x*torch.rsqrt(x.square().mean(-1, keepdim=True)+self.c.index_eps)
        return self.keep(x*self.w(name+'.weight')+self.w(name+'.bias'))

    def relu2(self, x):
        return self.keep(torch.relu(self.c.clamp*torch.tanh(x/self.c.clamp)).square())

    # ---- three residual streams: [streams, rows, dim]
    def read(self, streams, logit, norm):
        share = self.keep(torch.sigmoid(self.w(logit)))
        return self.rms(norm, torch.einsum('s,srd->rd', share, streams))

    def write(self, streams, at, update):
        put = 2*torch.sigmoid(self.w(at+'writer.write_logit'))
        stay = 1-self.c.forget*torch.sigmoid(-self.w(at+'writer.discount.retention_logit'))
        return self.keep(streams*stay[:, None, None]+update*put[:, None, None])

    # ---- linear attention (Gated DeltaProduct)
    def delta(self, at, x, cuts, states):
        """x [rows, dim]. cuts: the rows of each sequence as a slice, states: its Delta, which moves on."""
        c, h = self.c, self.c.delta_heads
        raw = torch.cat([self.linear(at+n, x) for n in ('wq', 'wk', 'wv')], -1)
        kernel = torch.cat([self.w(f'{at}{n}_conv1d.weight') for n in 'qkv'])                  # [channels, 4]
        gate = torch.nn.functional.silu(self.linear(at+'wo_gate', x))
        forget = -torch.exp(self.w(at+'decay.A_log'))*softplus(self.linear(at+'w_decay', x)+self.w(at+'decay.dt_bias'))
        if c.floor is not None:
            forget = forget.clamp_min(c.floor)
        stay = torch.exp(forget)                                                                # [rows, heads]
        beta = torch.sigmoid(self.linear(at+'w_beta', x)).view(-1, h, c.updates)
        out = torch.empty(len(x), h, c.value)
        for rows, state in zip(cuts, states):
            past = torch.cat([state.last, raw[rows]])
            state.last = past[len(past)-c.conv+1:].clone()
            mixed = sum(past[i:len(past)-c.conv+1+i]*kernel[:, i] for i in range(c.conv))       # the newest with the last weight
            q, k, v = self.keep(torch.nn.functional.silu(mixed)).split([h*c.key, h*c.updates*c.key, h*c.updates*c.value], -1)
            q, k, v = unit(q.view(-1, h, c.key)), unit(k.view(-1, h, c.updates, c.key)), v.view(-1, h, c.updates, c.value)
            s = state.s
            for i, row in enumerate(range(rows.start, rows.stop)):
                s = s*stay[row, :, None, None]
                for u in range(c.updates):
                    off = (v[i, :, u]-torch.einsum('hvk,hk->hv', s, k[i, :, u]))*beta[row, :, u, None]
                    s = s+off[..., None]*k[i, :, u, None]
                out[row] = torch.einsum('hvk,hk->hv', s, q[i])/math.sqrt(c.key)
            state.s = s
        out = self.keep(out)*gate.view(-1, h, c.value)
        out = out*torch.rsqrt(out.square().mean(-1, keepdim=True)+c.eps)
        return self.linear(at+'wo', self.keep(out.flatten(1)*self.w(at+'o_norm.weight')))

    # ---- sparse attention: one key and one value, for the `top` rows that the index picks
    def index(self, at, x, cuts, pasts):
        """What the index makes of the rows: queries [rows, heads, dim] and the weight of each head. Its keys go to the pasts."""
        c, k = self.c, self.layer_norm(at+'k_norm', self.linear(at+'wk', x))
        q = self.linear(at+'wq_b', self.layer_norm(at+'q_input_norm', x)).view(-1, c.index_heads, c.index_dim)
        if self.rounded:
            q, k = fp8(q, c.index_dim), fp8(k, c.index_dim)
        for rows, past in zip(cuts, pasts):
            past.index = torch.cat([past.index, k[rows]])
        return q, self.linear(at+'weights_proj', x)/math.sqrt(c.index_heads*c.index_dim)

    def attend(self, at, x, cuts, pasts, coarse, wanted=None):
        """wanted: a list for the rows that were picked, for those that see more than `top`."""
        c = self.c
        q = self.linear(at+'wq', x).view(-1, c.heads, c.head)
        k, v = self.linear(at+'wk', x), self.linear(at+'wv', x)
        if coarse and self.rounded:
            k, v = fp8(k, 128), fp8(v, 128)
        iq, share = self.index(at+'indexer.', x, cuts, pasts)
        out = torch.empty(len(x), c.heads, c.head)
        for rows, past in zip(cuts, pasts):
            first = len(past.k)
            past.k, past.v = torch.cat([past.k, k[rows]]), torch.cat([past.v, v[rows]])
            for i, row in enumerate(range(rows.start, rows.stop)):
                seen, keys, values = first+i+1, past.k[:first+i+1], past.v[:first+i+1]
                if seen > c.top:
                    score = share[row] @ torch.relu(iq[row] @ past.index[:seen].T)
                    best = score.argsort(descending=True, stable=True)[:c.top].sort().values    # of equal ones the older
                    if wanted is not None:
                        wanted.append((row, best, score))
                    keys, values = keys[best], values[best]
                out[row] = torch.softmax(q[row] @ keys.T/math.sqrt(c.head), -1) @ values
        return self.linear(at+'wo', self.keep(out).flatten(1))

    # ---- feed-forwards
    def feed(self, at, x):
        return self.linear(at+'w2', self.relu2(self.linear(at+'w1', x)))

    def route(self, at, z):
        """The experts of each row, and how much each counts."""
        c, logits = self.c, z @ self.w(at+'gate.weight').T
        score, bias = torch.sigmoid(logits), self.w(at+'router_biases')
        ids = torch.topk(logits+bias if c.bias_on_logits else score+bias, c.used).indices
        share = score.gather(1, ids)
        return ids, share/share.sum(-1, keepdim=True)*c.scale

    def experts(self, at, latent, ids, share):
        """The sum of the experts of each row, [rows, latent]."""
        out, x = torch.zeros_like(latent), fp8(latent, 32) if self.rounded else latent
        for e in ids.unique().tolist():
            rows, place = torch.nonzero(ids == e, as_tuple=True)
            w1, w2 = self.w.expert(at, e)
            y = self.relu2(self.keep(x[rows] @ w1.T))
            y = self.keep((fp8(y, 32) if self.rounded else y) @ w2.T)
            out[rows] += y*share[rows, place, None]
        return self.keep(out)

    def routed(self, at, z):
        ids, share = self.route(at, z)
        latent = self.linear(at+'routed_expert_down_proj', z)
        y = self.experts(at, latent, ids, share)
        self.note(at+'route', (ids, share)), self.note(at+'latent', latent), self.note(at+'experts', y)
        return self.linear(at+'routed_expert_up_proj', self.rms(at+'routed_expert_norm', y))

    # ---- the trunk
    def block(self, i, streams, cuts, states):
        b, note = self.c.blocks[i], self.note
        x = self.read(streams, b.at+'attention_connection.reader.read_logit', b.at+'attention_norm')
        z = self.read(streams, b.at+'shortcut_moe_reader.read_logit', b.at+'shortcut_moe_pre_norm') if b.ffn == 'E' else None
        y = self.delta(b.at+'attention.', x, cuts, states) if b.mixer == 'M' else \
            self.attend(b.at+'attention.', x, cuts, states, self.c.kv_in_fp8)
        note(b.at+'x', x), note(b.at+'mixer', y)
        streams = self.write(streams, b.at+'attention_connection.', y)
        if not b.ffn:
            return streams
        at = b.at if b.ffn == 'E' else b.dense
        x = self.read(streams, at+'ffn_connection.reader.read_logit', at+'ffn_norm')
        if b.ffn == 'E':
            routed, shared = self.routed(at, z), self.feed(at+'shared_experts.', x)
            note(at+'z', z), note(at+'routed', routed), note(at+'shared', shared)
            y = routed+shared
        else:
            y = self.feed(at+'ffn.ffn.', x)
        note(at+'y', x), note(at+'ffn', y)
        return self.write(streams, at+'ffn_connection.', y)

    def embed(self, ids):
        return self.w('tok_embeddings.weight')[ids]

    def __call__(self, sequences, chunks):
        """Feed chunks[i], token IDs, to sequences[i]. The rows after the last norm, those of all chunks one after the other."""
        ends = torch.tensor([len(chunk) for chunk in chunks]).cumsum(0).tolist()
        cuts = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)]
        streams = self.embed(torch.cat([torch.as_tensor(chunk) for chunk in chunks])).expand(self.c.streams, -1, -1)
        for i in range(len(self.c.blocks)):
            streams = self.block(i, streams, cuts, [s.blocks[i] for s in sequences])
            self.note(f'streams.{i}', streams)
        return self.read(streams, 'wide_residual_readout.read_logit', 'norm')

    def logits(self, x):
        return x @ self.w('output.weight').T

    # ---- the draft block (MTP)
    def draft(self, sequences, chunks, x):
        """For rows x of the trunk, or of this block itself, and the tokens that follow them: rows whose logits propose the token
        after those. It has a KV of its own, one row behind the trunk's."""
        at, c, note = 'mtp_layers.0.', self.c, self.note
        ends = torch.tensor([len(chunk) for chunk in chunks]).cumsum(0).tolist()
        cuts = [slice(end-len(chunk), end) for end, chunk in zip(ends, chunks)]
        e = self.embed(torch.cat([torch.as_tensor(chunk) for chunk in chunks]))
        first = self.linear('mtp_linear', torch.cat([self.rms('mtp_norm_e', e), self.rms('mtp_norm_h', x)], -1))
        x = self.rms(at+'attention_norm', first)
        y = self.attend(at+'attention.', x, cuts, [s.draft for s in sequences], c.draft_kv_in_fp8)
        note(at+'first', first), note(at+'x', x), note(at+'mixer', y)
        second = self.keep(first+y)
        y = self.rms(at+'ffn_norm', second)
        z = self.rms(at+'shortcut_moe_pre_norm', first) if c.draft_shortcut else y
        routed, shared = self.routed(at, z), self.feed(at+'shared_experts.', y)
        note(at+'z', z), note(at+'routed', routed), note(at+'y', y), note(at+'shared', shared)
        return self.rms('mtp_norm', second+routed+shared)


# ---- a small release with random weights, for tests ------------------------------------------------------------------
def toy_params(params, **changes):
    """The params.json of a release made small. changes: 'moe.num_experts' and the like."""
    p = json.loads(json.dumps(params))
    small = {'dim': 512, 'hidden_dim': 1024, 'n_heads': 4, 'vocab_size': 1024, 'hybrid_layer_pattern': 'M-MM*EMEM*EM-', 'dsa.topk': 64,
             'mtp.dsa.topk': 64, 'moe.num_experts': 32, 'moe.expert_hidden_dim': 256, 'moe.expert_latent_dim': 128,
             'gdp.n_qk_heads': 4, 'gdp.n_v_heads': 4}
    for name, value in {**small, **changes}.items():
        *path, last = name.split('.')
        part = p
        for key in path:
            part = part[key]
        if last not in part:
            raise KeyError(name)
        part[last] = value
    p['n_layers'] = len(p['hybrid_layer_pattern'])
    return p


def write_toy(folder, params, seed=0):
    """Random tensors with the names, shapes and types of a release, params.json beside them."""
    from safetensors.torch import save_file
    g, c, out = torch.Generator().manual_seed(seed), Config(params), {}

    def normal(*shape, size=1., middle=0.):
        return middle+size*torch.randn(shape, generator=g)

    def plain(name, x):
        out[name] = x.bfloat16()

    def matrix(name, outputs, inputs, gain=1., coarse=False):
        w = normal(outputs, inputs, size=gain/math.sqrt(inputs))
        plain(name+'.weight', w)
        if coarse and 'quantization' in params:         # a scale for 32 inputs, as fp8() has it
            out[name+'.qscale_weight'] = torch.exp2(torch.ceil(torch.log2(w.bfloat16().float().unflatten(1, (-1, 32)).abs().amax(-1)/448)))

    def norm(name, n, bias=False):
        plain(name+'.weight', normal(n, size=.1, middle=1))
        if bias:
            plain(name+'.bias', normal(n, size=.1))

    def experts(at, outputs, inputs):
        out[at+'.weight'] = torch.randint(0, 256, (outputs, inputs//2), generator=g, dtype=torch.uint8)
        out[at+'.weight_scale'] = torch.randint(126, 129, (outputs, inputs//32), generator=g, dtype=torch.uint8)-round(math.log2(2.6*math.sqrt(inputs)))

    def attention(at):
        matrix(at+'wq', c.heads*c.head, c.dim, 1, True), matrix(at+'wk', c.head, c.dim, 1, True), matrix(at+'wv', c.head, c.dim, 1, True)
        matrix(at+'wo', c.dim, c.heads*c.head, 1, True)
        at += 'indexer.'
        norm(at+'q_input_norm', c.dim, True), norm(at+'k_norm', c.index_dim, True), matrix(at+'wq_b', c.index_heads*c.index_dim, c.dim, 1, True)
        matrix(at+'wk', c.index_dim, c.dim), matrix(at+'weights_proj', c.index_heads, c.dim)

    def feed(at, inner):
        matrix(at+'w1', inner, c.dim, 1.5, True), matrix(at+'w2', c.dim, inner, 1, True)

    def moe(at):
        matrix(at+'gate', c.experts, c.dim), matrix(at+'routed_expert_down_proj', c.latent, c.dim), matrix(at+'routed_expert_up_proj', c.dim, c.latent)
        norm(at+'routed_expert_norm', c.latent)
        out[at+'router_biases'] = normal(c.experts, size=.05)
        for i in range(c.experts):
            experts(f'{at}experts.{i}.w1', c.inner, c.latent), experts(f'{at}experts.{i}.w2', c.latent, c.inner)
        feed(at+'shared_experts.', c.inner)

    def connection(at):
        plain(at+'reader.read_logit', normal(c.streams)), plain(at+'writer.write_logit', normal(c.streams, middle=-1))
        plain(at+'writer.discount.retention_logit', normal(c.streams, middle=2))

    plain('tok_embeddings.weight', normal(c.vocab, c.dim)), plain('output.weight', normal(c.vocab, c.dim, size=4/math.sqrt(c.dim)))
    norm('norm', c.dim), plain('wide_residual_readout.read_logit', normal(c.streams))
    for b in c.blocks:
        at = b.at+'attention.'
        norm(b.at+'attention_norm', c.dim), connection(b.at+'attention_connection.')
        if b.mixer == '*':
            attention(at)
        else:
            q, k, v = c.delta_heads*c.key, c.delta_heads*c.updates*c.key, c.delta_heads*c.value*c.updates
            for name, n in (('q', q), ('k', k), ('v', v)):
                matrix(f'{at}w{name}', n, c.dim, 2), plain(f'{at}{name}_conv1d.weight', normal(n, c.conv, size=.5))
            matrix(at+'wo_gate', c.delta_heads*c.value, c.dim, 2), matrix(at+'wo', c.dim, c.delta_heads*c.value), norm(at+'o_norm', c.delta_heads*c.value)
            matrix(at+'w_decay', c.delta_heads, c.dim), matrix(at+'w_beta', c.delta_heads*c.updates, c.dim)
            plain(at+'decay.A_log', normal(c.delta_heads)), plain(at+'decay.dt_bias', normal(c.delta_heads, middle=-4))
        if b.ffn:
            f = b.at if b.ffn == 'E' else b.dense
            norm(f+'ffn_norm', c.dim), connection(f+'ffn_connection.')
            if b.ffn == 'E':
                moe(f), norm(f+'shortcut_moe_pre_norm', c.dim), plain(f+'shortcut_moe_reader.read_logit', normal(c.streams))
            else:
                feed(f+'ffn.ffn.', c.dense)
    matrix('mtp_linear', c.dim, 2*c.dim, 1, True)
    at = 'mtp_layers.0.'
    for name in ('mtp_norm', 'mtp_norm_e', 'mtp_norm_h', at+'attention_norm', at+'ffn_norm', *([at+'shortcut_moe_pre_norm'] if c.draft_shortcut else [])):
        norm(name, c.dim)
    attention(at+'attention.'), moe(at)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(out, folder/'consolidated.safetensors')
    (folder/'params.json').write_text(json.dumps(params))
