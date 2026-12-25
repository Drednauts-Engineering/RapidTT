"""Qwen4-35B-A3B as a whole in NumPy, made of the parts in tests/qwen4_reference.py: what the cards have to compute.

    weights = Exact(Release(folder))            # the official weights, in FP32 and without any rounding
    weights = Rounded(weights, formats)         # as a set with these formats (rapidtt.spec.precision.Formats) would have them
    weights = Set(folder, table)                # a converted set and the table of the n-grams: the files that the engine reads
    model = Model(weights)
or  spec, weights = toy()                       # a small model with random weights, for tests: write_set(folder, weights, formats)
    model = Model(weights, spec)
    h = model([Sequence(model), ...], [tokens, ...])    # the residual streams behind the last layer, for the rows of all sequences
    logits = model.logits(model.read(h))

The rows of several sequences go through a layer together, and the weights of a layer are in memory only while it computes. A sequence
goes on where its last tokens ended. note(name, value) is told what goes into and comes out of the parts.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from rapidtt.nn import delta as linear
from rapidtt.nn import lookup, moe
from rapidtt.nn.weights import TILE, Weights, Writer
from rapidtt.spec import CONFIG
from rapidtt.spec.model import LinearAttention, load
from rapidtt.spec.ngram import derive
from tests import qwen4_reference as parts
from tools.convert import tiles
from tools.convert.qwen4 import SHARD, Tensors, file_of, write_table
from tools.convert.release import Release, fp32

NAME = 'qwen4-35b-a3b'
THREADS = 6


# ---- weights -----------------------------------------------------------------------------------------------------------
class Exact:
    """The official weights under the names of a set."""
    def __init__(self, release):
        self.tensors = Tensors(release)
        self.shards = []
        while (name := SHARD.format(1, len(self.shards))) in release:
            self.shards.append(release.raw(name))

    def __contains__(self, name):
        return name in self.tensors

    def __call__(self, name):
        return self.tensors(name)

    def expert(self, name, i):
        return self.tensors.expert(name, i)

    def ngrams(self, ids):
        """Rows of the table of the n-grams, those of a token side by side. ids [tokens, n-grams]."""
        each = len(self.shards[0])
        x = np.stack([self.shards[i//each][i % each] for i in ids.ravel().tolist()])
        return (x.astype('<u4') << 16).view('f').reshape(len(ids), -1)


# What a byte of BFP8 and the two numbers in a byte of BFP4 are worth, in units of the exponent of their group.
_BFP8 = (np.where(np.arange(256) & 128, -1, 1)*(np.arange(256) & 127)/64).astype('f')
_BFP4 = (np.where(np.arange(16) & 8, -1, 1)*(np.arange(16) & 7)/4).astype('f')
_BFP4 = np.stack((_BFP4[np.arange(256) & 15], _BFP4[np.arange(256) >> 4]), -1).copy().view(np.complex64)[:, 0]


def unpack(made, format, shape):
    """The numbers of rapidtt.nn.weights.unpack(), faster."""
    down, across = (-(-n//TILE) for n in shape)
    if format in ('bfp4', 'bfp8'):
        x = np.take(_BFP8, made[:, 64:]) if format == 'bfp8' else np.take(_BFP4, made[:, 64:]).view('f')
        x = x.reshape(-1, 64, 16)
        x *= np.exp2(made[:, :64].astype('f')-127)[..., None]
    elif format == 'bf16':
        x = (np.ascontiguousarray(made).view('<u2').astype('<u4') << 16).view('f')
    else:
        x = np.ascontiguousarray(made).view('f')
    x = x.reshape(down, across, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(down*TILE, across*TILE)
    return x[:shape[0], :shape[1]]


class Rounded:
    """Weights that were converted and read back, without a set on the disk."""
    def __init__(self, weights, formats):
        self.w, self.formats = weights, formats

    def __contains__(self, name):
        return name in self.w

    def _round(self, x, format):
        return x if format == 'fp32' else unpack(tiles.pack(x, format), format, x.shape)

    def __call__(self, name):
        return self._round(self.w(name), self.formats.of(name))

    def expert(self, name, i):
        return self._round(self.w.expert(name, i), self.formats.of(name))

    def ngrams(self, ids):
        rows = self.w.ngrams(ids)
        x = np.pad(rows, ((0, -len(rows) % TILE), (0, 0)))
        return self._round(x, 'bfp8')[:len(rows)]


class Set:
    """A converted set. table: the folder with the n-grams, tools/convert/qwen4.py."""
    def __init__(self, folder, table):
        self.w = Weights(folder)
        about = json.loads((Path(table)/'ngrams.json').read_text())
        self.table = np.memmap(Path(table)/'ngrams.bin', 'u1', 'r').reshape(about['rows'], about['width']//16+about['width'])

    def __contains__(self, name):
        return name in self.w.tensors

    def __call__(self, name, first=0, end=None):
        made, (inputs, outputs) = self.w.tiles(name), self.w.shape(name)
        end = inputs if end is None else end
        made = made[first//TILE:-(-end//TILE)]
        return unpack(made.reshape(-1, made.shape[-1]), self.w.format(name), (end-first, outputs))

    def expert(self, name, i):
        n = self.w.shape(name)[0]//(self.w.shape(name.rsplit('experts', 1)[0]+'moe.router')[1]-1)
        return self(name, i*n, (i+1)*n)

    def ngrams(self, ids):
        made = self.table[ids.ravel()]
        groups = made.shape[1]//17
        x = np.take(_BFP8, made[:, groups:]).reshape(len(made), groups, 16)*np.exp2(made[:, :groups].astype('f')-127)[..., None]
        return x.reshape(len(ids), -1)


class Arrays(dict):
    """Weights in memory: {name: FP32}, and the table of the n-grams [rows, width]."""
    table: np.ndarray

    def __call__(self, name):
        return self[name]

    def expert(self, name, i):
        n = len(self[name])//(self[name.rsplit('experts', 1)[0]+'moe.router'].shape[1]-1)
        return self[name][i*n:(i+1)*n]

    def ngrams(self, ids):
        return self.table[ids].reshape(len(ids), -1)


# ---- the model ---------------------------------------------------------------------------------------------------------
def shapes(spec, layer):
    """The Shape of the mixer of a layer and that of its experts, for the parts of rapidtt/nn."""
    m, f = layer.mixer, layer.ffn
    if isinstance(m, LinearAttention):
        mixer = linear.Shape(spec.hidden, m.key_heads, m.heads//m.key_heads, m.key_dim, m.value_dim, m.updates, m.conv, m.gate,
                             m.norm_first, m.fade, spec.norm_eps)
    else:
        rope, index = m.rope, m.index
        mixer = lookup.Shape(spec.hidden, m.heads, m.kv_heads, m.head_dim, index.heads, index.dim, 'layer' if index.centered else 'rms',
                             index.weighted, index.block, index.keep, m.gated, m.norm is not None, rope.dims, rope.theta,
                             tuple(len(range(i, rope.dims//2, 3)) for i in range(3)), spec.norm_eps)
    return mixer, moe.Shape(spec.hidden, f.experts, f.top_k, f.expert.inner, gated=f.expert.gated, activation=f.expert.activation,
                            score=f.score, bias=f.bias, scale=f.scale)


class Sequence:
    """What a sequence keeps: a state for every mixer, the last tokens and rows of the n-grams, and the KV of the draft layer."""
    def __init__(self, model):
        def fresh(s):
            return parts.fresh_delta(s, 'f') if isinstance(s, linear.Shape) else parts.fresh_lookup(s, 'f')
        spec = model.spec
        self.mixers = [fresh(s) for s, _ in model.shapes]
        self.draft = [fresh(s) for s, _ in model.drafts]
        self.tokens = np.full(spec.ngram.order-1, spec.ngram.pad)
        self.ngrams = np.zeros(((spec.ngram.conv-1)*spec.ngram.dilation, spec.hidden*spec.hc.streams), 'f')


def last_tokens(tokens, before, pad):
    """The last tokens of every row, itself first [rows, len(before)+1]: before a `pad`, the end of a text, everything is `pad`."""
    all_ = np.concatenate([before, tokens])
    back = np.stack([all_[len(before)-i:len(all_)-i] for i in range(len(before)+1)], 1)
    ended = np.maximum.accumulate(back[:, 1:] == pad, 1)
    back[:, 1:][ended] = pad
    return back


def hashes(hash, layer, last):
    """The rows of the table for last_tokens()."""
    order, heads = last.shape[1], len(hash.primes[layer])//(last.shape[1]-1)
    out = []
    for row in last.tolist():
        code, ids = 0, []
        for i, token in enumerate(row):
            code ^= token*hash.factors[layer][i]
            if i:
                at = slice((i-1)*heads, i*heads)
                ids += [o+code % p for o, p in zip(hash.offsets[layer][at], hash.primes[layer][at])]
        out.append(ids)
    return np.array(out, np.int64).reshape(len(last), (order-1)*heads)


def delta(s, x, w, state, each=64):
    """parts.delta() for one update per token, but some rows at once, as the official code does it. For the values u that the rows write
    under their keys, D(t, j) what is left at row t of what row j wrote, and S before the first row:
        u[t] + beta[t] sum over j < t of D(t, j) (k[t] k[j]) u[j]  =  beta[t] (v[t] - D(t, start) S^T k[t])"""
    p = by_rows(lambda some: x[some] @ w['in'], len(x))
    past = parts.history(p[:, :s.channels], state['past'])
    state['past'] = past[-(s.taps-1):].copy()

    def split(some):
        before = past[some.start:some.start+s.taps-1]
        mixed = parts.silu(parts.convolve(past[some.start+s.taps-1:some.stop+s.taps-1], before, w['taps']))
        q, k = (parts.unit(mixed[:, i*s.q:(i+1)*s.q].reshape(-1, s.heads, s.key)) for i in (0, 1))
        a, b = np.split(p[some, s.channels+s.out:], [s.values], 1)
        fade = -np.exp(w['decay'][0])*parts.softplus(a+w['decay'][1])
        fade = fade if s.floor is None else np.maximum(fade, s.floor)
        return q, k, mixed[:, 2*s.q:].reshape(-1, s.values, s.value), fade, parts.sigmoid(b)
    q, k, v, fade, beta = by_rows(split, len(x))

    def head(i):
        """One matrix S."""
        S, out, q_, k_ = state['s'][i], np.empty((len(x), s.value), x.dtype), q[:, i//s.fans], k[:, i//s.fans]
        for first in range(0, len(x), each):
            some = slice(first, first+each)
            q__, k__, total, strength = q_[some], k_[some], np.cumsum(fade[some, i]), beta[some, i, None]
            left, start = np.exp(np.tril(total[:, None]-total))*np.tri(len(total), dtype=x.dtype), np.exp(total)[:, None]   # D(t, j)
            system = np.tril(strength*left*(k__ @ k__.T), -1)+np.eye(len(total), dtype=x.dtype)
            u = np.linalg.solve(system, strength*(v[some, i]-start*(k__ @ S)))
            out[some] = start*(q__ @ S)+(left*(q__ @ k__.T)) @ u
            S = S*start[-1]+(k__.T*left[-1]) @ u
        return out, S
    with ThreadPoolExecutor(THREADS) as pool:
        out, state['s'] = (np.stack(t, axis) for t, axis in zip(zip(*pool.map(head, range(s.values))), (1, 0)))
    scale = w['norm'].reshape(-1, s.value)

    def finish(some):
        o, z = out[some]/np.sqrt(np.array(s.key, x.dtype)), p[some, s.channels:s.channels+s.out].reshape(-1, s.values, s.value)
        gate = parts.sigmoid(z) if s.gate == 'sigmoid' else parts.silu(z)
        return (parts.rms(o, scale, s.eps)*gate if s.norm_first else parts.rms(o*gate, scale, s.eps)).reshape(len(o), -1) @ w['out']
    return by_rows(finish, len(x))


def by_rows(f, rows, each=128):
    """f(slice) for so many of the rows at a time, by several threads."""
    with ThreadPoolExecutor(THREADS) as pool:
        got = list(pool.map(f, [slice(i, min(i+each, rows)) for i in range(0, rows, each)]))
    return tuple(map(np.concatenate, zip(*got))) if isinstance(got[0], tuple) else np.concatenate(got)


class Model:
    def __init__(self, weights, spec=None, note=lambda name, value: None, keep=lambda x: x):
        """keep: what happens to the numbers between two parts, such as bf16()."""
        self.w, self.note, self.keep = weights, note, keep
        self.spec = spec = spec or load(CONFIG/f'models/{NAME}.json')
        self.shapes, self.drafts = ([shapes(spec, l) for l in layers] for layers in (spec.layers, spec.draft.layers))
        self.hash = derive(spec)

    def part(self, name, *keys):
        return {k: self.w(f'{name}.{k}') for k in keys if f'{name}.{k}' in self.w}

    def __call__(self, sequences, chunks):
        cuts = cuts_of(chunks)
        h = np.repeat(self.w('embed')[np.concatenate(chunks)][:, None], self.spec.hc.streams, 1)
        for l, layer in enumerate(self.spec.layers):
            if layer.ngram:
                h = self.keep(h+self.ngrams(l, h, cuts, sequences, chunks))
            h = self.layer(f'layers.{l}', self.shapes[l], h, cuts, [s.mixers[l] for s in sequences])
            self.note(f'layers.{l}', h)
        return h

    def layer(self, name, s, h, cuts, states):
        for part, compute in (('mixer', lambda x: self.mixer(name+'.mixer', s[0], x, cuts, states)),
                              ('moe', lambda x: self.experts(name, s[1], x))):
            w = self.part(f'{name}.{part}_read', 'norm', 'down', 'up', 'inject')
            x, take = by_rows(lambda some: tuple(map(self.keep, parts.read(h[some], w))), len(h))
            y = self.keep(compute(x))
            self.note(f'{name}.{part}_x', x), self.note(f'{name}.{part}_y', y), self.note(f'{name}.{part}_take', take)
            h = by_rows(lambda some: self.keep(parts.write(h[some], y[some], take[some])), len(h))
        return h

    def mixer(self, name, s, x, cuts, states):
        return (self.delta if isinstance(s, linear.Shape) else self.lookup)(name, s, x, cuts, states)

    def delta(self, name, s, x, cuts, states):
        w = self.part(name, 'taps', 'decay', 'norm', 'out')
        w['in'] = np.concatenate([self.w(f'{name}.{k}') for k in 'qkvzab'], 1)
        return np.concatenate([delta(s, x[cut], w, state) for cut, state in zip(cuts, states)])

    def lookup(self, name, s, x, cuts, states):
        w = self.part(name, 'q', 'kv', 'iq', 'ik', 'share', 'out', 'q_norm', 'k_norm', 'iq_norm', 'ik_norm')
        return np.concatenate([parts.lookup(s, x[cut], w, state)[0] for cut, state in zip(cuts, states)])

    def experts(self, name, s, x):
        router = self.w(name+'.moe.router')
        ids, weight = parts.route(s, x, dict(router=router[:, :-1]))
        self.note(name+'.experts', ids), self.note(name+'.weights', weight)

        def some(chosen):
            """What a few of the experts add."""
            mine = np.isin(ids, chosen)
            rows = np.flatnonzero(mine.any(1))
            y = np.zeros((len(rows), s.hidden), 'f')
            for e in chosen:
                r, i = np.nonzero(ids[rows] == e)
                y[r] += parts.feed(x[rows[r]], *(self.w.expert(f'{name}.experts.{m}', e) for m in ('up', 'down')),
                                   s.activation, s.gated)*weight[rows[r], i, None]
            return rows, y
        gate, shared = router[:, -1:], [self.w(name+'.shared.up'), self.w(name+'.shared.down')]
        y = by_rows(lambda some: parts.sigmoid(x[some] @ gate)*parts.feed(x[some], *shared, s.activation, s.gated), len(x))
        used = np.unique(ids)
        with ThreadPoolExecutor(THREADS) as pool:
            for rows, add in pool.map(some, [used[i::4*THREADS] for i in range(min(4*THREADS, len(used)))]):
                y[rows] += add
        return y

    def ngrams(self, l, h, cuts, sequences, chunks):
        name, w = f'layers.{l}.ngram', self.part(f'layers.{l}.ngram', 'key', 'value', 'key_norm', 'query_norm', 'conv_norm', 'taps')
        out, step = np.empty_like(h), self.spec.ngram.dilation
        for cut, s, tokens in zip(cuts, sequences, chunks):
            last = last_tokens(np.asarray(tokens), s.tokens, self.spec.ngram.pad)
            e = self.w.ngrams(hashes(self.hash, l, last))
            self.note(f'{name}.rows', e)
            s.tokens = np.concatenate([s.tokens, tokens])[-len(s.tokens):]
            out[cut], s.ngrams = parts.ngrams(h[cut], e, w, s.ngrams, step)
            self.note(f'{name}.y', out[cut])
        return out

    def read(self, h, name='read'):
        """The rows that the head reads."""
        w = self.part(name, 'norm', 'down', 'up')
        return by_rows(lambda some: self.keep(parts.read(h[some], w)), len(h))

    def logits(self, x):
        return x @ self.w('head')

    # ---- the draft layer (MTP)
    def draft(self, sequences, chunks, h):
        """h: the streams of rows of the sequences, behind the last layer or behind the draft layer itself. chunks: the tokens that follow
        these rows. Returns the streams behind the draft layer. Read with 'draft.read' they give the logits of the token after those.

        It is written after vllm/models/qwen4_exp/cpu/mtp.py and sglang/srt/models/qwen4_exp_mtp.py, which compute the same. The layer has a
        KV of its own, with a row for each row of the text. That row has the position of the streams, one less than its token has. After a
        step the rows of the accepted tokens are computed again, from the streams of the model. The index chooses for every row anew."""
        e = parts.rms(self.w('embed')[np.concatenate(chunks)], self.w('draft.embed_norm')[0]) @ self.w('draft.embed')
        n = parts.rms(h.reshape(len(h), -1), self.w('draft.hidden_norm')[0]).reshape(h.shape)       # one norm for all streams together
        h = self.keep(n @ self.w('draft.hidden')+e[:, None])
        return self.layer('draft.layers.0', self.drafts[0], h, cuts_of(chunks), [s.draft[0] for s in sequences])

    def proposals(self, texts, h, depth):
        """What the draft layer proposes greedily behind every row of the texts but their last ones, when the next token is that of the
        text: [rows, depth]. h: the streams of all rows of the texts behind the last layer."""
        cuts, seen, note = cuts_of(texts), {}, self.note
        whole = [SimpleNamespace(draft=[parts.fresh_lookup(self.drafts[0][0], 'f')]) for _ in texts]
        self.note = seen.__setitem__
        h = self.draft(whole, [t[1:] for t in texts], np.concatenate([h[cut][:-1] for cut in cuts]))
        self.note = note
        # From here on every row is a sequence of its own, which has the KV up to this row.
        s, w = self.drafts[0][0], self.w('draft.layers.0.mixer.ik')
        each = []
        for cut, one in zip(cuts_of([t[1:] for t in texts]), whole):
            state, key = one.draft[0], seen['draft.layers.0.mixer_x'][cut] @ w
            turns = [t.astype('f') for t in parts.turns(np.arange(len(key)), s.theta, s.rope, s.sections)]
            for n in range(1, len(key)+1):
                rest = slice(n//s.every*s.every, n)
                each.append(SimpleNamespace(draft=[dict(k=state['k'][:n], v=state['v'][:n], keys=state['keys'][:n//s.every], part=key[rest],
                                                        start=[t[rest] for t in turns])]))
        found = []
        while True:
            x, head = self.read(h, 'draft.read'), self.w('draft.head')
            found.append(by_rows(lambda some: (x[some] @ head).argmax(1), len(x)))
            if len(found) == depth:
                return np.stack(found, 1)
            h = self.draft(each, found[-1][:, None], h)


def cuts_of(chunks):
    """The rows of every chunk, if they stand one behind the other."""
    ends = np.cumsum([0, *map(len, chunks)]).tolist()
    return [slice(a, b) for a, b in zip(ends, ends[1:])]


def bf16(x):
    """x in FP32, rounded to BF16."""
    u = np.ascontiguousarray(x, 'f').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) >> 16 << 16).view('f')


# ---- a small release with random weights, for tests --------------------------------------------------------------------
def toy_config(**changes):
    """The config.json of the release made small. The names in `changes` are those of its text_config."""
    config = json.loads((CONFIG/f'models/{NAME}.json').read_text())
    fast, full = 'linear_attention', 'full_attention'
    small = dict(hidden_size=512, num_hidden_layers=4, layer_types=[fast, fast, full, fast], hc_lowrank=64, num_attention_heads=4,
                 indexer_budget=256, linear_num_key_heads=4, linear_num_value_heads=8, num_experts=32, num_experts_per_tok=4,
                 ple_embed_dim=512, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4,
                 vocab_size=4096, eos_token_id=0, bos_token_id=0)
    text = config['text_config']
    text.update(small, **changes)
    text['rope_parameters']['mrope_section'] = [len(range(i, int(text['head_dim']*text['partial_rotary_factor'])//2, 3)) for i in range(3)]
    config['vision_config']['out_hidden_size'] = text['hidden_size']
    return config


def write_toy(folder, config, seed=0):
    """Random tensors with the names, shapes and types of the release, and what else rapidtt.spec.model.load() reads. Returns its spec."""
    folder, rng, c, out = Path(folder), np.random.default_rng(seed), config['text_config'], {}
    (folder/'config').mkdir(parents=True)
    (folder/'config.json').write_text(json.dumps(config))
    (folder/'config/processor.json').write_text((CONFIG/f'models/{NAME}/processor.json').read_text())
    (folder/'REVISION').write_text('toy 0')
    spec, hidden, wide = load(folder/'config.json'), c['hidden_size'], c['hidden_size']*c['hc_count']
    hash = derive(spec)

    def put(name, x):
        out[name] = 'BF16', (np.asarray(bf16(x)).view('<u4') >> 16).astype('<u2')

    def matrix(name, outputs, inputs, gain=1.):
        put(name+'.weight', rng.standard_normal((outputs, inputs), 'f')*np.float32(gain/inputs**.5))

    def scale(name, n, middle=0.):
        put(name+'.weight', rng.standard_normal(n, 'f')*np.float32(.2)+np.float32(middle))

    def streams(name, inject=True):
        scale(name+'.hc_norm', wide)
        matrix(name+'.input_mix_weight_down', c['hc_lowrank'], wide), matrix(name+'.input_mix_weight_up', wide, c['hc_lowrank'], 4)
        if inject:
            matrix(name+'.block_inject_weight', c['hc_count'], wide)

    def layer(at, kind):
        streams(at+'attn_hyper_connection'), streams(at+'mlp_hyper_connection')
        if kind == 'linear_attention':
            m, heads = at+'linear_attn.', c['linear_num_value_heads']
            v, k = heads*c['linear_value_head_dim'], c['linear_num_key_heads']*c['linear_key_head_dim']
            matrix(m+'in_proj_qkv', 2*k+v, hidden, 2), matrix(m+'in_proj_z', v, hidden, 2), matrix(m+'out_proj', hidden, v)
            matrix(m+'in_proj_a', heads, hidden), matrix(m+'in_proj_b', heads, hidden)
            put(m+'conv1d.weight', rng.standard_normal((2*k+v, 1, c['linear_conv_kernel_dim']), 'f')/2)
            put(m+'A_log', np.log(rng.uniform(.01, 4, heads))), put(m+'dt_bias', rng.standard_normal(heads, 'f')-3)
            scale(m+'norm', c['linear_value_head_dim'], 1)
        else:
            m, heads, kv = at+'self_attn.', c['num_attention_heads'], c['num_key_value_heads']
            dim, index = c['head_dim'], c['indexer_head_dim']
            matrix(m+'q_proj', 2*heads*dim, hidden), matrix(m+'k_proj', kv*dim, hidden), matrix(m+'v_proj', kv*dim, hidden, 2)
            matrix(m+'o_proj', hidden, heads*dim, 2), matrix(m+'indexer.index_qk_proj', (c['indexer_n_heads']+1)*index, hidden)
            scale(m+'q_norm', dim, .7), scale(m+'k_norm', dim, .7)          # so that a row attends to a few positions, not to all alike
            scale(m+'indexer.q_layernorm', index), scale(m+'indexer.k_layernorm', index)
        n, inner = c['num_experts'], c['moe_intermediate_size']
        matrix(at+'mlp.gate', n, hidden, 3), matrix(at+'mlp.shared_expert_gate', 1, hidden)
        put(at+'mlp.experts.gate_up_proj', rng.standard_normal((n, 2*inner, hidden), 'f')*np.float32(2/hidden**.5))
        put(at+'mlp.experts.down_proj', rng.standard_normal((n, hidden, inner), 'f')*np.float32(2/inner**.5))
        for part, outputs, inputs in ('gate', inner, hidden), ('up', inner, hidden), ('down', hidden, inner):
            matrix(f'{at}mlp.shared_expert.{part}_proj', outputs, inputs, 2)

    top = 'model.language_model.'
    put(top+'embed_tokens.weight', rng.standard_normal((c['vocab_size'], hidden), 'f')), matrix('lm_head', c['vocab_size'], hidden, 4)
    for l, kind in enumerate(c['layer_types']):
        layer(f'{top}layers.{l}.', kind)
    for l in spec.ngram_layers:
        at, p, width = f'{top}layers.{l}.ple.', spec.layers[l].ngram, c['ple_embed_dim']
        matrix(at+'key_proj', wide, width), matrix(at+'value_proj', hidden, width, 2)
        scale(at+'norm_key', wide), scale(at+'norm_query', wide), scale(at+'norm_conv', wide)
        put(at+'conv1d.weight', rng.standard_normal((wide, 1, c['ple_conv_kernel_size']), 'f')/2)
        divisor, shards = c['make_ngram_vocab_size_divisible_by'], c['split_ngram_parts']
        rows = -(-p.table//divisor)*divisor
        for i, shard in enumerate(np.split(rng.standard_normal((rows, p.dim), 'f'), shards)):
            put(SHARD.format(l, i), shard)
        for name, numbers in (('layer_multipliers', hash.factors), ('ngram_heads_vocab_sizes', hash.primes),
                              ('ngram_heads_offsets', hash.offsets)):
            out[f'{at}ple_embedding.{name}'] = 'I64', np.array(numbers[l], '<i8')
    streams(top+'hyper_connection_mixer', False), streams('mtp.hyper_connection_mixer', False)
    layer('mtp.layers.0.', 'full_attention')
    scale('mtp.pre_fc_norm_embedding', hidden), scale('mtp.pre_fc_norm_hidden', wide)
    matrix('mtp.fc_embedding', hidden, hidden), matrix('mtp.fc_hidden', hidden, hidden)
    header, at = {}, 0
    for name, (kind, x) in out.items():
        header[name] = dict(dtype=kind, shape=list(x.shape), data_offsets=[at, at+x.nbytes])
        at += x.nbytes
    text = json.dumps(header).encode()
    text += b' '*(-len(text) % 8)
    with open(folder/'model.safetensors', 'wb') as f:
        f.write(len(text).to_bytes(8, 'little')+text)
        for _, x in out.values():
            f.write(x.tobytes())
    return spec


def toy(seed=0):
    """A small model: its rapidtt.spec.model.ModelSpec, and random weights under the names of a set."""
    with tempfile.TemporaryDirectory() as folder:
        spec = write_toy(Path(folder)/'toy', toy_config(), seed)
        exact = Exact(Release(Path(folder)/'toy'))
        weights = Arrays({name: np.array(exact(name)) for name in exact.tensors})
        weights.table = fp32(np.concatenate(exact.shards))
    return spec, weights


def write_set(folder, weights, formats):
    """Make a set of Arrays, with the table of the n-grams in the same folder. formats: as rapidtt.spec.precision.Formats. It needs
    librapidtt.so (tools/native.py)."""
    writer = Writer(folder, dict(model='toy', precision=formats.name, formats=formats.value))
    for name, x in weights.items():
        writer.add_tiles(name, tiles.pack(x, formats.of(name)), x.shape, formats.of(name), file_of(name))
    writer.close()
    write_table(folder, [weights.table], dict(model='toy'))
