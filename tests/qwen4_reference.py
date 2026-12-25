"""Qwen4 in NumPy, part by part: what the cards have to compute, in FP32 or FP64 and without any rounding on the way.

The parts take the shapes of rapidtt/nn, so they also serve models with other sizes. Matrices are [inputs, outputs], as the
cards multiply with them. The official PyTorch code gives the same numbers: tests/check_qwen4_reference.py compares them.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THREADS = 6


def sigmoid(x):
    return 1/(1+np.exp(-x))


def silu(x):
    return x*sigmoid(x)


def softplus(x):
    return np.logaddexp(x, 0)


def rms(x, scale=None, eps=1e-6):
    x = x/np.sqrt(np.square(x).mean(-1, keepdims=True)+eps)
    return x if scale is None else x*scale


def layer_norm(x, scale, bias, eps=1e-6):
    return rms(x-x.mean(-1, keepdims=True), scale, eps)+bias


def unit(x, eps=1e-6):
    return x/np.sqrt(np.square(x).sum(-1, keepdims=True)+eps)


# ---- the residual streams ----------------------------------------------------------------------------------------------
def read(h, w):
    """h [rows, streams, hidden] -> the input of a part [rows, hidden], and what every stream takes of its output [rows, streams].
    `down` and `inject` have the scale of the norm and 1/streams in them (rapidtt/nn/gated.py)."""
    n = rms(h)
    flat = n.reshape(len(h), -1)
    gate = sigmoid(silu(flat @ w['down']) @ w['up']).reshape(h.shape)
    x = (gate*n*w['norm'].reshape(h.shape[1:])).mean(1)
    return (x, 2*sigmoid(flat @ w['inject'])) if 'inject' in w else x


def write(h, y, take):
    return h+y[:, None]*take[:, :, None]


# ---- linear attention --------------------------------------------------------------------------------------------------
def history(x, before):
    """x [rows, channels] behind the rows that came before them."""
    return np.concatenate([before, x])


def convolve(x, before, taps, step=1):
    """Causal and for every channel by itself. taps [taps, channels], the oldest first; before: the (taps-1)*step last rows."""
    n = len(taps)
    past = history(x, before)
    return sum(past[i*step:i*step+len(x)]*taps[i] for i in range(n))


def delta(s, x, w, state):
    """Gated delta net. s: rapidtt.nn.delta.Shape. x [rows, hidden], the rows of one sequence. state: dict of `s` [value heads, key,
    value] and `past` [taps-1, channels]; it is replaced by the state after the last row. Returns [rows, hidden]."""
    rows, fans, heads = len(x), s.fans, s.heads
    p = x @ w['in']
    mixed = silu(convolve(p[:, :s.channels], state['past'], w['taps']))
    state['past'] = history(p[:, :s.channels], state['past'])[-(s.taps-1):]
    q, k, v = np.split(mixed, np.cumsum([s.q, s.k]), 1)
    z = p[:, s.channels:s.channels+s.out]
    a, b = np.split(p[:, s.channels+s.out:], [s.values], 1)
    q = unit(q.reshape(rows, heads, s.key))/np.sqrt(s.key)
    k = unit(k.reshape(rows, heads, s.updates, s.key))
    v = v.reshape(rows, s.values, s.updates, s.value)
    decay = -np.exp(w['decay'][0])*softplus(a+w['decay'][1])
    if s.floor is not None:
        decay = np.maximum(decay, s.floor)
    beta = sigmoid(b).reshape(rows, s.values, s.updates)
    S, out = state['s'], np.empty((rows, s.values, s.value), x.dtype)
    group = np.arange(s.values)//fans
    for t in range(rows):
        S = S*np.exp(decay[t])[:, None, None]
        for u in range(s.updates):
            key = k[t, group, u]
            error = (v[t, :, u]-np.einsum('hkv,hk->hv', S, key))*beta[t, :, u, None]
            S = S+key[:, :, None]*error[:, None]
        out[t] = np.einsum('hkv,hk->hv', S, q[t, group])
    state['s'] = S
    scale, z = w['norm'].reshape(-1, s.value), z.reshape(out.shape)
    gate = sigmoid(z) if s.gate == 'sigmoid' else silu(z)
    out = rms(out, scale, s.eps)*gate if s.norm_first else rms(out*gate, scale, s.eps)
    return out.reshape(rows, -1) @ w['out']


# ---- sparse attention --------------------------------------------------------------------------------------------------
def turns(positions, theta, dims, sections=None):
    """cos and sin [rows, dims/2] of the rotation. positions [rows], or [rows, 3] of an image: time, height, width take turns."""
    speed = 1/theta**(np.arange(0, dims, 2)/dims)
    positions = np.asarray(positions, float)
    if positions.ndim == 1:
        angle = positions[:, None]*speed
    else:
        angle = positions[:, :1]*speed
        for axis in (1, 2):
            at = slice(axis, 3*sections[axis], 3)
            angle[:, at] = positions[:, axis:axis+1]*speed[at]
    return np.cos(angle), np.sin(angle)


def rotate(x, cos, sin):
    """x [rows, ..., dim]: the first dims turn, a pair is half of them apart; the others stay."""
    n = cos.shape[-1]
    shape = (len(x),)+(1,)*(x.ndim-2)+(n,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    a, b, rest = x[..., :n], x[..., n:2*n], x[..., 2*n:]
    return np.concatenate([a*cos-b*sin, b*cos+a*sin, rest], -1)


def lookup(s, x, w, state, positions=None):
    """Attention over the positions that an index chooses. s: rapidtt.nn.lookup.Shape. state: dict of what was written before:
    k, v [positions, kv, dim], `keys` [groups, index_dim], `part` [positions of the unfinished group, index_dim] and `start`, the
    turns of its first position. positions: for the rotation, if they are not those of the rows. Returns [rows, hidden] and
    the chosen positions of every row."""
    rows, first = len(x), len(state['k'])
    at = np.arange(first, first+rows) if positions is None else positions
    cos, sin = (t.astype(x.dtype) for t in turns(at, s.theta, s.rope, s.sections))
    p = (x @ w['q']).reshape(rows, s.heads, 1+s.gate, s.dim)
    q, (k, v) = p[:, :, 0], (x @ w['kv']).reshape(rows, s.kv, 2, s.dim).transpose(2, 0, 1, 3)
    if s.norm:
        q, k = rms(q, w['q_norm'], s.eps), rms(k, w['k_norm'], s.eps)
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    k, v = np.concatenate([state['k'], k]), np.concatenate([state['v'], v])
    if s.index_norm == 'layer':                 # before the projection of the queries, behind that of the key
        iq, norm = layer_norm(x, *w['iq_norm'], s.eps) @ w['iq'], lambda key: layer_norm(key, *w['ik_norm'], s.eps)
        iq = iq.reshape(rows, s.index_heads, s.index_dim)
    else:
        iq, norm = rms((x @ w['iq']).reshape(rows, s.index_heads, s.index_dim), w['iq_norm'], s.eps), \
            lambda key: rms(key, w['ik_norm'], s.eps)
    iq = rotate(iq, cos, sin)
    part = np.concatenate([state['part'], x @ w['ik']])
    begin = [np.concatenate(t) for t in zip(state['start'], (cos, sin))]
    done = len(part)//s.every
    whole = part[:done*s.every].reshape(done, s.every, s.index_dim).mean(1)
    fresh = rotate(norm(whole), *(t[:done*s.every:s.every] for t in begin))
    keys = np.concatenate([state['keys'], fresh])
    state.update(k=k, v=v, keys=keys, part=part[done*s.every:], start=[t[done*s.every:] for t in begin])
    out, fans, best = np.empty((rows, s.heads, s.dim), x.dtype), s.heads//s.kv, s.budget//s.every

    def attend(at):
        some = slice(at, min(at+128, rows))
        ends = np.arange(first+some.start, first+some.stop)+1       # positions that a row sees
        see = np.arange(ends[-1]) < ends[:, None]
        if ends[-1]//s.every > best:
            score = np.maximum(iq[some] @ keys[:ends[-1]//s.every].T, 0)
            if s.share:
                score *= (x[some] @ w['share'])[:, :, None]/np.sqrt(s.index_heads)
            score = score.sum(1)/np.sqrt(s.index_dim)
            for r, groups in enumerate(ends//s.every):
                if groups > best:
                    worst = np.argsort(-score[r, :groups], kind='stable')[best:]
                    see[r, (worst[:, None]*s.every+np.arange(s.every)).ravel()] = False
        for g in range(s.kv):
            mine = slice(g*fans, (g+1)*fans)
            logits = q[some, mine].reshape(-1, s.dim) @ k[:ends[-1], g].T/np.sqrt(s.dim)
            logits = np.where(see[:, None], logits.reshape(len(ends), fans, -1), -np.inf)
            weight = np.exp(logits-logits.max(2, keepdims=True))
            weight /= weight.sum(2, keepdims=True)
            out[some, mine] = (weight.reshape(-1, ends[-1]) @ v[:ends[-1], g]).reshape(len(ends), fans, s.dim)
        return map(np.flatnonzero, see)
    with ThreadPoolExecutor(THREADS) as pool:       # some rows at a time
        chosen = [see for some in pool.map(attend, range(0, rows, 128)) for see in some]
    if s.gate:
        out *= sigmoid(p[:, :, 1])
    return out.reshape(rows, -1) @ w['out'], chosen


def fresh_lookup(s, dtype=np.float64):
    return dict(k=np.zeros((0, s.kv, s.dim), dtype), v=np.zeros((0, s.kv, s.dim), dtype), keys=np.zeros((0, s.index_dim), dtype),
                part=np.zeros((0, s.index_dim), dtype), start=[np.zeros((0, s.rope//2), dtype)]*2)


def fresh_delta(s, dtype=np.float64):
    return dict(s=np.zeros((s.values, s.key, s.value), dtype), past=np.zeros((s.taps-1, s.channels), dtype))


# ---- experts -----------------------------------------------------------------------------------------------------------
def route(s, x, w, given=None, near=1e-3):
    """The experts of every row [rows, chosen], the best first, and their weights. given: what somebody else has chosen. It counts where it is as
    good: rounding decides between two whose scores are closer than `near`."""
    logits = x @ w['router']
    score = sigmoid(logits)
    key = logits if s.score == 'softmax' else (score if s.bias == 'score' else logits)+w['bias']
    ids = np.argsort(-key, 1, kind='stable')[:, :s.chosen]
    if given is not None:
        good = np.take_along_axis(key, given, 1).min(1) > np.take_along_axis(key, ids, 1)[:, -1]-near
        ids = np.where(good[:, None], given, ids)
    if s.score == 'softmax':
        best = np.take_along_axis(logits, ids, 1)
        weight = np.exp(best-best.max(1, keepdims=True))
    else:
        weight = np.take_along_axis(score, ids, 1)
    return ids, weight/weight.sum(1, keepdims=True)*s.scale


def feed(x, up, down, activation, gated):
    """up [inputs, inner], or [inputs, gate and up] if it is gated."""
    h = x @ up
    if gated:
        gate, h = np.split(h, 2, -1)
        h = silu(gate)*h
    elif activation == 'relu2':
        h = np.square(np.maximum(16*np.tanh(h/16), 0))
    return h @ down


def experts(s, x, ids, weight, w):
    y = np.zeros_like(x)
    for e in np.unique(ids):
        r, i = np.nonzero(ids == e)
        y[r] += feed(x[r], w['up'][e], w['down'][e], s.activation, s.gated)*weight[r, i, None]
    return y


def mixture(s, x, w, given=None):
    """The whole block of Qwen4: the experts that the router chooses, and one that all rows share, behind a gate. given: of route()."""
    y = experts(s, x, *route(s, x, w, given), w)
    return y+sigmoid(x @ w['shared_gate'])*feed(x, w['shared_up'], w['shared_down'], s.activation, s.gated)


# ---- n-grams -----------------------------------------------------------------------------------------------------------
def ngrams(h, e, w, past, step=3):
    """What the n-gram embeddings e [rows, 2048] add to the streams h. past: the (taps-1)*step rows before; returns those after."""
    rows, streams, hidden = h.shape
    key = rms((e @ w['key']).reshape(h.shape), w['key_norm'].reshape(streams, hidden))
    query = rms(h, w['query_norm'].reshape(streams, hidden))
    gate = (key*query).sum(-1, keepdims=True)/np.sqrt(hidden)
    gate = np.sqrt(np.maximum(np.abs(gate), 1e-6))*np.sign(gate)
    value = sigmoid(gate)*(e @ w['value'])[:, None]
    normed = rms(value, w['conv_norm'].reshape(streams, hidden)).reshape(rows, -1)
    out = value+silu(convolve(normed, past, w['taps'], step)).reshape(h.shape)
    return out, history(normed, past)[-len(past):]
