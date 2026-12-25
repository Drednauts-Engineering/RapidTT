"""Muse Glimmer 1.5 in NumPy, all rows of one text at once: what rapidtt/nets/glimmer.py has to compute. And small models for it.

The weights have the names and the shapes of a converted set, matrices [inputs, outputs]. The official PyTorch code gives the same
numbers, and tests/reference/glimmer_dflash.py the same drafts: test_nn_glimmer.py compares them where there is PyTorch.
"""
from dataclasses import replace

import numpy as np

from rapidtt.nn.weights import Writer, pack, unpack
from rapidtt.spec import CONFIG
from rapidtt.spec.model import load

OFFICIAL = load(CONFIG/'models/muse-glimmer-1.5.json')


def rms(x, eps, scale=1):
    return x/np.sqrt(np.square(x).mean(-1, keepdims=True)+eps)*scale


def turn(x, position, rope):
    """RoPE of x [rows, heads, dim]: number i of the first half and number i of the second are a pair."""
    angle = np.outer(position, rope.theta**-(np.arange(0, rope.dims, 2)/rope.dims))[:, None]
    (a, b), cos, sin = np.split(x, 2, -1), np.cos(angle).astype(x.dtype), np.sin(angle).astype(x.dtype)
    return np.concatenate([a*cos-b*sin, b*cos+a*sin], -1)


def look(q, k, v, hidden):
    """What the queries [rows, heads, dim] take from k and v [positions, kv heads, dim]. hidden [rows, positions]: a row does not see it."""
    (_, heads, dim), out = q.shape, np.empty_like(q)
    for h in range(heads):
        of = h*k.shape[1]//heads
        score = q[:, h] @ k[:, of].T/dim**.5
        score[hidden] = -np.inf
        share = np.exp(score-score.max(-1, keepdims=True))
        out[:, h] = share @ v[:, of]/share.sum(-1, keepdims=True)
    return out


def attend(q, k, v, window, together=512):
    """q [rows, heads, dim], k and v [rows, kv heads, dim]. A row sees itself and those before it, `window` in all."""
    rows, out = len(q), np.empty_like(q)
    for first in range(0, rows, together):
        row = np.arange(first, min(first+together, rows))[:, None]
        seen = np.arange(max(0, first+1-(window or rows)), row[-1, 0]+1)
        out[row[:, 0]] = look(q[row[:, 0]], k[seen], v[seen], (seen > row) | (seen <= row-(window or rows)))
    return out


def bfp8(a):
    """What is left of keys or values [rows, kv heads, dim] in the KV, or of the inputs of a product [rows, columns] on their way to it."""
    flat = a.reshape(len(a), -1)
    return unpack(pack(flat, 'bfp8'), 'bfp8', flat.shape).reshape(a.shape)


def silu(x):
    return x/(1+np.exp(-x))


def forward(model, w, tokens, kv=None, hold=lambda a: a, after=None, line=lambda a: a):
    """The logits of every row [rows, vocab]. kv: a list that gets the keys and values of every layer, [rows, kv heads, dim]. hold: what
    the attention sees of them. after: a list that gets the residual after every layer, [rows, hidden]. line: what a product sees of its inputs."""
    x, position = w['embed'][tokens], np.arange(len(tokens))
    for l, layer in enumerate(model.layers):
        m, at, norms = layer.mixer, f'layers.{l}.', w[f'layers.{l}.norms']
        y = line(rms(x, model.norm_eps, norms[0]))
        q, k, v = ((y @ w[at+'mixer.'+name]).reshape(len(x), -1, m.head_dim) for name in 'qkv')
        q, k = rms(q, model.norm_eps)*m.norm.queries, rms(k, model.norm_eps)
        if m.rope:
            q, k = turn(q, position, m.rope), turn(k, position, m.rope)
        k, v = hold(k), hold(v)
        if kv is not None:
            kv.append((k, v))
        a = attend(q, k, v, m.window).reshape(len(x), -1)/(1+np.exp(-(y @ w[at+'mixer.gate'])))
        x = x+rms(a @ w[at+'mixer.out'], layer.residual.post_eps, norms[1])
        y = line(rms(x, model.norm_eps, norms[2]))
        x = x+rms(line(silu(y @ w[at+'ffn.gate'])*(y @ w[at+'ffn.up'])) @ w[at+'ffn.down'], layer.residual.post_eps, norms[3])
        if after is not None:
            after.append(x)
    cap = model.softcap
    return cap.limit*np.tanh(cap.scale/cap.limit*(rms(x, model.norm_eps, w['norm'][0]) @ w['head']))


def plant(model, w, tokens, row, position):
    """Put a token there that the first layer of `row` attends to most: whether the row sees it makes a difference."""
    m, at = model.layers[0].mixer, 'layers.0.mixer.'
    y = rms(w['embed'], model.norm_eps, w['layers.0.norms'][0])
    q, k = ((a @ w[at+name]).reshape(len(a), -1, m.head_dim) for a, name in ((y[tokens[[row]]], 'q'), (y, 'k')))
    q, k = turn(rms(q, model.norm_eps), [row], m.rope), turn(rms(k, model.norm_eps), [position], m.rope)
    tokens[position] = np.einsum('hd,thd->th', q[0], np.repeat(k, m.heads//m.kv_heads, 1)).max(1).argmax()


# ---- the draft model: tests/reference/glimmer_dflash.py says more about it -----------------------------------------------
def context(model, w, residuals, first=0, hold=lambda a: a):
    """What the draft model sees of the text: keys and values of its layers, [rows, kv heads, dim]. residuals: [rows, hidden] after each of
    the layers draft.taps, at the positions from `first` on. A row comes from its own residuals and its position, and stays as it is."""
    x, out = rms(np.concatenate(residuals, -1) @ w['draft.into'], model.norm_eps, w['draft.into_norm'][0]), []
    for l, layer in enumerate(model.draft.layers):
        m, at = layer.mixer, f'draft.{l}.mixer.'
        k, v = ((x @ w[at+name]).reshape(len(x), -1, m.head_dim) for name in 'kv')
        out.append((hold(turn(rms(k, model.norm_eps, w[at+'norms'][1]), first+np.arange(len(x)), m.rope)), hold(v)))
    return out


def convolve(x, base, kernel):
    """Every row of a block [rows, hidden] and the one before it, each times a kernel: base [2, hidden] and, for so many numbers next to
    each other, kernel [rows, 2*groups]."""
    change = np.repeat(kernel.reshape(len(x), 2, -1), 2*x.shape[1]//kernel.shape[1], -1)
    return (base[0]+change[:, 0])*x+(base[1]+change[:, 1])*np.concatenate([0*x[:1], x[:-1]])


def block(model, w, token, position, seen, rows, line=lambda a: a):
    """The rows of a block after the last norm, [rows, hidden]: `token`, which follows a text of `position` tokens, and noise. seen: what
    context() gives for this text. line: what the last product of a layer sees of its inputs."""
    d, eps, place = model.draft, model.norm_eps, position+np.arange(rows)
    x = (w['embed']*w['embed_rms'].T)[[token]+[d.noise_token]*(rows-1)]
    for l, layer in enumerate(d.layers):
        m, at, norms = layer.mixer, f'draft.{l}.', w[f'draft.{l}.norms']
        past = np.arange(max(0, position-m.window), position)

        def around(part, y, middle):
            """A part between its two convolutions, whose kernels come from what goes into the first one."""
            first, second = np.split(y @ w[f'{at}{part}_conv.kernel'], 2, -1)
            base = w[f'{at}{part}_conv.base']
            return convolve(middle(convolve(y, base[:2], first)), base[2:], second)

        def attention(y):
            q, k, v = ((y @ w[at+'mixer.'+name]).reshape(rows, -1, m.head_dim) for name in 'qkv')
            q, k = (turn(rms(a, eps, scale), place, m.rope) for a, scale in zip((q, k), w[at+'mixer.norms']))
            k, v = (np.concatenate([kept[past], own]) for kept, own in zip(seen[l], (k, v)))
            return look(q, k, v, place[:, None]-np.concatenate([past, place]) > m.window).reshape(rows, -1) @ w[at+'mixer.out']
        x = x+around('mixer', rms(x, eps, norms[0]), attention)
        x = x+around('ffn', rms(x, eps, norms[1]), lambda y: line(silu(y @ w[at+'ffn.gate'])*(y @ w[at+'ffn.up'])) @ w[at+'ffn.down'])
    return rms(x, eps, w['draft.norm'][0])


def choose(model, w, token, x):
    """The tokens for the rows x of a block behind the first one, which has `token`. Each is one of the best by the head: the one that
    follows the last one best."""
    logits, gate, out = x @ w['head'], x @ w['draft.hidden'], []        # without the softcap
    best = np.argsort(-logits, -1, kind='stable')[:, :model.draft.candidates]
    alone = np.take_along_axis(logits, best, -1)
    for row in range(len(x)):
        pair = w['draft.after'][best[row]] @ (w['draft.before'][token]*gate[row])
        token = best[row, (alone[row]+pair).argmax()]
        out.append(token)
    return np.array(out)


def drafts(model, w, token, position, seen, rows=None):
    """What follows `token`: draft.block tokens, or one less than `rows`."""
    return choose(model, w, token, block(model, w, token, position, seen, rows or model.draft.block+1)[1:])


# ---- small models ------------------------------------------------------------------------------------------------------
def small(depth=4, window=2048, heads=16, hidden=256, inner=1024, vocab=14450, context=1 << 14, draft=0):
    """The same model with other numbers. Every fourth layer sees the whole text. So many words are no multiple of the cores, on 1, 2 or 4
    cards. draft: layers of the draft model."""
    def fewer(layer, heads, kv):
        return replace(layer, mixer=replace(layer.mixer, heads=heads, kv_heads=kv, window=layer.mixer.window and window),
                       ffn=replace(layer.ffn, inner=inner))
    d = OFFICIAL.draft
    return replace(OFFICIAL, hidden=hidden, vocab=vocab, context=context, vision=None,
                   layers=tuple(fewer(l, heads, l.mixer.kv_heads) for l in OFFICIAL.layers[:depth]),
                   draft=replace(d, layers=tuple(fewer(l, 2*heads, heads//2) for l in d.layers[:draft]), taps=tuple(range(1, depth, 2)),
                                 noise_token=vocab-1, rank=32) if draft else None)


def weights(model, seed=0):
    """Random ones in FP32. Whatever a matrix gives is about 1, the logits reach into the softcap."""
    rng, n = np.random.default_rng(seed), model.hidden

    def matrix(inputs, outputs, size=1):
        return rng.standard_normal((inputs, outputs), 'f')*np.float32(size/inputs**.5)

    def scale(*shape):
        return 1+rng.standard_normal(shape, 'f')/4
    raw = rng.standard_normal((model.vocab, n), 'f')*rng.uniform(.5, 2, (model.vocab, 1)).astype('f')
    size = np.sqrt(np.square(raw).mean(-1)+model.norm_eps)
    w = dict(embed=raw/size[:, None], embed_rms=size[None], norm=scale(1, n), head=matrix(n, model.vocab, 30))
    for l, layer in enumerate(model.layers):
        m, inner = layer.mixer, layer.ffn.inner
        q, kv = m.heads*m.head_dim, m.kv_heads*m.head_dim
        w.update({f'layers.{l}.{name}': a for name, a in dict({
            'norms': scale(4, n), 'mixer.q': matrix(n, q), 'mixer.gate': matrix(n, q), 'mixer.k': matrix(n, kv), 'mixer.v': matrix(n, kv),
            'mixer.out': matrix(q, n), 'ffn.gate': matrix(n, inner), 'ffn.up': matrix(n, inner), 'ffn.down': matrix(inner, n)}).items()})
    if d := model.draft:
        w.update({'draft.into': matrix(len(d.taps)*n, n), 'draft.into_norm': scale(1, n), 'draft.norm': scale(1, n),
                  'draft.hidden': matrix(n, d.rank), 'draft.before': rng.standard_normal((model.vocab, d.rank), 'f'),
                  'draft.after': rng.standard_normal((model.vocab, d.rank), 'f')})
    for l, layer in enumerate(d.layers if d else ()):
        m, inner, base = layer.mixer, layer.ffn.inner, np.array([[1], [.5], [1], [.5]], 'f')
        q, kv, kernel = m.heads*m.head_dim, m.kv_heads*m.head_dim, 2*d.conv*n//d.group
        w.update({f'draft.{l}.{name}': a for name, a in dict({
            'norms': scale(2, n), 'mixer.q': matrix(n, q), 'mixer.k': matrix(n, kv), 'mixer.v': matrix(n, kv), 'mixer.out': matrix(q, n),
            'mixer.norms': scale(2, m.head_dim), 'ffn.gate': matrix(n, inner), 'ffn.up': matrix(n, inner), 'ffn.down': matrix(inner, n),
            'mixer_conv.kernel': matrix(n, kernel, .3), 'mixer_conv.base': base*scale(4, n),
            'ffn_conv.kernel': matrix(n, kernel, .3), 'ffn_conv.base': base*scale(4, n)}).items()})
    return w


def shapes(model, matrices='bfp8'):
    """What weights() has, in the formats of write(): name -> ([inputs, outputs], format)."""
    n, d = model.hidden, model.draft

    def part(m, inner):
        q, kv = m.heads*m.head_dim, m.kv_heads*m.head_dim
        return {'mixer.q': (n, q), 'mixer.k': (n, kv), 'mixer.v': (n, kv), 'mixer.out': (q, n), 'ffn.gate': (n, inner), 'ffn.up': (n, inner),
                'ffn.down': (inner, n), **({'mixer.gate': (n, q)} if m.gated else {})}
    s = dict(embed=(model.vocab, n), embed_rms=(1, model.vocab), norm=(1, n), head=(n, model.vocab))
    for l, layer in enumerate(model.layers):
        s.update({f'layers.{l}.{name}': shape for name, shape in dict(part(layer.mixer, layer.ffn.inner), norms=(4, n)).items()})
    if d:
        s.update({'draft.into': (len(d.taps)*n, n), 'draft.into_norm': (1, n), 'draft.norm': (1, n), 'draft.hidden': (n, d.rank),
                  'draft.before': (model.vocab, d.rank), 'draft.after': (model.vocab, d.rank)})
    for l, layer in enumerate(d.layers if d else ()):
        more = {'norms': (2, n), 'mixer.norms': (2, layer.mixer.head_dim)}
        more.update({f'{x}_conv.{name}': shape for x in ('mixer', 'ffn') for name, shape in dict(kernel=(n, 2*d.conv*n//d.group), base=(4, n)).items()})
        s.update({f'draft.{l}.{name}': shape for name, shape in dict(part(layer.mixer, layer.ffn.inner), **more).items()})
    return {name: (shape, format_of(name, matrices)) for name, shape in s.items()}


def format_of(name, matrices):
    if name == 'embed_rms':
        return 'fp32'
    fine = name in ('embed', 'draft.before', 'draft.after', 'draft.hidden') or 'norm' in name or name.endswith('.base')
    return 'bf16' if fine else matrices


def write(folder, w, matrices='bfp8'):
    """Make a converted set of them, as tools/convert does. Returns what is in it."""
    out, have = Writer(folder, {}), {}
    for name, a in w.items():
        format = format_of(name, matrices)
        out.add(name, a, format)
        have[name] = unpack(pack(a, format), format, a.shape)
    out.close()
    return have
