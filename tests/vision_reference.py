"""The encoders of images of four releases in NumPy: pixels in, a row of the model for every token out.

Reference takes the official weights as they are and computes as the official code does: vision.py of DeepSeek V4.1, Transformers for
Qwen4 and Muse Glimmer 1.5, vLLM for Mistral 5. tests/check_vision_release.py compares it with that code. Converted takes what
rapidtt/vision_weights.py makes of the weights and computes as the cards do. Both have the steps of Steps, for a test of any one of them:

    release = Release.random(v, hidden)
    want = Reference(release, v, rounded=False)(pixels)
    card = Converted(tensors(v, release), v)
    order = cells(rows, columns, v.merge).ravel()               # the patches of a token side by side
    x, turns = card.start(pixels)[order], [t[order] for t in card.angles(rows, columns)]
    q, k = (card.turn(t, turns) for t in card.qk(0, card.norm('0.norm1', x)))

The releases keep every result in BF16 and compute inside of an operation in FP32. So does this, with rounded=False without the BF16:
the distance between the two is what the rounding of the release itself is worth.
"""
from concurrent.futures import ThreadPoolExecutor
from math import erf, prod
import os

import numpy as np

from rapidtt.spec import MODEL
from rapidtt.vision_weights import TILE, head

VISION = MODEL.vision
AT_ONCE = 512                       # rows, so that their attention scores stay small
# They share the work better than those of the library would (OPENBLAS_NUM_THREADS=1), above all beside other jobs.
THREADS = ThreadPoolExecutor(int(os.getenv('OMP_NUM_THREADS', 6)))


# ---- numbers -----------------------------------------------------------------------------------------------------------
def widen(bits):
    """FP32 values of BF16 bits."""
    return (np.asarray(bits, '<u2').astype('<u4') << 16).view('<f4')


def bf16(x):
    """The nearest BF16 values, halves to the even one, in FP32."""
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


BELOW = np.array([(1+erf(i/4096-6))/2 for i in range(12*4096+2)])           # what part of a normal distribution is below (i/4096-6)*2**.5


def gelu(x):
    """Between the points of BELOW: right to 1e-8."""
    out = np.empty_like(x, 'f')
    for a, y in zip(np.atleast_2d(x), np.atleast_2d(out)):
        at = (np.clip(a.astype('d')/2**.5, -6, 6)+6)*4096
        i = at.astype(int)
        y[...] = a*(BELOW[i]+(at-i)*(BELOW[i+1]-BELOW[i]))
    return out


def gelu_tanh(x):
    return x/2*(1+np.tanh((2/np.pi)**.5*(x+.044715*x*x*x)))


def silu(x):
    return x/(1+np.exp(np.minimum(-x, 80)))             # no more, or FP32 ends


def rms(x, eps):
    return x*(1/np.sqrt(np.square(x).mean(-1, keepdims=True)+np.float32(eps)))


def by_rows(f, x):
    """f(x), where f computes every row for itself."""
    return np.concatenate(list(THREADS.map(f, np.split(x, range(AT_ONCE, len(x), AT_ONCE)))))


# ---- places ------------------------------------------------------------------------------------------------------------
def patches(pixels, p=VISION.patch):
    """[height, width, 3] of images.pixel_type() as the releases take it, in reading order [patches, 3*p*p]: the red of a patch, its
    green, its blue, from -1 to 1 in BF16."""
    x = widen(pixels) if pixels.dtype == np.uint16 else bf16((pixels.astype('f')/255-.5)/.5)
    rows, columns = pixels.shape[0]//p, pixels.shape[1]//p
    return x.reshape(rows, p, columns, p, 3).transpose(0, 2, 4, 1, 3).reshape(rows*columns, -1)


def cells(rows, columns, merge):
    """The numbers of the patches of every token [tokens, merge*merge], all in reading order. Where the image has none: rows*columns."""
    down, across = -(-rows//merge), -(-columns//merge)
    at = np.full((down*merge, across*merge), rows*columns)
    at[:rows, :columns] = np.arange(rows*columns).reshape(rows, columns)
    return at.reshape(down, merge, across, merge).swapaxes(1, 2).reshape(-1, merge*merge)


# ---- the encoder -------------------------------------------------------------------------------------------------------
class Steps:
    """x has a row for every patch. A layer does not care which: rows, turns and windows can come in any order, if it is the same.
    What says where a patch is, start(), positions(), angles() and windows(), gives reading order.

    The names are those of rapidtt/vision_weights.py. Only that Reference has N.qkv, as the releases do, and not N.qk and N.v."""

    def __init__(self, v, rounded, size):
        """size: numbers of a head, with the zeros behind it."""
        self.v, self.size, self.keep = v, size, bf16 if rounded else (lambda x: x)

    def __call__(self, pixels):
        """[tokens, hidden]"""
        rows, columns = self.grid(pixels)
        order = self.order(rows, columns)
        for x in self.states(pixels, order):
            pass
        image = np.zeros((rows*columns+1, self.v.dim), 'f')                     # and the patch that a cell lacks
        image[order] = self.norm('last', x)
        return self.project(image[cells(rows, columns, self.v.merge)])

    def grid(self, pixels):
        return pixels.shape[0]//self.v.patch, pixels.shape[1]//self.v.patch

    def states(self, pixels, order=None):
        """x before the first layer and after every one. order: the numbers of the patches for the rows, None: reading order."""
        order, windows = slice(None) if order is None else order, self.windows(*self.grid(pixels))
        turns = [t[order] for t in self.angles(*self.grid(pixels))]
        windows = None if windows is None else windows[order]
        x = self.start(pixels)[order]
        yield x
        for i in range(self.v.layers):
            x = self.layer(i, x, turns, windows)
            yield x

    def start(self, pixels):
        """x before the first layer."""
        x = self.embed(patches(pixels, self.v.patch))
        if self.v.table:
            x = self.keep(x+self.positions(*self.grid(pixels)))
        return self.norm('first', x) if self.v.first_norm else x

    def embed(self, x):
        """x: patches()"""
        return self.linear('embed', x)

    def taps(self, rows, columns):
        """The rows of the table around the place of every patch [patches, 4], and how much the patch takes of each."""
        side, axes = self.v.table, []
        for n in (rows, columns):
            at = np.arange(n, dtype='f')
            at = at*(side-1)/max(n-1, 1) if self.v.corners else (at+.5)*side/n-.5
            low = np.floor(at)
            near, share = low.astype(int)[:, None]+[0, 1], np.stack([1-(at-low), at-low], 1)
            axes.append((near.clip(0, side-1), share*((near >= 0) & (near < side))))       # beyond the edges is nothing
        (down, a), (across, b) = axes
        return ((down[:, None, :, None]*side+across[None, :, None]).reshape(-1, 4), (a[:, None, :, None]*b[None, :, None]).reshape(-1, 4))

    def positions(self, rows, columns):
        """What the table adds to the patches [patches, dim]."""
        table = self.table()
        return self.keep(sum(table[i]*share[:, None] for i, share in zip(*(t.T for t in self.taps(rows, columns)))))

    def speeds(self):
        """Of the pairs that turn with the row of a patch, and of those that turn with its column."""
        v = self.v
        dims = v.dim//v.heads//(1 if v.alternate else 2)
        speed = 1/np.float32(v.theta)**(np.arange(0, dims, 2, dtype='f')/dims)
        return (speed[::2], speed[1::2]) if v.alternate else (speed, speed)

    def angles(self, rows, columns):
        """cos and sin of the turn of every pair of a head [patches, size/2]: the first pairs turn with the row, the next with the column,
        the zeros behind them not at all."""
        at = np.divmod(np.arange(rows*columns), columns)
        turns = np.concatenate([np.outer(n.astype('f'), speed) for n, speed in zip(at, self.speeds())], 1)
        turns = np.pad(turns, ((0, 0), (0, self.size//2-turns.shape[1])))
        return np.cos(turns), np.sin(turns)

    def windows(self, rows, columns):
        """The number of the window of every patch [patches]. None: the release has no windows."""
        at, side = np.arange(rows*columns), self.v.window
        return at//columns//side*columns+at % columns//side if side else None

    def norm(self, name, x):
        """name: first, N.norm1, N.norm2 or last."""
        (scale, bias), = self.weights(name)
        return self.keep(rms(x-x.mean(-1, keepdims=True) if self.v.norm == 'layer' else x, self.v.eps)*scale+bias)

    def turn(self, x, turns):
        """x: queries or keys [heads, rows, size]. apart: the two numbers of a pair are half a head apart. Otherwise they are neighbours."""
        (cos, sin), axis = turns, 2 if self.apart else 3
        a, b = np.moveaxis(x.reshape(*x.shape[:2], *((2, -1) if self.apart else (-1, 2))), axis, 0)
        return self.keep(np.stack([a*cos-b*sin, b*cos+a*sin], axis).reshape(x.shape))

    def attend(self, q, k, v, windows=None):
        """The attention itself: [rows, heads*size]. A row sees those with the same number in windows, None: all."""
        out, root, every = np.empty_like(v), np.float32((self.v.dim//self.v.heads)**-.5), np.arange(v.shape[1])
        parts = [every] if windows is None else [every[windows == n] for n in np.unique(windows)]

        def one(head):
            for seen in parts:
                keys, values = k[head, seen].T, v[head, seen]
                for asking in np.split(seen, range(AT_ONCE, len(seen), AT_ONCE)):
                    s = q[head, asking] @ keys*root
                    s = np.exp(s-s.max(-1, keepdims=True), out=s)
                    out[head, asking] = s @ values/s.sum(-1, keepdims=True)
        list(THREADS.map(one, range(len(q))))
        return self.keep(out.swapaxes(0, 1).reshape(len(every), -1))

    def attention(self, i, x, turns, windows=None):
        """Of layer i, from behind its norm1 to behind its matrix `out`."""
        q, k, v = self.qkv(i, x)
        x = self.attend(self.turn(q, turns), self.turn(k, turns), v, None if i in self.v.whole else windows)
        return self.linear(f'{i}.out', x)

    def activate(self, x, kind):
        """kind: as in Vision.activation and Vision.projection."""
        if kind == 'swiglu':
            gate, x = self.gates(x)
            return self.keep(self.keep(silu(gate))*x)
        return self.keep(by_rows({'gelu': gelu, 'gelu_tanh': gelu_tanh}[kind], x)) if kind else x

    def mlp(self, i, x):
        """Of layer i, from behind its norm2."""
        return self.linear(f'{i}.down', self.activate(self.linear(f'{i}.up', x), self.v.activation))

    def layer(self, i, x, turns, windows=None):
        x = self.keep(x+self.attention(i, self.norm(f'{i}.norm1', x), turns, windows))
        return self.keep(x+self.mlp(i, self.norm(f'{i}.norm2', x)))

    def project(self, x):
        """x: the patches of every token [tokens, merge*merge, dim], from behind the last norm. Returns [tokens, hidden]."""
        x = self.flat(x)
        for i, (_, activation) in enumerate(self.v.projection):
            x = self.activate(self.linear(f'join.{i}', x), activation)
        return x if self.v.final_eps is None else self.keep(rms(x, self.v.final_eps))


class Converted(Steps):
    """With the weights and in the order of the cards."""

    def __init__(self, tensors, v, rounded=False):
        """tensors: from vision_weights.tensors(), or a mapping with the same."""
        super().__init__(v, rounded, head(v))
        self.w, self.apart = tensors if hasattr(tensors, 'keys') else dict(tensors), v.scaling == 'deepseek'

    def weights(self, name):
        return [(self.w[name], self.w.get(name+'.bias', 0))]

    def table(self):
        return self.w['table']

    def linear(self, name, x):
        """A matrix and its bias."""
        (w, bias), = self.weights(name)
        return self.keep(by_rows(lambda x: x @ w+bias, x))

    def order(self, rows, columns):
        """The patches of a token side by side."""
        at = cells(rows, columns, self.v.merge)
        return at[at < rows*columns]

    def qk(self, i, x):
        """The queries and the keys [2, heads, rows, size] of layer i before they turn. x: from behind its norm1."""
        return self.linear(f'{i}.qk', x).reshape(len(x), self.v.heads, 2, self.size).transpose(2, 1, 0, 3)

    def values(self, i, x):
        """[heads, rows, size]"""
        return self.linear(f'{i}.v', x).reshape(len(x), self.v.heads, self.size).swapaxes(0, 1)

    def qkv(self, i, x):
        return *self.qk(i, x), self.values(i, x)

    def gates(self, x):
        """The two factors of swiglu: they come in turns, a tile of each."""
        return x.reshape(len(x), -1, 2, TILE).transpose(2, 0, 1, 3).reshape(2, len(x), -1)

    def flat(self, x):
        """One patch behind the other."""
        return x.reshape(len(x), -1)


# ---- the releases ------------------------------------------------------------------------------------------------------
class Reference(Steps):
    """With the official weights. Which release it is says v.scaling."""
    apart = True

    def __new__(cls, release, v=VISION, rounded=True):
        return super().__new__(KINDS[v.scaling])

    def __init__(self, release, v=VISION, rounded=True):
        """release(name): a weight in FP32."""
        super().__init__(v, rounded, v.dim//v.heads)
        self.release = release

    @classmethod
    def official(cls, name):
        """The names in the release, and whether these weights have a bias. If there are several, their outputs stand side by side."""
        layer, _, part = name.rpartition('.')
        if layer == 'join':
            return [cls.names['join'].split()[int(part)]], 'join' in cls.biased.split()
        return [(layer and cls.layer_name.format(layer))+n for n in cls.names[part].split()], part in cls.biased.split()

    def weights(self, name):
        names, biased = self.official(name)
        return [(self.release(n+'.weight'), self.release(n+'.bias') if biased else 0) for n in names]

    def table(self):
        return self.release(self.names['table']+'.weight')

    def linear(self, name, x):
        """A matrix and its bias."""
        weights = [(w.reshape(len(w), -1).T, bias) for w, bias in self.weights(name)]
        return self.keep(by_rows(lambda x: np.concatenate([x @ w+bias for w, bias in weights], 1), x))

    def order(self, rows, columns):
        return np.arange(rows*columns)

    def qkv(self, i, x):
        """Queries, keys and values [3, heads, rows, size] of layer i before they turn. x: from behind its norm1."""
        return self.linear(f'{i}.qkv', x).reshape(len(x), 3, self.v.heads, self.size).transpose(1, 2, 0, 3)

    def gates(self, x):
        """The two factors of swiglu."""
        return np.split(x, 2, 1)

    def flat(self, x):
        """The first number of every patch, then the second..."""
        return x.swapaxes(1, 2).reshape(len(x), -1)


class DeepSeek(Reference):
    layer_name = 'vision.blocks.{}.'
    names = dict(embed='vision.patch_embed.proj', norm1='norm1', qkv='attn.wqkv', out='attn.wo', norm2='norm2', up='mlp.w1', down='mlp.w2',
                 last='vision.norm', join='aligner.w1 aligner.w2')
    biased = 'embed qkv out join'

    @staticmethod
    def patch(p):
        """What the first matrix takes."""
        return 3*p*p,


class Qwen(Reference):
    layer_name = 'model.visual.blocks.{}.'
    names = dict(embed='model.visual.patch_embed.proj', table='model.visual.pos_embed', norm1='norm1', qkv='attn.qkv', out='attn.proj',
                 norm2='norm2', up='mlp.linear_fc1', down='mlp.linear_fc2', last='model.visual.merger.norm',
                 join='model.visual.merger.linear_fc1 model.visual.merger.linear_fc2')
    biased = 'embed norm1 qkv out norm2 up down last join'

    @staticmethod
    def patch(p):
        return 3, 2, p, p

    def embed(self, x):
        """An image is a film of two frames, here for each color."""
        return super().embed(x.reshape(len(x), 3, 1, -1).repeat(2, 2).reshape(len(x), -1))

    def flat(self, x):
        """One patch behind the other."""
        return x.reshape(len(x), -1)


class Mistral(Reference):
    apart = False
    layer_name = 'vision_encoder.transformer.layers.{}.'
    names = dict(embed='vision_encoder.patch_conv', first='vision_encoder.ln_pre', norm1='attention_norm',
                 qkv='attention.wq attention.wk attention.wv', out='attention.wo', norm2='ffn_norm', up='feed_forward.w1 feed_forward.w3',
                 down='feed_forward.w2', last='pre_mm_projector_norm',
                 join='patch_merger.merging_layer vision_language_adapter.w_in vision_language_adapter.w_out')
    biased = ''

    @staticmethod
    def patch(p):
        return 3, p, p


class Muse(Reference):
    layer_name = 'model.vision_tower.layers.{}.'
    names = dict(embed='model.vision_tower.patch_embedder.patch_embedding', table='model.vision_tower.patch_embedder.position_embedding_table',
                 first='model.vision_tower.ln_pre', norm1='norm1', qkv='attn.q_proj attn.k_proj attn.v_proj', out='attn.proj', norm2='norm2',
                 up='mlp.fc1', down='mlp.fc2', last='model.vision_tower.ln_post',
                 join='model.vision_adapter.fc1 model.vision_adapter.fc2 model.vision_projection')
    biased = 'first norm1 qkv out norm2 up down last'

    @staticmethod
    def patch(p):
        return 2*3*p*p,

    def embed(self, x):
        """An image is a film of two frames."""
        return super().embed(np.tile(x, 2))

    def angles(self, rows, columns):
        """The first pairs turn with the column, the others with the row, and both count from 1. The release rounds cos and sin."""
        row, column = np.divmod(np.arange(rows*columns), columns)
        turns = np.concatenate([np.outer(n.astype('f')+1, speed) for n, speed in zip((column, row), self.speeds())], 1)
        return self.keep(np.cos(turns)), self.keep(np.sin(turns))


KINDS = dict(deepseek=DeepSeek, qwen=Qwen, mistral=Mistral, muse=Muse)


def shapes(v=VISION, hidden=MODEL.hidden):
    """Every weight of the release and its shape. hidden: of the model."""
    d, kind, out = v.dim, KINDS[v.scaling], {}

    def add(name, outputs, *inputs):
        names, biased = kind.official(name)
        for n in names:
            out[n+'.weight'] = outputs//len(names), *inputs
            if biased:
                out[n+'.bias'] = outputs//len(names),
    add('embed', d, *kind.patch(v.patch))
    if v.table:
        add('table', v.table**2, d)
    if v.first_norm:
        add('first', d)
    for i in range(v.layers):
        add(f'{i}.norm1', d), add(f'{i}.qkv', 3*d, d), add(f'{i}.out', d, d)
        add(f'{i}.norm2', d), add(f'{i}.up', v.inner*(2 if v.activation == 'swiglu' else 1), d), add(f'{i}.down', d, v.inner)
    add('last', d)
    inputs = d*v.merge**2
    for i, (n, _) in enumerate(v.projection):
        outputs = hidden if n == v.projection[-1][0] else n
        add(f'join.{i}', outputs, inputs)
        inputs = outputs
    return out | (dict.fromkeys(('image_start', 'image_end', 'image_newline'), (hidden,)) if v.scaling == 'deepseek' else {})


class Release(dict):
    """The weights of a release in FP32 by their official names, as vision_weights.tensors() and Reference take them."""
    __call__ = dict.__getitem__

    @classmethod
    def random(cls, v, hidden, seed=0):
        """In BF16, so large that every part of the encoder shows in the result."""
        rng = np.random.default_rng(seed)
        return cls({n: bf16(rng.normal(n.endswith('.weight'), .2, s) if len(s) == 1 else rng.normal(0, prod(s[1:])**-.5, s))
                    for n, s in shapes(v, hidden).items()})
