"""As much of TT-NN as the encoder of images needs, in NumPy and FP32, on one card or more. It refuses what a card would do slowly."""
from types import SimpleNamespace as NS
from weakref import WeakSet

import numpy as np

from rapidtt.nn import cards
from tests.vision_reference import gelu, gelu_tanh, widen

TILE = 32
BYTES = dict(bfloat16=2048, bfloat8_b=1088)         # of a tile


class Tensor:
    """Like a tensor on the cards: `parts` has an array for each. Card.bytes counts what is made here with a format: the weights."""
    alive = WeakSet()

    def __init__(self, a, dtype, card=None, layout='tile'):
        self.parts, self.dtype, self.layout = a if isinstance(a, list) else [a], dtype, layout
        self.shape = self.parts[0].shape
        self.alive.add(self)
        if card:
            tiles = -(-a.shape[-2]//TILE)*-(-a.shape[-1]//TILE)*int(np.prod(a.shape[:-2]))
            card.bytes += -(-tiles//8)*8*BYTES[dtype]

    def to(self, card):
        return self

    def cpu(self):
        return self

    def to_numpy(self):
        return self.parts[0]


def memory(a):
    """The array whose memory this one uses."""
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


class Card:
    bytes = 0

    def __init__(self, n=1):
        self.n = n

    def arch(self):
        return 'blackhole'

    def compute_with_storage_grid_size(self):
        return NS(x=11, y=10)


class Cards(cards.Cards):
    """nn/cards.py with these, as the first host of so many has them."""
    first = 0

    def __init__(self, n=1, hosts=1):
        self.n, self.hosts, self.per_host = n, hosts, n//hosts
        self.shape, self.tt, self.mesh = cards.MESHES[1, n][0], ttnn, Card(n)
        self.grid = self.mesh.compute_with_storage_grid_size()

    def record(self):
        """Now others record their programs: what is free may be used by them from here on."""
        self.taken = {id(m): m for t in Tensor.alive for m in map(memory, t.parts)}

    def others(self):
        """The programs that others have recorded run."""
        for t in list(Tensor.alive):
            for a in t.parts:
                if id(memory(a)) not in self.taken:
                    a.fill(7)

    def put(self, a, format):
        return Tensor(a, format, self.mesh)

    def load(self, weights, name):
        return Tensor(weights.values(name)[None, None], None)

    def fill(self, tensor, a):
        for part in tensor.parts:
            part[...] = a

    def read(self, x):
        return x.parts


def values(f, dtype='bfloat16'):
    """An operation on FP32 values, card by card, whatever format the encoder asks for. dtype: what it says that it gives."""
    def value(x, card):
        if isinstance(x, list):
            return [value(t, card) for t in x]
        return x.parts[card % len(x.parts)] if isinstance(x, Tensor) else x

    def operation(*tensors, **kw):
        for name in ('compute_kernel_config', 'program_config', 'config', 'dtype', 'layout'):
            kw.pop(name, None)
        given = [t for x in (*tensors, *kw.values()) for t in (x if isinstance(x, list) else [x]) if isinstance(t, Tensor)]
        out = [f(*(value(x, card) for x in tensors), **{k: value(v, card) for k, v in kw.items()})
               for card in range(max(len(t.parts) for t in given))]
        return [Tensor([*a], dtype) for a in zip(*out)] if isinstance(out[0], (list, tuple)) else Tensor(out, dtype)
    return operation


def product(x, w, bias_tensor=None, fuse_swiglu=False):
    y = x @ w[0, 0]
    if bias_tensor is not None:
        y = y+bias_tensor[0, 0]
    if fuse_swiglu:
        gate, up = np.moveaxis(y.reshape(*y.shape[:-1], -1, 2, TILE), -2, 0)
        y = (gate/(1+np.exp(-gate))*up).reshape(*y.shape[:-1], -1)
    return y


def heads(x, num_heads, **_):
    return x.reshape(x.shape[2], num_heads, -1).swapaxes(0, 1)[None]


def rotate(x, cos, sin):
    a, b = np.split(x, 2, -1)
    return x*cos+np.concatenate([-b, a], -1)*sin


def rotate_pairs(x, cos, sin, swap, is_decode_mode):
    return x*cos+(x.reshape(-1, TILE) @ swap[0, 0]).reshape(x.shape)*sin


def attention(q, k, v, is_causal, cu_window_seqlens, output_concat_heads, windowed_q_token_offset=0, windowed_q_token_offset_tensor=None,
              scale=None):
    n = q.shape[2]
    if windowed_q_token_offset_tensor is not None:
        windowed_q_token_offset = int(windowed_q_token_offset_tensor.item())
    if is_causal or not output_concat_heads or windowed_q_token_offset % TILE or windowed_q_token_offset+n > k.shape[2]:
        raise ValueError('not what the encoder should ask for')
    out, at = np.full_like(q, np.nan), np.arange(n)+windowed_q_token_offset
    for low, high in zip(cu_window_seqlens, cu_window_seqlens[1:]):
        inside = (at >= low) & (at < high)
        partly = [i for i, count in enumerate(inside.reshape(-1, TILE).sum(1)) if count not in (0, TILE)]
        if partly and (partly != [0] or high > at[-1]+1):
            raise ValueError('queries of one tile in two windows, and one of the two goes on behind them')
        s = q[:, :, inside] @ k[:, :, low:high].swapaxes(-1, -2)*(scale or q.shape[-1]**-.5)
        s = np.exp(s-s.max(-1, keepdims=True, initial=-np.inf))
        out[:, :, inside] = s @ v[:, :, low:high]/s.sum(-1, keepdims=True)
    return out[0].swapaxes(0, 1).reshape(1, 1, n, -1)


gathered = set()                                    # what all_gather() has had: TT-NN builds a program for every shape, and everybody waits meanwhile


def all_gather(x, dim, cluster_axis):
    """Along the rows (1) or the columns (0) of the mesh."""
    gathered.add((x.shape, x.dtype, dim, cluster_axis))
    numbers, out = np.arange(len(x.parts)).reshape(cards.MESHES[1, len(x.parts)][0]), list(x.parts)
    for line in numbers if cluster_axis else numbers.T:
        whole = np.concatenate([x.parts[i] for i in line], dim)
        for i in line:
            out[i] = whole
    return Tensor(out, x.dtype)


def from_bytes(data, spec):
    a = data.view('<u4' if spec.dtype == 'uint32' else '<u2')
    if spec.layout == 'tile':                       # four faces in each
        down, across = (n//TILE for n in spec.shape[-2:])
        a = a.reshape(-1, across, 2, 2, TILE//2, TILE//2).transpose(0, 2, 4, 1, 3, 5)
    a = a.reshape(spec.shape)
    t = Tensor(widen(a) if spec.dtype == 'bfloat16' else a.copy(), spec.dtype, layout=spec.layout)
    t.host = [data]
    return t


def from_shards(tensors, shape):
    t = Tensor([t.parts[0] for t in tensors], tensors[0].dtype, layout=tensors[0].layout)
    t.host = [t.host[0] for t in tensors]
    return t


def to_host(x, y, blocking=True):
    """Into the bytes of which y was made."""
    if (x.shape, x.dtype) != (y.shape, y.dtype):
        raise ValueError(f'{x.shape} does not fit into {y.shape}')
    for part, data in zip(x.parts, y.host, strict=True):
        data[...] = part.view(np.uint8).ravel()


def allocate(spec, card):
    return Tensor([np.full(spec.shape, 7, dict(uint32='<u4', uint16='<u2').get(spec.dtype, 'f')) for _ in range(card.n)], spec.dtype, layout=spec.layout)


def view(x, shape, dtype, check_slices=True):
    """Another shape of the same memory, from its beginning on."""
    tiles, room = (int(np.prod(s))//TILE**2 for s in (shape, x.shape))
    if x.layout != 'tile' or room//x.shape[0] % 8 or tiles > room or check_slices:
        raise ValueError(f'no view of {x.shape} as {shape}')
    return Tensor([a.reshape(-1)[:tiles*TILE**2].reshape(shape) for a in x.parts], dtype)


def copy(x, y):
    if (x.shape, x.layout) != (y.shape, y.layout):
        raise ValueError(f'{x.shape} does not fit into {y.shape}')
    for i, a in enumerate(y.parts):
        a[...] = x.parts[i % len(x.parts)]
    return y


def to_layout(x, layout):
    return Tensor([a.copy() for a in x.parts], x.dtype, layout=layout)


def bits(x, dtype):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) >> 16).astype('<u2')


def config(**kw):
    return NS(**kw)


def norm(x, epsilon, weight=1, bias=0):
    return x/np.sqrt(np.square(x).mean(-1, keepdims=True)+epsilon)*weight+bias


ttnn = NS(
    bfloat16='bfloat16', bfloat8_b='bfloat8_b', uint16='uint16', uint32='uint32', TILE_LAYOUT='tile', ROW_MAJOR_LAYOUT='rows',
    MathFidelity=NS(HiFi2=2, HiFi3=3, HiFi4=4), init_device_compute_kernel_config=lambda arch, **kw: NS(**kw),
    SDPAProgramConfig=config, MinimalMatmulConfig=config, Shape=tuple, MeshShape=lambda *shape: shape, Tensor=Tensor,
    BufferType=NS(DRAM='dram'), TensorSpec=lambda shape, dtype, layout, buffer_type=None: NS(shape=shape, dtype=dtype, layout=layout),
    host_tensor_from_bytes=from_bytes, from_host_shards=from_shards, copy_device_to_host_tensor=to_host, allocate_tensor_on_device=allocate,
    copy=copy, copy_host_to_device_tensor=copy, all_gather=all_gather, distributed_context_barrier=lambda: None, synchronize_device=lambda mesh: None, to_layout=to_layout,
    typecast=values(lambda x, _: x.copy()),
    bitcast=values(bits, 'uint16'), reshape=values(np.reshape), add=values(np.add), add_=lambda x, y: copy(ttnn.add(x, y), x),
    multiply=values(np.multiply), slice=values(lambda x, first, last: x[tuple(map(slice, first, last))].copy()),
    embedding=values(lambda i, table: table[0, 0, i[0]][None]), concat=values(lambda tensors, dim: np.concatenate(tensors, dim)),
    GeluVariant=NS(Tanh='tanh'), gelu=values(lambda x, variant=None, fast_and_approximate_mode=False: gelu_tanh(x) if variant else gelu(x)),
    rms_norm=values(norm), layer_norm=values(lambda x, **kw: norm(x-x.mean(-1, keepdims=True), **kw)),
    transformer=NS(scaled_dot_product_attention=values(attention)),
    experimental=NS(alias_view=view, minimal_matmul=values(product), fast_reduce_nc=values(lambda x, dims: x.sum(tuple(dims), keepdims=True)),
                    nlp_create_qkv_heads=lambda x, **kw: [values(heads)(x, **kw), None, None],
                    nlp_create_q_heads_split=values(lambda x, split_head_dim, **kw: np.split(heads(x, **kw), 2, -1)),
                    rotary_embedding_hf=values(rotate), rotary_embedding_llama=values(rotate_pairs)))


def noted(calls, space=ttnn):
    """The same TT-NN, which writes down the name of every operation on the cards."""
    def note(name, f):
        def operation(*args, **kw):
            calls.append(name)
            return f(*args, **kw)
        return operation
    settings = 'init_device_compute_kernel_config', 'SDPAProgramConfig', 'MinimalMatmulConfig', 'Shape', 'MeshShape', 'TensorSpec'
    return NS(**{name: noted(calls, f) if name in ('transformer', 'experimental') else note(name, f) if callable(f) and name not in settings else f
                 for name, f in vars(space).items()})
