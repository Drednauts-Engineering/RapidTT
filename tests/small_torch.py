"""As much of torch as the image code of the release needs, in NumPy, so that a test can run that code itself."""
import importlib.util
from math import erf
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from tests.vision_reference import bf16

FLOAT, BFLOAT16 = 'float32', 'bfloat16'
SAME = dict(view=np.ndarray.reshape, reshape=np.ndarray.reshape, unsqueeze=np.expand_dims, squeeze=np.squeeze, transpose=np.swapaxes,
            permute=lambda a, *order: a.transpose(order), expand=lambda a, *shape: np.broadcast_to(a, shape), cos=np.cos, sin=np.sin,
            flatten=lambda a, first: a.reshape(*a.shape[:first], -1), square=np.square,
            mean=lambda a, dim, keepdim: a.mean(dim, keepdims=keepdim))


class Tensor:
    """FP32 values, or such as BF16 has."""
    def __init__(self, a, dtype=FLOAT):
        self.a, self.dtype = bf16(a) if dtype == BFLOAT16 else np.asarray(a, 'f'), dtype

    def __getattr__(self, name):
        return lambda *args, **kw: Tensor(SAME[name](self.a, *args, **kw), self.dtype)

    def to(self, dtype):
        return Tensor(self.a, dtype)

    def float(self):
        return Tensor(self.a)

    def size(self, dim):
        return self.a.shape[dim]

    def chunk(self, n, dim):
        return [Tensor(a, self.dtype) for a in np.split(self.a, n, dim)]


def _operator(f):
    def apply(x, y):
        both = [t for t in (x, y) if isinstance(t, Tensor)]
        return Tensor(f(*(getattr(t, 'a', t) for t in (x, y))), FLOAT if FLOAT in [t.dtype for t in both] else BFLOAT16)
    return apply


for name, f in dict(add=np.add, sub=np.subtract, mul=np.multiply, truediv=np.divide, pow=np.power).items():
    setattr(Tensor, f'__{name}__', _operator(f))
    setattr(Tensor, f'__r{name}__', _operator(lambda x, y, f=f: f(y, x)))


class Module:
    def __call__(self, *args):
        return self.forward(*args)


class Linear(Module):
    def __init__(self, inputs, outputs, bias=True):
        self.weight, self.bias = None, None

    def forward(self, x):
        y = x.a @ self.weight.a.T
        return Tensor(y if self.bias is None else y+self.bias.a, x.dtype)


def attention(q, k, v):
    s = q.a.astype('d') @ k.a.swapaxes(-1, -2)/q.a.shape[-1]**.5
    s = np.exp(s-s.max(-1, keepdims=True))
    return Tensor(s @ v.a/s.sum(-1, keepdims=True), q.dtype)


def unfold(x, r, stride):
    n, c, h, w = x.a.shape
    a = np.stack([x.a[:, :, i:i+r, j:j+r].reshape(n, -1) for i in range(0, h, stride) for j in range(0, w, stride)], -1)
    return Tensor(a, x.dtype)


def gelu(x):
    return Tensor(x.a*(1+np.vectorize(erf)(x.a.astype('d')/2**.5))/2, x.dtype)


def pad(x, sides):
    left, right, top, bottom = sides
    return Tensor(np.pad(x.a, ((0, 0), (top, bottom), (left, right))), x.dtype)


def load(path, **others):
    """A module of the release. others: what else it imports."""
    torch, nn, functional = (ModuleType(n) for n in ('torch', 'torch.nn', 'torch.nn.functional'))
    vars(torch).update(
        Tensor=Tensor, float32=FLOAT, bfloat16=BFLOAT16, nn=nn, from_numpy=Tensor, rsqrt=lambda x: Tensor(1/np.sqrt(x.a)),
        arange=lambda *a, dtype=None: Tensor(np.arange(*a)), ones=lambda n, dtype: Tensor(np.ones(n)),
        stack=lambda ts, dim: Tensor(np.stack([t.a for t in ts], dim)), cat=lambda ts, dim: Tensor(np.concatenate([t.a for t in ts], dim)))
    vars(nn).update(Module=Module, Linear=Linear, Parameter=lambda x: x, ModuleList=list, functional=functional)
    vars(functional).update(scaled_dot_product_attention=attention, unfold=unfold, gelu=gelu, pad=pad,
                            silu=lambda x: Tensor(x.a/(1+np.exp(-x.a)), x.dtype))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': torch, 'torch.nn': nn, 'torch.nn.functional': functional, path.stem: module,
                                  **{n: NS(**m) for n, m in others.items()}}):
        spec.loader.exec_module(module)
    return module
