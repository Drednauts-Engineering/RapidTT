"""As much of vLLM as its encoders of images need, in PyTorch alone, so that a check can run their code itself."""
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import spec_from_file_location
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


def fill(param, value):
    if param.shape != value.shape:
        raise ValueError(f'{tuple(value.shape)} for {tuple(param.shape)}')
    param.data.copy_(value)


class Linear(nn.Module):
    """On one card every linear layer is this. parts: the shares of its outputs that come from the disk one by one. pair: it returns its bias, too."""
    def __init__(self, inputs, outputs, bias, parts=None, pair=True):
        super().__init__()
        self.pair = pair
        self.weight = nn.Parameter(torch.full((outputs, inputs), torch.nan))
        self.bias = nn.Parameter(torch.full((outputs,), torch.nan)) if bias else None

        def load(param, value, part=None):
            part = getattr(value, 'shard_id', part)
            fill(param if part is None else param.data.chunk(len(parts))[parts.index(part)], value)
        for p in self.parameters():
            p.weight_loader = load

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        return (y, None) if self.pair else y


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight, self.variance_epsilon = nn.Parameter(torch.full((hidden_size,), torch.nan)), eps

    def forward(self, x):
        y = x.float()
        return (y*torch.rsqrt(y.square().mean(-1, keepdim=True)+self.variance_epsilon)*self.weight).to(x.dtype)


class SiluAndMul(nn.Module):
    def forward(self, x):
        gate, x = x.chunk(2, -1)
        return F.silu(gate)*x


class ApplyRotaryEmb(nn.Module):
    def __init__(self, enforce_enable, is_neox_style, enable_fp32_compute):
        super().__init__()
        assert is_neox_style and enable_fp32_compute

    def forward(self, x, cos, sin):
        """x [..., rows, heads, size], cos and sin [rows, size/2]"""
        (a, b), cos, sin = x.float().chunk(2, -1), cos[:, None], sin[:, None]
        return torch.cat([a*cos-b*sin, b*cos+a*sin], -1).to(x.dtype)


class MMEncoderAttention(nn.Module):
    attn_backend = maybe_compute_seq_lens = compute_max_seqlen = None

    def __init__(self, num_heads, head_size, prefix, scale=None):
        super().__init__()

    def forward(self, query, key, value, cu_seqlens, max_seqlen, sequence_lengths):
        """[1, rows, heads, size]. cu_seqlens: where the parts of the rows begin that attend to themselves, and the end."""
        parts = zip(*(t.transpose(1, 2).split(cu_seqlens.diff().tolist(), 2) for t in (query, key, value)))
        return torch.cat([F.scaled_dot_product_attention(*p) for p in parts], 2).transpose(1, 2)

    def maybe_compute_seq_lens(backend, cu_seqlens, device):
        return None

    def compute_max_seqlen(backend, cu_seqlens):
        return int(max(cu_seqlens[1:]-cu_seqlens[:-1]))

    def maybe_recompute_cu_seqlens(backend, cu_seqlens, *_, **kw):
        return torch.from_numpy(cu_seqlens)


PARTS = dict(
    MergedColumnParallelLinear=lambda input_size, output_sizes, bias, **_: Linear(input_size, sum(output_sizes), bias, [0, 1]),
    QKVParallelLinear=lambda hidden_size, head_size, total_num_heads, bias, **_: Linear(hidden_size, 3*head_size*total_num_heads, bias, 'qkv'),
    ColumnParallelLinear=lambda inputs, outputs, bias, **_: Linear(inputs, outputs, bias),
    RowParallelLinear=lambda input_size, output_size, bias, **_: Linear(input_size, output_size, bias),
    ReplicatedLinear=lambda inputs, outputs, bias, return_bias: Linear(inputs, outputs, bias, pair=return_bias),
    Conv2dLayer=nn.Conv2d, RMSNorm=RMSNorm, SiluAndMul=SiluAndMul, ApplyRotaryEmb=ApplyRotaryEmb, MMEncoderAttention=MMEncoderAttention,
    maybe_fused_act_quant=lambda activation, x, linear: activation(x), default_weight_loader=fill,
    get_tensor_model_parallel_world_size=lambda: 1, divide=lambda a, b: a//b, is_vit_use_data_parallel=lambda *_: False,
    get_fp8_padded_hidden_size=lambda *_: None, async_tensor_h2d=lambda a, device: torch.from_numpy(a))


class Unused(type):
    """The type of what stands for the rest of vLLM: classes to inherit from, to make things of, and to decorate with."""
    def __getattr__(cls, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return cls

    def __getitem__(cls, _):
        return cls


class Module(ModuleType):
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return PARTS.get(name) or Unused(name, (), dict(__init__=lambda self, *_, **kw: None, __call__=lambda self, x: x, debug=lambda *_: None))


def load(path):
    """path: of a file in vllm/model_executor/models."""
    at = 'vllm.model_executor.models.'

    class Finder:
        create_module = staticmethod(lambda spec: Module(spec.name))
        exec_module = staticmethod(lambda module: None)

        @classmethod
        def find_spec(cls, name, *_):
            if name in (at+path.stem, at+'utils'):          # utils: how the names of weights change
                return spec_from_file_location(name, path.with_name(name.removeprefix(at)+'.py'))
            return ModuleSpec(name, cls, is_package=True) if name.split('.')[0] == 'vllm' else None
    with patch.object(sys, 'meta_path', [Finder, *sys.meta_path]):
        try:
            return import_module(at+path.stem)
        finally:
            for name in [n for n in sys.modules if n.split('.')[0] == 'vllm']:
                del sys.modules[name]
