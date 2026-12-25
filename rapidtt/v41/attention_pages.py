"""Pages of the three attention projections in the target's row order, packed here from the official E4M3 weights and
their UE8M0 scales, one for 32x32 values (release_weights.py)."""
import numpy as np

from ..spec import MODEL
from .draft_weights import _E4M3FN, _UE8M0
from .release_weights import Tensor
from .weight_stream import OUTPUT, QKV, pack


ROLES = {'attn_q_b.weight': ('wq_b', QKV[1][:2]),
         'attn_output_a.weight': ('wo_a', OUTPUT[0][:2]),
         'attn_output_b.weight': ('wo_b', OUTPUT[1][:2])}


def _array(x, name, shape, dtype='u1'):
    if x.dtype != dtype or x.shape != shape:
        raise ValueError(f'invalid attention_pages array: {name}')
    return x


class Layer:
    def __init__(self, layer, gamma, src):
        self.layer = layer
        norm = src.specs.get(f'blk.{layer}.attn_q_a_norm.weight')
        if norm is None or norm['op'] != 'widen':
            raise ValueError(f'missing official q_norm for layer {layer}')
        raw = _array(src.member(norm['src'][0]), 'q_norm', (MODEL.attention.q_rank,), '<u2')
        self.gamma = (raw.astype('I') << 16).view('f')
        if not np.isfinite(self.gamma).all() or not np.array_equal(self.gamma, gamma):
            raise ValueError(f'attention_pages gamma mismatch: layer {layer}')
        self.inputs = {}
        for role, (key, (n, k)) in ROLES.items():
            name = f'blk.{layer}.{role}'
            spec = src.specs.get(name)
            if spec is None or spec['op'] != 'fp8' or spec['block'] != [32, 32]:
                raise ValueError(f'missing official FP8 source for {name}')
            self.inputs[name] = (_array(src.member(spec['src'][0]), name, (n, k)),
                                 _array(src.member(spec['src'][1]), name + ' scale', (n//32, k//32)))

    def pages(self, tensor):
        weight, scale = self.inputs[tensor.name]
        if tensor.shape != weight.shape:
            raise ValueError(f'wrong target shape: {tensor.name}')
        # One UE8M0 multiplier per 32x32 block. Bound the temporary FP32 matrix.
        n, k = tensor.shape
        raw = np.empty((n, k), np.uint16)
        for i in range(0, n, 512):
            values = _E4M3FN[weight[i:i+512]]
            blocks = values.reshape(-1, 32, k//32, 32)
            blocks *= _UE8M0[scale[i//32:(i+512)//32]][:, None, :, None]
            if not np.isfinite(values).all() or (values.view('I') & 65535).any():
                raise ValueError(f'nonfinite or inexact BF16 source: {tensor.name}')
            raw[i:i+512] = values.view('I') >> 16
        # Unfolded values are exact BF16. Let pack fold Q_a gamma and round once.
        columns = self.gamma if tensor.name == f'blk.{self.layer}.attn_q_b.weight' else None
        buf = pack(Tensor(tensor.name, tensor.shape, 30), raw, columns)
        if columns is not None and ((buf.view('H') & 0x7f80) == 0x7f80).any():
            raise ValueError(f'nonfinite folded projection: {tensor.name}')
        return buf
