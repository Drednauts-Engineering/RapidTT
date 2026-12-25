"""The tensors of the draft model, from three shards of the official release."""
from contextlib import ExitStack
import hashlib
import json
import math
import mmap
import struct

import numpy as np

_STORAGE = {'F32': '<f4', 'BF16': '<u2', 'I8': 'u1', 'F8_E4M3': 'u1', 'F8_E8M0': 'u1'}


def _signed(magnitudes):
    return np.array([s * x for s in (1., -1.) for x in magnitudes], np.float32)


_E2M1 = _signed([0, .5, 1, 1.5, 2, 3, 4, 6])
_BYTE = np.arange(256)
# I8 stores adjacent K values: even in the low nibble, odd in the high nibble.
_FP4 = np.column_stack((_E2M1[_BYTE & 15], _E2M1[_BYTE >> 4]))
_E4M3FN = _signed([m / 512 for m in range(8)] +
                  [(1 + (i % 8) / 8) * 2**(i // 8 - 7) for i in range(8, 127)] + [np.nan])
_UE8M0 = np.array([2.**(i - 127) for i in range(255)] + [np.nan], np.float32)


def _directory(data, layer):
    base = 8 + struct.unpack_from('<Q', data)[0]
    header = json.loads(data[8:base])
    prefix = f'mtp.{layer}.'
    entries = {}
    end = 0
    for name, spec in sorted(header.items(), key=lambda pair: pair[1]['data_offsets'][0]):
        kind, shape = spec['dtype'], tuple(spec['shape'])
        start, stop = spec['data_offsets']
        if (not name.startswith(prefix) or kind not in _STORAGE
                or len(shape) not in (1, 2) or any(type(n) is not int or n <= 0 for n in shape)
                or start != end or stop - start != math.prod(shape) * np.dtype(_STORAGE[kind]).itemsize):
            raise ValueError(f'invalid draft tensor {name}')
        if kind in ('I8', 'F8_E4M3'):
            scale = header.get(name.removesuffix('.weight') + '.scale', {})
            # Blocks in stored bytes: FP4 has two values per byte, FP8 one.
            height, width = (1, 16) if kind == 'I8' else (32, 32)
            if (not name.endswith('.weight') or (kind == 'I8') != ('.ffn.experts.' in name)
                    or len(shape) != 2 or shape[0] % height or shape[1] % width
                    or scale.get('dtype') != 'F8_E8M0'
                    or scale.get('shape') != [shape[0] // height, shape[1] // width]):
                raise ValueError(f'invalid quantized weight or scale for {name}')
        entries[name] = data, base + start, kind, shape
        end = stop
    if base + end != len(data):
        raise ValueError(f'inconsistent draft shard length for {prefix}')
    return entries


class DraftWeights:
    def __init__(self, store):
        """store: official.Store. Its manifest pins the shards."""
        self._entries = {}
        with ExitStack() as maps:
            for layer, shard in enumerate(store.draft):
                path = store.place.file(shard['file'], shard['size'])
                with path.open('rb') as f:
                    data = maps.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                # Authenticate the exact keys, shapes and payload before parsing any offsets.
                if hashlib.sha256(data).hexdigest() != shard['sha256']:
                    raise ValueError(f'SHA256 mismatch for {path}')
                self._entries.update(_directory(data, layer))
            self._maps = maps.pop_all()

    def close(self):
        self._maps.close()
        self._entries.clear()

    def tensor(self, name):
        """Decode one tensor into contiguous FP32 storage independent of the maps."""
        if not self._entries:
            raise ValueError('draft weights closed')
        data, start, kind, shape = self._entries[name]
        raw = np.frombuffer(data, _STORAGE[kind], math.prod(shape), start).reshape(shape)
        if kind == 'F32':
            return raw.astype(np.float32)
        if kind == 'BF16':
            return (raw.astype(np.uint32) << 16).view(np.float32)
        if kind == 'F8_E8M0':
            return _UE8M0[raw]
        scales = self.tensor(name.removesuffix('.weight') + '.scale')
        if kind == 'I8':
            values = _FP4[raw].reshape(shape[0], -1)
        else:
            values = _E4M3FN[raw]
        blocks = values.reshape(scales.shape[0], -1, scales.shape[1], 32)
        blocks *= scales[:, None, :, None]
        return values
