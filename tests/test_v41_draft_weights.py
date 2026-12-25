import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import ACTIVE, MACHINE
from rapidtt.spec.machine import Place
from rapidtt.v41.draft_weights import DraftWeights
from rapidtt.v41.release_weights import Store

RELEASE = Path(MACHINE.releases[ACTIVE['model']])


def shard(*tensors):
    header, payload = {}, bytearray()
    for name, kind, shape, data in tensors:
        start = len(payload)
        payload.extend(data)
        header[name] = dict(dtype=kind, shape=shape, data_offsets=[start, len(payload)])
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw + payload


class DraftWeightTests(unittest.TestCase):
    def files(self, *shards):
        """A store whose release has these shards."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pins = []
        for i, data in enumerate(shards):
            name = f'{i}.safetensors'
            (root / name).write_bytes(data)
            pins.append(dict(file=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        return NS(place=Place(root, '"directory" of the test'), draft=pins)

    def load(self, *shards):
        weights = DraftWeights(self.files(*shards))
        self.addCleanup(weights.close)
        return weights

    def check(self, actual, expected):
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(actual, expected)

    def test_keys_formats_and_lifetime(self):
        weights = self.load(
            shard(('mtp.0.hc_attn_scale', 'F32', (2,), struct.pack('<ff', .125, -7.75))),
            shard(('mtp.1.ffn.gate.weight', 'BF16', (1, 2), bytes.fromhex('80 3f 20 c0'))),
            shard(('mtp.2.norm.weight', 'BF16', (1,), bytes.fromhex('81 3f'))))
        a = weights.tensor('mtp.0.hc_attn_scale')
        b = weights.tensor('mtp.1.ffn.gate.weight')
        c = weights.tensor('mtp.2.norm.weight')
        for name in ('mtp.1.norm.weight', 'mtp.3.norm.weight', 'norm.weight'):
            with self.assertRaises(KeyError):
                weights.tensor(name)
        weights.close()
        self.check(a, [.125, -7.75])
        self.check(b, [[1, -2.5]])
        self.check(c, [1 + 1 / 128])
        with self.assertRaises(ValueError):
            weights.tensor('mtp.2.norm.weight')

    def test_fp4_low_nibble_first_and_per_row_groups(self):
        prefix = 'mtp.0.ffn.experts.17.w1'
        packed = bytes.fromhex('10 32 54 76 98 ba dc fe') * 8
        weights = self.load(shard((prefix + '.weight', 'I8', (2, 32), packed),
                                  (prefix + '.scale', 'F8_E8M0', (2, 2), bytes([126, 127, 128, 125]))))
        block = np.array([0., .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6] * 2)
        actual = weights.tensor(prefix + '.weight')
        self.check(actual, np.block([[block / 2, block], [block * 2, block / 4]]))
        self.assertTrue(np.signbit(actual[0, 8]))

    def test_fp8_e4m3fn_and_32_by_32_blocks(self):
        prefix = 'mtp.0.attn.wkv'
        packed = bytes.fromhex('00 80 01 81 07 08 30 38 b8 3c 77 78 7e fe 7f ff') * 256
        weights = self.load(shard((prefix + '.scale', 'F8_E8M0', (2, 2), bytes([127, 129, 128, 126])),
                                  (prefix + '.weight', 'F8_E4M3', (64, 64), packed)))
        tile = np.tile([0., -0., 1/512, -1/512, 7/512, 1/64, .5, 1, -1, 1.5,
                        240, 256, 448, -448, np.nan, np.nan], (32, 2))
        actual = weights.tensor(prefix + '.weight')
        self.check(actual, np.block([[tile, tile * 4], [tile * 2, tile / 2]]))
        self.assertTrue(np.signbit(actual[0, 1]))

    def test_ue8m0_extremes(self):
        weights = self.load(shard(('mtp.0.attn.wkv.scale', 'F8_E8M0', (1, 3), bytes([0, 254, 255])),
                                  ('mtp.0.attn.wkv.weight', 'F8_E4M3', (32, 96), b'\x38' * 3072)))
        self.check(weights.tensor('mtp.0.attn.wkv.weight')[0, ::32].copy(), [2.**-127, 2.**127, np.nan])

    def test_wrong_size_or_digest(self):
        data = shard(('mtp.0.attn.attn_sink', 'F32', (1,), bytes(4)))
        store = self.files(data)
        file = store.place.path / '0.safetensors'
        for bad, error in ((data[:-1], f'has {len(data)-1} bytes instead of {len(data)}'), (data[:-1] + b'\x01', 'SHA256'),
                           (data.replace(b'mtp.0', b'mtp.1'), 'SHA256')):
            file.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, error):
                DraftWeights(store)
        file.unlink()
        with self.assertRaisesRegex(FileNotFoundError, '0.safetensors is not on this host. "directory" of the test'):
            DraftWeights(store)

    def test_inconsistent_directory(self):
        weight = ('mtp.0.ffn.experts.0.w2.weight', 'I8', (2, 16), bytes(32))
        for data in (shard(('mtp.1.norm.weight', 'BF16', (1,), bytes(2))),
                     shard(('mtp.0.attn.attn_sink', 'F32', (3,), bytes(8))),
                     shard(('mtp.0.attn.attn_sink', 'F16', (4,), bytes(8))),
                     shard(weight),
                     shard(weight, ('mtp.0.ffn.experts.0.w2.scale', 'F8_E8M0', (1, 2), bytes(2)))):
            with self.assertRaises(ValueError):
                self.load(data)

    @unittest.skipUnless((RELEASE/'model-00044-of-00048.safetensors').is_file(), 'needs the official release')
    def test_pinned_shards(self):
        pins = [dict(p, file=Path(p['file']).name) for p in Store().draft]      # the hosts have them in dspark/
        weights = DraftWeights(NS(place=Place(RELEASE, 'release'), draft=pins))
        self.addCleanup(weights.close)
        # First F32 in each published safetensors prefix.
        for layer, bits in enumerate((0x3f2aac95, 0x3f5939c0, 0x3ef0efb8)):
            prefix = f'mtp.{layer}.'
            self.assertEqual(weights.tensor(prefix + 'attn.attn_sink').view(np.uint32)[0], bits)
            for name, shape in (('ffn.gate.weight', (128, 5120)), ('attn.wkv.weight', (512, 5120)),
                                ('ffn.experts.127.w2.weight', (5120, 2304))):
                value = weights.tensor(prefix + name)
                self.assertEqual(value.shape, shape)
                self.assertTrue(np.isfinite(value).all())
