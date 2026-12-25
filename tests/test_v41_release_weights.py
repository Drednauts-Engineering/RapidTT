"""The dense weights (release_weights.py): recipes, pins, host data."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.v41 import release_weights


def e4m3(b):
    """Independent E4M3FN decode (bit fields, float64)."""
    b = np.asarray(b, np.int64)
    sign = np.where(b & 0x80, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7))
    return sign * v


def bf16_bits(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    assert not (u & 0xffff).any()
    return (u >> 16).astype(np.uint16)


class Fixture:
    def __init__(self, root, rng):
        self.root = Path(root)
        w = rng.integers(0, 256, (64, 96), dtype=np.uint8)
        w[(w & 0x7f) == 0x7f] = 0x7e                             # no NaN codes
        s = rng.integers(120, 132, (2, 3), dtype=np.uint8)
        self.w, self.s = w, s
        self.bf = rng.integers(0, 1 << 15, (40, 32), dtype=np.uint16) & 0x7f7f
        self.f32 = rng.standard_normal((3, 24)).astype(np.float32)
        self.q = (rng.standard_normal(16).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        self.k = (rng.standard_normal(16).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        np.savez(self.root / 'a.npz', **{'x.weight': w, 'x.scale': s, 'b': self.bf, 'f': self.f32,
                                        'q': self.q, 'k': self.k})
        digest = hashlib.sha256((self.root / 'a.npz').read_bytes()).hexdigest()
        self.cfg = dict(repo='r', revision='v', directory=str(root), archives={'A': dict(
                            file='a.npz', size=(self.root / 'a.npz').stat().st_size, sha256=digest, hosts=[1])},
                        tensors={'fp8': dict(kind=30, op='fp8', block=[32, 32], shape=[64, 96],
                                             src=[['A', 'x.weight'], ['A', 'x.scale']]),
                                 'bf': dict(kind=30, op='bf16', shape=[40, 32], src=[['A', 'b']]),
                                 'f': dict(kind=0, op='f32', shape=[3, 24], src=[['A', 'f']]),
                                 'n': dict(kind=0, op='widen', shape=[16], src=[['A', 'q']]),
                                 'g': dict(kind=0, op='product', shape=[16], src=[['A', 'q'], ['A', 'k']])})

    def write(self, cfg=None):
        path = self.root / 'release_weights.json'
        path.write_text(json.dumps(cfg or self.cfg))
        return path


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fx = Fixture(self.root, np.random.default_rng(7))

    def test_recipes_are_exact(self):
        src = release_weights.Store(self.fx.write())
        fx = self.fx
        scale = np.repeat(np.repeat(2.0 ** (fx.s.astype(np.float64) - 127), 32, 0), 32, 1)
        want = bf16_bits((e4m3(fx.w) * scale).astype(np.float32))
        got = np.frombuffer(src.read('fp8'), '<u2').reshape(64, 96)
        np.testing.assert_array_equal(got, want)
        for i in (0, 31, 32, 63):
            np.testing.assert_array_equal(np.frombuffer(src.read('fp8', i), '<u2'), want[i])
        np.testing.assert_array_equal(np.frombuffer(src.read('bf'), '<u2').reshape(40, 32), fx.bf)
        np.testing.assert_array_equal(np.frombuffer(src.read('f'), '<f4').reshape(3, 24), fx.f32)
        q = (fx.q.astype(np.uint32) << 16).view(np.float32)
        k = (fx.k.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(np.frombuffer(src.read('n'), '<f4'), q)
        np.testing.assert_array_equal(np.frombuffer(src.read('g'), '<f4'), q * k)
        self.assertEqual(src.tensors['fp8'], release_weights.Tensor('fp8', (64, 96), 30))

    def test_tensors_come_layer_by_layer(self):
        spec = self.fx.cfg['tensors']['bf']
        names = ['blk.10.a', 'blk.10.b', 'blk.2.b', 'blk.2.a', 'output.weight']
        store = release_weights.Store(self.fx.write(dict(self.fx.cfg, tensors={n: spec for n in names})))
        self.assertEqual(list(store.tensors), ['output.weight', 'blk.2.b', 'blk.2.a', 'blk.10.a', 'blk.10.b'])

    def test_sha_pin_rejects_changed_archive(self):
        cfg = json.loads(json.dumps(self.fx.cfg))
        cfg['archives']['A']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            release_weights.Store(self.fx.write(cfg)).read('bf')

    def test_engram_rows(self):
        rng = np.random.default_rng(3)
        n = 50
        w = rng.integers(0, 256, (n, 256), dtype=np.uint8)
        w[(w & 0x7f) == 0x7f] = 0
        s = rng.integers(110, 140, (n, 8), dtype=np.uint8)
        rows = np.concatenate([w, s], 1)
        pages = np.zeros((-(-n // release_weights.ROWS_PER_PAGE), release_weights.PAGE), np.uint8)
        for r in range(n):
            o = release_weights.row_offset(r)
            pages.reshape(-1)[o:o + release_weights.ROW_BYTES] = rows[r]
        (self.root/'rows.bin').write_bytes(pages.tobytes())
        cfg = dict(self.fx.cfg, engram_table=dict(name='per_layer_token_embd.weight', file='rows.bin', rows=n))
        src = release_weights.Store(self.fx.write(cfg))
        keys = [0, 7, 49, 7]
        want = e4m3(w[keys]).reshape(4, 8, 32) * 2.0 ** (s[keys].astype(np.float64) - 127)[:, :, None]
        np.testing.assert_array_equal(src.rows_f32(keys), want.reshape(4, 256).astype(np.float32))
        np.testing.assert_array_equal(np.frombuffer(src.read('per_layer_token_embd.weight', 49), '<u2'),
                                      bf16_bits(want[2].reshape(256).astype(np.float32)))
        with self.assertRaises(ValueError):
            src.rows_f32([n])


@unittest.skipUnless(os.getenv('RAPIDTT_WEIGHTS'), 'needs the archives of a host')
class HostDataTests(unittest.TestCase):
    """A host has the archives of its own layers and those that both need."""

    def test_one_complete_half(self):
        store = release_weights.Store()
        there = {a for a, v in store.archives.items() if (store.place.path/v.entry['file']).is_file()}
        missing = {n for n, s in store.specs.items() if any(r[0] not in there for r in s['src'])}
        absent = {int(n.split('.')[1]) for n in missing if n.startswith('blk.')}
        rank = 0 if all(layer >= 20 for layer in absent) else 1
        self.assertFalse(absent & set(range(rank*20, rank*20+20)))
        self.assertEqual({n for n in missing if not n.startswith('blk.')},
                         set() if rank else {'output.weight', 'output_norm.weight'})
        print(f'rank {rank}: {len(store.specs)-len(missing)} of {len(store.specs)} tensors readable', flush=True)

    def test_table(self):
        store = release_weights.Store()
        if not (store.place.path/store.engram['file']).is_file():
            self.skipTest('the n-gram table is on the other host')
        rows = store.engram['rows']
        x = store.rows_f32([0, 1, 14, 15, rows // 2, rows - 2, rows - 1])
        self.assertTrue(np.isfinite(x).all() and np.abs(x).max() > 0)


if __name__ == '__main__':
    unittest.main()
