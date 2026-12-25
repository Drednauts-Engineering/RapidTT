"""kv_formats: model.py's KV formats against the reference arithmetic.

CPU: tests/kv_formats.py's sfpu_* algorithms equal the official_* reference bit for bit
(all BF16 amax patterns for the scale rules), the record layout round-trips, and the
plans, reserves and program geometry. Device (RAPIDTT_TTNN=1): the record decoder equals
the CPU decoder, and scores of BFP8 key tiles equal the reference, for the whole prefix
and for nominated blocks.
"""
from collections import defaultdict
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41 import bfp
from rapidtt.v41.compressor import compress, key
from rapidtt.v41.executor import controls
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.index_keys import append
from rapidtt.v41.index_score import score
from rapidtt.v41.kv_plan import BFP8_TILE, KEY_RING, LONG_CONTEXT, RECORD_BYTES, plan, reserve_bytes
from rapidtt.v41.parallel import _slab, slice_copy
from rapidtt.v41.record_values import decode
from tests import kv_formats as K
from tests.v41_graph import HEADS, Plan, decoded, execute

F32 = np.float32


def weight(name):
    for suffix, n, lo, hi in (('.attn_compressor_norm.weight', 512, 1.5, .5),
                              ('.indexer.k_norm.weight', 128, -1.5, 1.5),
                              ('.attn_kv_a_norm.weight', 512, .25, 2.),
                              ('.attn_q_a_norm.weight', 1280, .5, 1.5)):
        if name.endswith(suffix):
            return np.linspace(lo, hi, n, dtype='f')
    raise AssertionError(name)


def rows(rng, n, width):
    x = (rng.standard_normal((n, width))*np.exp(rng.uniform(-10, 5, (n, 1)))).astype(F32)
    x[0] = 0
    x[1, ::3] = -0.
    x[2] = np.resize(np.array([6, .25, -.75, 1.25, 1.75, 2.5, 3.5, 5], F32), width)
    x[3] = np.resize(np.array([448, -2**-10, 2**-7, 1e-30, 3e4], F32), width)
    return x


def key_tiles(keys):
    """The BFP8_b tiles of [n, 128] keys as index_keys writes them: four for 32 keys, 32 dimensions each."""
    faces = keys.reshape(-1, 2, 16, 4, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(-1, 8192)
    bf16 = (np.ascontiguousarray(faces, F32).view(np.uint32) >> 16).astype(np.uint16)
    return bfp.compress(np.ascontiguousarray(bf16).view(np.uint32), 8).reshape(-1, BFP8_TILE//4)


class ReferenceTests(unittest.TestCase):
    def test_scale_rules_cover_every_bf16_amax(self):
        pats = (np.arange(0x0080, 0x7f80, dtype=np.uint32) << 16).view(F32)
        for fp8, inv, floor in ((True, 1/448, F32(1e-4)), (False, 1/6, F32(6*2.0**-126))):
            a = np.maximum(pats, floor)
            ref = K._ceil_log2_scale(a.reshape(-1, 1), inv).ravel()
            got = (K.sfpu_e8m0(a, fp8) << 23).astype(np.uint32).view(F32)
            np.testing.assert_array_equal(got, ref)
        a = pats[pats >= F32(6*2.0**-9)]
        np.testing.assert_array_equal(K.sfpu_e4m3_scale(a), K.cast_e4m3((a/F32(6)).astype(F32)).astype(F32))

    def test_sfpu_algorithms_equal_reference(self):
        rng = np.random.default_rng(1017)
        for _ in range(3):
            x = rows(rng, 2048, 512)
            for official, sfpu in ((K.official_fp8, K.sfpu_fp8), (K.official_mxfp4, K.sfpu_mxfp4),
                                   (K.official_nvfp4, K.sfpu_nvfp4)):
                np.testing.assert_array_equal(sfpu(x).view(np.uint32), official(x).view(np.uint32))

    def test_record_layout(self):
        rng = np.random.default_rng(7)
        x = rows(rng, 64, 512)
        rec = K.encode(x)
        self.assertEqual(rec.shape, (64, RECORD_BYTES//4))
        np.testing.assert_array_equal(K.decode(rec).view(np.uint32), K.official_nvfp4(x).view(np.uint32))
        q, s = K.official_nvfp4(x, parts=True)
        np.testing.assert_array_equal(K.scales(rec), s)
        # Word w, nibble t holds dim 64t+w; image columns 8..15 stay zero.
        mag = np.searchsorted(K.E2M1, np.abs(q[5]))
        for t in range(8):
            np.testing.assert_array_equal((rec[5, :64] >> (4*t)) & 7, mag[64*t:64*t+64])
        self.assertFalse(np.any(rec[:, 64:].view(np.uint16).reshape(-1, 4, 16)[:, :, 8:]))

    def test_keys_are_exact_in_their_tiles(self):
        keys = K.official_mxfp4(rows(np.random.default_rng(3), 256, 128))
        tiles = key_tiles(keys).view(np.uint8)
        exponents, mantissas = tiles[:, :64].repeat(16, axis=1).astype(int), tiles[:, 64:].astype(int)
        values = np.where(mantissas & 128, -1, 1)*(mantissas & 127)*np.exp2(exponents-133.)
        got = values.reshape(-1, 4, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(keys.shape)
        np.testing.assert_array_equal(got.astype(F32), keys)

    def test_plans_pages_and_reserve(self):
        for layer in (2, 8, 14, 20, 24, 3, 21, 0):
            spec = plan(layer, 6)
            self.assertEqual(spec.config['RAPIDTT_KVFMT'], '1')
            for name, shape in spec.pages().items():
                expected = {'global': (spec.capacity, RECORD_BYTES//4), 'tiles': (spec.capacity//8, BFP8_TILE//4),
                            'keys': (KEY_RING, 128), 'window': (160, 512), 'partial': (17, 1024)}
                self.assertEqual(shape, expected[name.split('.')[1]])
            # L20 scans tiles too; its rerankers read them.
            self.assertEqual(spec.packed_keys, layer in (2, 8, 14, 20))
            self.assertEqual(f'attn.tiles.{spec.source}' in spec.pages(), spec.lookup)
        for rank, per in enumerate((3*(LONG_CONTEXT//2)*(RECORD_BYTES+BFP8_TILE*4//32),
                                    LONG_CONTEXT*(RECORD_BYTES+BFP8_TILE*4//32))):
            self.assertEqual(reserve_bytes(rank, LONG_CONTEXT, direct=True, width=8, kvfmt=True),
                             per + ((768+128) << 20))

    def test_program_geometry(self):
        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        formats = []
        tt.CBFormatDescriptor.side_effect = lambda i, dtype, size: formats.append((i, dtype, size)) or (i, dtype, size)
        tt.CBDescriptor.side_effect = lambda size, cores, fmts: size
        tt.KernelDescriptor.side_effect = tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
        card = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        storage = Storage(SimpleNamespace(tt=tt, cards=[card], weight=weight), 0, 1)
        storage.context = LONG_CONTEXT
        spec = plan(2, 6)
        g = Plan(storage, 0, 6, [])
        g.layer = 2
        values = g.cache('attn.global.2', spec.capacity, spec.value_words)
        compress(g, g.empty(12, 512), values, spec.config)
        self.assertIn((17, tt.uint32, 4096), formats)
        self.assertIn((18, tt.bfloat16, 2048), formats)
        keys = g.cache('attn.keys.2', KEY_RING, 128)
        key(g, g.empty(6, 128), keys, spec.key_config)
        tiles = g.cache('attn.tiles.2', *spec.tiles_shape)
        formats.clear()
        append(g, keys, tiles, spec.key_config)
        self.assertIn((16, tt.bfloat8_b, BFP8_TILE), formats)
        formats.clear()
        score(g, g.empty(6*32, 128), g.empty(6, 32), tiles, g.empty(6*256, 2048), spec.config, 'full')
        self.assertIn((25, tt.bfloat8_b, BFP8_TILE), formats)
        # Rerankers: the candidate blocks that v41_index_blocks_keys copied from the tiles, one query row, two panels.
        r1 = plan(24, 6)
        h = Plan(storage, 0, 6, [])
        h.layer = 24
        formats.clear()
        score(h, h.empty(6*32, 128), h.empty(6, 32), h.empty(6*2048, BFP8_TILE//4), h.empty(6*8, 2048), r1.config,
              'subset', blocks=h.empty(6, 2048))
        self.assertIn((25, tt.bfloat8_b, BFP8_TILE), formats)
        self.assertIs(h.ops[-1][1][-1], g.weights['heads.sync'])
        self.assertFalse({10, 11}.intersection(i for i, *_ in formats))  # no gather after v41_index_blocks_keys
        slab = g.weights['tp4.l1'] = g.empty(110*48, 1024)
        config = {**spec.config, **HEADS}
        decode(g, values, g.empty(6, 512), slab, config)
        _, tensors, desc = g.ops[-1]
        self.assertEqual(tensors, [g.ctrl, values, tensors[2], slab])
        self.assertEqual({k: v for kernel in desc.kernels for k, v in kernel.defines}['RAPIDTT_KVFMT'], '1')
        for args in ((g.empty(spec.capacity, 512), g.empty(6, 512), slab, config), (values, g.empty(6, 512), g.empty(6*512, 512), config),
                     (values, g.empty(6, 512), slab, spec.config)):
            with self.assertRaises(ValueError):
                decode(g, *args)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires a free Blackhole device')
class DeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        cls.tt = tt
        cls.card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1))
        cls.addClassCleanup(tt.close_mesh_device, cls.card)

    def graph(self, rank, layer, positions):
        storage = Storage(SimpleNamespace(tt=self.tt, cards=[self.card], weight=weight), rank, 1)
        storage.context = LONG_CONTEXT
        self.addCleanup(storage.close)
        g = Graph(storage, 0, len(positions), [])
        self.addCleanup(g.close)
        g.layer = layer
        g.ctrl = g.const(np.vstack([controls([pos], [0], LONG_CONTEXT) for pos in positions]))
        return g, plan(layer, len(positions))

    def test_record_decoder_equals_cpu(self):
        rng = np.random.default_rng(5)
        n = 2048
        records = K.encode(rows(rng, n, 512))
        expected = K.decode(records).view(np.uint32)
        positions = [1022, 1023, 1024, 1025]  # visible 511, 512, 512, 513 (paired)
        g, spec = self.graph(0, 2, positions)
        plane = g.cache('attn.global.2', spec.capacity, spec.value_words)
        slice_copy(g, g.const(records), plane, pages=n)
        ids = np.zeros((4, 512), np.uint32)
        ids[3] = np.sort(rng.choice(513, 512, replace=False))
        ids[3, 7] = 100000  # invalid: the decoder must not read it
        slab = _slab(g)
        decode(g, plane, g.const(ids), slab, {**spec.config, **HEADS, 'RAPIDTT_ATT_L1': '4'})
        execute(g)
        for r, (pos, got) in enumerate(zip(positions, decoded(slab, 4))):
            visible = (pos+1)//2
            for j in range(min(visible, 512)):
                i = j if visible <= 512 else ids[r, j]
                want = expected[i] if i < visible else np.zeros(512, np.uint32)
                np.testing.assert_array_equal(got[j], want, err_msg=f'r{r} j{j}')

    def test_subset_partial_stripes(self):
        # One row bypasses selection, one uses just the first stripe of the
        # second group. Read the same mailbox again with all stripes active.
        rng = np.random.default_rng(37)
        g, spec = self.graph(1, 24, [511, 512])
        tiles = g.const(key_tiles(K.official_mxfp4(rows(rng, 2*16384, 128))))
        ids = g.empty(2, 2048)
        q, w = g.const(rows(rng, 64, 128)), g.const(rng.standard_normal((2, 32), dtype='f'))
        small, large = g.const(np.zeros((16, 2048), 'I')), g.empty(16, 2048)
        score(g, q, w, tiles, small, spec.config, 'subset', blocks=ids)
        g.ctrl = g.const(controls([16382, 16383], [0, 0], LONG_CONTEXT))
        score(g, q, w, tiles, large, spec.config, 'subset', blocks=ids)
        execute(g)
        first, all_scores = (t.cpu().to_numpy().reshape(2, -1) for t in (small, large))
        self.assertFalse(first[0].any() or first[1, 513:].any())
        np.testing.assert_array_equal(first[1, :513], all_scores[1, :513])

    def test_scores_equal_reference(self):
        """All rows of L20's scan, and its candidate blocks for the later lookups, whose scores are the same bits."""
        rng = np.random.default_rng(17)
        n = 40000  # > 16384: the rerankers read the block IDs
        keys = K.official_mxfp4(rows(rng, n, 128))
        b = 2
        positions = [n-2, n-1]
        q = K.official_mxfp4(rows(rng, b*32, 128))
        w = rng.standard_normal((b, 32)).astype(F32)
        blocks = np.zeros((b, 2048), np.uint32)
        for r, pos in enumerate(positions):
            nb = (pos+1+7)//8
            pick = np.sort(rng.choice(nb-1, 2047, replace=False))
            blocks[r] = np.r_[rng.permutation(pick), nb-1]  # the newest block is pinned last
            blocks[r, 5] = nb+3  # an invalid ID reads as zero keys
        g, spec = self.graph(1, 20, positions)
        tiles = g.cache('attn.tiles.20', *spec.tiles_shape)
        words = key_tiles(keys)
        slice_copy(g, g.const(words), tiles, pages=len(words))
        query, gates, ids = g.const(q), g.const(w), g.const(blocks)
        full, sub = g.empty(b*(spec.capacity//2048), 2048), g.empty(b*8, 2048)
        score(g, query, gates, tiles, full, spec.config, 'full')
        packed = g.temp('tp.rerank', b*2048, BFP8_TILE//4)
        g.op('v41_index_blocks_keys', [g.ctrl, tiles, ids, packed], work=b*512, scratch=5504, dual=True, defines=spec.config)
        score(g, query, gates, packed, sub, plan(24, b).config, 'subset', blocks=ids)
        execute(g)
        full, sub = (t.cpu().to_numpy().view(F32).reshape(b, -1) for t in (full, sub))
        for r, pos in enumerate(positions):
            v = pos+1
            k64, q64 = keys[:v].astype(np.float64), q[32*r:32*r+32].astype(np.float64)
            ref = np.maximum(k64 @ q64.T, 0) @ w[r] / 64
            # FP32 accumulation bound: relative to the sum of term magnitudes, not to the result.
            mag = (np.abs(k64) @ np.abs(q64).T) @ np.abs(w[r]) / 64
            bad = np.abs(full[r, :v] - ref) > 1e-4*mag
            self.assertFalse(bad.any(), f'row {r}: {int(bad.sum())} scores off the FP32 bound')
            count = 16384-((8-v % 8) % 8)
            picked = (blocks[r].astype(np.int64)[:, None]*8+np.arange(8)).ravel()[:count]
            live = blocks[r].repeat(8)[:count] < (v+7)//8
            np.testing.assert_array_equal(sub[r, :count][live].view(np.uint32), full[r, picked[live]].view(np.uint32))
            self.assertFalse(sub[r, :count][~live].any())       # zero keys: relu(0)*w sums to zero


if __name__ == '__main__':
    unittest.main()
