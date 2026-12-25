import os
from types import SimpleNamespace
import unittest
import numpy as np

from rapidtt.v41.reference_experts import names
from rapidtt.v41.release_weights import Tensor
from rapidtt.v41.reference_model import mixes
from rapidtt.ops import rows
from rapidtt.v41.card_weights import WORKSPACE, Resident, card_budgets, route_order
from rapidtt.v41.weight_stream import split_cores, pack, table, size, tile_rows
from tests.native_ops import hyper


class StreamPlanTests(unittest.TestCase):
    def test_grid(self):
        grid = SimpleNamespace(x=11, y=10)
        for n, groups in [(1280,1), (1792,1), (2304,1), (5120,1),
                          (8192,8), (32768,1), (25600,1), (129280,1)]:
            gx, gy, spans = split_cores(grid,n,groups)
            self.assertEqual(len(spans),gx*gy)
            stripes = []
            for first, count, group in spans:
                self.assertGreater(count,0)
                for i in range(first,first+count):
                    self.assertEqual(group,i//(n//32//groups))
                    stripes.append(i)
            self.assertEqual(stripes,list(range(n//32)))

    def test_job_table(self):
        a = (1024,2048,3072)
        data,count = table([(a,[1,3],[.5,.1]), (a,[3],[1])],4)
        self.assertEqual(count,3)
        self.assertEqual(data.strides,(320,4))
        np.testing.assert_array_equal(data[:,3:5],[[0,2],[2,1]])
        np.testing.assert_array_equal(data[0,37:39],[1,3])
        self.assertEqual(data[0,5:6].view('f')[0],.5)
        for items in [[], [(a,[0],[])], [(a,[4],[1])],[(a,[],[])]]:
            with self.assertRaises(ValueError):
                table(items,4)

    def test_placement(self):
        counts = np.zeros((40,384), np.int64)
        counts[23,382] = 7
        counts[10,2] = 2
        order = route_order(0,counts)
        self.assertEqual(order[:3],[(23,382),(10,2),(0,0)])
        self.assertEqual(len(set(order)),7680)
        self.assertEqual(set(order).intersection(route_order(1,counts)),set())

    def test_ep_placement(self):
        # Both halves of each dense projection run on the wide-link card.
        for name in ('attn_q_a', 'attn_q_b', 'attn_kv', 'attn_output_a',
                     'attn_output_b', 'engram_kv'):
            self.assertEqual(Resident.placement(f'blk.1.{name}.weight'), 0)
        self.assertEqual(Resident.placement('output.weight'), 0)
        self.assertEqual([Resident.placement(n) for n in names(1,None)], [1,1,1])
        self.assertIsNone(Resident.placement('blk.1.ffn_gate_inp.weight'))

    def test_tile_height(self):
        from rapidtt.v41.weight_stream import tile_m
        self.assertEqual([tile_m(r) for r in (1,2,3,8,9,16,17,32)], [1,2,4,8,16,16,32,32])
        for invalid in (0,33):
            with self.assertRaises(ValueError):
                tile_m(invalid)

    @staticmethod
    def _descriptor_fixture():
        from collections import defaultdict
        from unittest.mock import MagicMock

        tt = MagicMock()
        tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
        tt.CBDescriptor.side_effect = lambda size, cores, formats: (size, formats)
        tt.ProgramDescriptor.side_effect = SimpleNamespace
        tt.KernelDescriptor.side_effect = SimpleNamespace
        device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11,y=10))
        return tt, device, SimpleNamespace(buffer_address=lambda: 4096)

    def test_buffers_of_the_activation(self):
        from rapidtt.v41.weight_stream import descriptor, EXPERT
        tt, device, buf = self._descriptor_fixture()
        tt.CBFormatDescriptor.side_effect = lambda i, dtype, page, tile: (i, page)
        for dims in EXPERT:
            k = dims[1]
            for m in (1,2,4,8,16,32):
                plan = descriptor(tt, device, dims, buf, buf, buf, 1, buf, m, bits=8)
                cb = {i: (size,page) for size,formats in plan.cbs for i,page in formats}
                self.assertEqual(cb[0], (2*k*m, 64*m))
                self.assertEqual(cb[7], cb[8])
                # Up to eight rows before they are tiles. A single row is a tile as it is.
                self.assertEqual(cb[2][0], 2*k*min(m,8) if m > 1 else 64)

    def test_pages_and_formats(self):
        from rapidtt.v41.weight_stream import descriptor, EXPERT, QKV
        tt, device, buf = self._descriptor_fixture()
        tt.CBFormatDescriptor.side_effect = lambda *args: args
        tt.TileDescriptor.side_effect = lambda *args: args
        fp32, bf16 = (tt.float32, 256), (tt.bfloat16, 128)
        for dims, bits, dtype, pitch, packed in (
                (QKV[0], 8, tt.bfloat8_b, 8704, {16: fp32, 17: bf16}),
                (EXPERT[0], 8, tt.bfloat8_b, 8704, {16: bf16}),
                (EXPERT[0], 4, tt.bfloat4_b, 4608, {16: bf16}),
                (EXPERT[1], 4, tt.bfloat4_b, 4608, {16: fp32})):
            plan = descriptor(tt, device, dims, buf, buf, buf, 1, buf, 2, bits=bits)
            for mover in plan.kernels[:2]:
                params = dict(mover.defines)
                self.assertEqual(int(params['RAPIDTT_WEIGHT_PAGE']), pitch)
                burst = int(params['RAPIDTT_BURST'])
                self.assertIn((2*burst*pitch, [(i, dtype, pitch//8, None) for i in (1, 4)]), plan.cbs)
            self.assertIn((dims[1]*4, [(0, tt.bfloat16, 128, (2, 32, False))]), plan.cbs)
            cb = {i: (fmt, page) for _, formats in plan.cbs for i, fmt, page, _ in formats}
            self.assertEqual({i: cb[i] for i in (16, 17) if i in cb}, packed)
            tt.ComputeConfigDescriptor.assert_called_with(math_fidelity=tt.MathFidelity.HiFi4,
                                                          fp32_dest_acc_en=True)
        for bits, text in ((2, 'weight width'), (16, 'only the pipeline')):
            with self.assertRaisesRegex(ValueError, text):
                descriptor(tt, device, EXPERT[0], buf, buf, buf, 1, buf, 2, bits=bits)

    def test_core_rectangle_covers_the_projection(self):
        from unittest.mock import patch
        from rapidtt.v41 import weight_stream
        tt, device, buf = self._descriptor_fixture()

        def build(dims):
            return weight_stream.descriptor(tt, device, dims, buf, buf, buf, 1, buf, 1, bits=8, tp_dense=True)
        self.assertEqual(dict(build(weight_stream.OB_CARD).kernels[0].defines)['RAPIDTT_STRIPES'], '40')
        larger = (2048, *weight_stream.OB_CARD[1:])
        with patch.object(weight_stream, 'OB_CARD', larger), self.assertRaisesRegex(ValueError, 'rectangle'):
            build(larger)

    def test_card_capacity(self):
        class TT:
            BufferType = SimpleNamespace(DRAM=0)
            synchronize_device = staticmethod(lambda dev: None)
            get_memory_view = staticmethod(lambda d,t: SimpleNamespace(
                num_banks=8, largest_contiguous_bytes_free_per_bank=(WORKSPACE+d)//8))
        self.assertEqual(card_budgets(TT, [24,64]),[24,64])
        self.assertEqual(card_budgets(TT, [-8,8]),[0,8])


@unittest.skipUnless(os.getenv('RAPIDTT_LIB') or os.getenv('RAPIDTT_WEIGHTS'), 'requires native library')
class NativeTests(unittest.TestCase):
    def test_output_tiles(self):
        rng = np.random.default_rng(1017)
        shapes = [(16, 96, 9), (32, 64, 17), (16, 34560, 16)]
        for height, width, rows in shapes + [(h, 96, h) for h in range(9,33)]:
            expected = rng.standard_normal((height, width), dtype='f')
            expected[rows:] = np.nan
            faces = [expected[y:y+16, x+dx:x+dx+16] for x in range(0, width, 32)
                     for y in range(0, height, 16) for dx in (0, 16)]
            data = np.concatenate(faces).reshape(-1, height*32)
            self.assertEqual(tile_rows(data, height, rows).tobytes(), expected[:rows].tobytes())

    def test_rotary_heads(self):
        from rapidtt.v41.reference_attention import phases, rotary
        rng = np.random.default_rng(1017)
        merged = rng.standard_normal((16,34560), dtype='f')
        original = merged.copy()
        heads = merged[:, :32768].reshape(16,64,512)
        for x in (heads[0], heads):
            for pos in (0, 15, 1048575):
                for inverse in (False, True):
                    c, s = phases(pos, True, inverse)
                    a, b = x[..., -64::2], x[..., -63::2]
                    expected = x.copy()
                    expected[..., -64::2] = a*c - b*s
                    expected[..., -63::2] = a*s + b*c
                    self.assertEqual(rotary(x, pos, True, inverse).tobytes(), expected.tobytes())
        np.testing.assert_array_equal(merged, original)

    def test_stream_packing(self):
        rng = np.random.default_rng(0)
        for k in (256,512,1280,8192):
            t = Tensor('scale', (64,k), 30)
            raw = (rng.standard_normal(t.shape, dtype='f').view('I')>>16).astype('H')
            scale = rng.standard_normal(k,dtype='f')
            actual = pack(t,raw,scale)
            self.assertEqual(actual.nbytes,size(t.shape))
            tiles = actual.view('H').reshape(2,-1)
            self.assertTrue((tiles[:,k*32:]==0).all())
            a = tiles[:,:k*32].reshape(2,k//32,2,2,16,16).transpose(0,2,4,1,3,5).reshape(t.shape)
            fp = ((raw.astype('I')<<16).view('f')*scale).view('I')
            np.testing.assert_array_equal(a,(fp+32767+((fp>>16)&1))>>16)

    def test_dense_batch(self):
        rng = np.random.default_rng(1017)
        W = rng.standard_normal((12,512),dtype='f')
        for kind,data in ((0,W), (30,(W.view('I') >> 16).astype('H'))):
            x = rng.standard_normal((33,512),dtype='f')
            ref = np.stack([rows(kind,data,W.shape,v) for v in x])
            for n in (3,4,7,8,12,15,16,31,32,33):
                np.testing.assert_array_equal(rows(kind,data,W.shape,x[:n]), ref[:n])

    def test_hyper(self):
        rng = np.random.default_rng(1)
        for batch in (1,16):
            h = rng.standard_normal((batch,4,5120),dtype='f')
            logits = rng.standard_normal((batch,24),dtype='f')
            base = rng.standard_normal(24,dtype='f')
            scale = rng.standard_normal(3,dtype='f')
            ref = SimpleNamespace(weight=lambda name: base if name=='base.weight' else scale,
                                  linear=lambda *args: logits)
            for a,b in zip(mixes(ref,'',h),hyper(h,logits,scale,base),strict=True):
                np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
