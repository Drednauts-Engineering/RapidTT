"""How a matrix is divided over the four cards, and how rows travel in the 2 KiB pages of a socket."""
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from rapidtt.spec import MODEL
from rapidtt.v41 import parallel
from rapidtt.v41.graph import Storage
from rapidtt.v41.weight_stream import GROUPED, OA_SLICE, OUTPUT, QKV, SECOND, midtile_shape
from tests import test_v41_weight_stream
from tests.v41_graph import Plan


class GeometryTests(TestCase):
    def test_splits(self):
        self.assertEqual((parallel.QB_STRIPES, parallel.OA_STRIPES, parallel.OB_STRIPES, parallel.ENGRAM_STRIPES, parallel.LEAF_STRIPES, parallel.VOCAB_STRIPES),
                         ((256,)*4, (64,)*4, (40,)*4, (200,)*4, (0, 400)*2, (1128, 1112, 944, 856)))
        self.assertEqual((parallel.QB_SLICE, OA_SLICE), ((8192, 1280, 1, SECOND), (2048, 4096, 2, GROUPED)))
        self.assertEqual(parallel.LEAF_ENGRAM, 'blk.14.engram_kv.weight')
        self.assertEqual([parallel.of_rank(parallel.VOCAB_STRIPES, r) for r in (0, 1)], [(1128, 1112), (944, 856)])
        for (ranks, cards), split in parallel.VOCAB_SPLITS.items():
            # Whole pieces of a KB for the gather of the logits, and as many columns for each of the windows in which a card looks for its best one.
            self.assertEqual((len(split), sum(split)*32, [n % 8 for n in split]), (ranks*cards, MODEL.vocab, [0]*len(split)))
        with self.assertRaises(ValueError):
            parallel.even_split(MODEL.hidden+32)
        # The draft's head has the two cards of its rank.
        self.assertEqual(sum(parallel.HEAD_STRIPES)*32, MODEL.vocab)

    def test_partition_by_name(self):
        for name, split in (('blk.0.attn_q_b.weight', parallel.QB_STRIPES), ('blk.39.attn_output_a.weight', parallel.OA_STRIPES),
                            ('blk.7.attn_output_b.weight', parallel.OB_STRIPES), ('blk.1.engram_kv.weight', parallel.ENGRAM_STRIPES),
                            ('blk.14.engram_kv.weight', parallel.LEAF_STRIPES), ('output.weight', parallel.VOCAB_STRIPES),
                            ('blk.2.indexer.attn_q_b.weight', None), ('blk.0.attn_q_a.weight', None), ('token_embd.weight', None)):
            self.assertEqual(parallel.partition(name), split, name)

    def test_socket_pages_keep_tiles(self):
        for dims, tiles in ((QKV[0], (4, 8)), (OUTPUT[0], (2, 4, 8)), (OA_SLICE, (2, 4, 8))):      # Q_a of two rows is copied
            for m in tiles:
                pages, width = midtile_shape(dims, m, parallel.PITCH)
                self.assertEqual(pages*width, dims[0]*m if dims is not QKV[0] else QKV[1][1]*m)
                self.assertEqual(width*2, parallel.PITCH)
                self.assertEqual(width % (m*32), 0)             # whole tiles of m rows in every page
        with self.assertRaises(ValueError):
            midtile_shape((5120+32, 8192, 1, SECOND), 8)

    def test_slice_pages(self):
        n, k = MODEL.vocab, MODEL.hidden
        per = k//256 | 1
        buf = np.arange((n//32)*per, dtype=np.uint32)[:, None].repeat(4, 1)
        first = 0
        for count in parallel.VOCAB_STRIPES:
            part = parallel.slice_pages(buf, n, k, first, count)
            np.testing.assert_array_equal(part[:, 0], np.arange(first*per, (first+count)*per))
            self.assertTrue(part.flags.c_contiguous)
            first += count
        with self.assertRaises(ValueError):
            parallel.slice_pages(buf[1:], n, k, 0, 1)

    def test_no_card_computes_without_its_part(self):
        name = parallel.LEAF_ENGRAM
        pinned = {name+'#tp1': 0, 'output.weight': 0, 'output.weight#tp1': 0}
        def check(rows, name=name, **peer):
            g, p = (NS(dev=NS(pinned=pinned), rank=0, card=card, batch=rows) for card in (0, 1))
            vars(p).update(peer)
            parallel.check(NS(g=g, peer=p), name)
        for rows in range(1, 17):
            check(rows)                     # the hub has no part of this one, and nothing to compute
            check(rows, 'output.weight')
        for args, peer in (((17,), {}), ((0,), {}), ((6,), dict(card=0)), ((6,), dict(rank=1)), ((6,), dict(batch=5))):
            with self.assertRaisesRegex(ValueError, 'not divided over the cards'):
                check(*args, **peer)
        del pinned['output.weight#tp1']
        with self.assertRaisesRegex(ValueError, 'output.weight'):
            check(6, 'output.weight')


def run_copy(op, buffers):
    """Apply a recorded v41_slice_copy to byte buffers keyed by tensor id."""
    _, (src, dst), desc = op
    words = desc.kernels[0].runtime_args[0][0]
    work = words[2]
    src_page, dst_page, width, block, src_off, dst_off = words[5:11]

    def place(i, page, offset):
        return i if offset == parallel.LINEAR_SIDE else (i//width)*page + offset + i % width
    for i in range(0, work*block, block):
        a, b = place(i, src_page, src_off), place(i, dst_page, dst_off)
        buffers[id(dst)][b:b+block] = buffers[id(src)][a:a+block]


class CopyTests(TestCase):
    """The columns of the other rank come in whole pages and go to their place in each row."""
    def test_columns_land_in_their_rows(self):
        tt, card, _ = test_v41_weight_stream.StreamPlanTests._descriptor_fixture()
        storage = Storage(NS(tt=tt, cards=[card]), 0, 1)
        half = MODEL.hidden//2*4
        rng = np.random.default_rng(1)
        for rows in range(1, 9):
            g = Plan(storage, 0, rows, [])
            wire, y = g.empty(parallel.wire_pages(rows, half), parallel.PITCH//4), g.empty(rows, MODEL.hidden)
            wire.buffer_page_size, y.buffer_page_size = lambda: parallel.PITCH, lambda: 2*half
            self.assertTrue(0 <= wire.shape[0]*parallel.PITCH - rows*half < parallel.PITCH)
            for side in (0, 1):
                g.ops.clear()
                parallel.copy(g, wire, y, dst_rows=side*half, width=half)
                data = rng.integers(0, 256, wire.shape[0]*parallel.PITCH, dtype=np.uint8)
                out = {id(wire): data, id(y): np.full(rows*2*half, 7, np.uint8)}
                run_copy(g.ops[0], out)
                got = out[id(y)].reshape(rows, 2, half)
                np.testing.assert_array_equal(got[:, side], data[:rows*half].reshape(rows, half))
                self.assertTrue((got[:, 1-side] == 7).all())
