"""Attention of the draft model: one half of the heads, over the window of a sequence and the rows of its own block."""
import os
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.v41.reference_attention import rms, rotary
from rapidtt.v41.draft_attention import blocks, heads, settings, window
from rapidtt.v41.attention_inputs import prepare
from rapidtt.v41.kv_plan import LONG_CONTEXT
from rapidtt.v41.graph import Graph, Storage
from rapidtt.spec import HUB, LAYOUT, LEAF, MODEL
from rapidtt.v41.weight_stream import host_u32
from tests import v41_draft, on_cards

ROWS = MODEL.draft.block


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.d = v41_draft.build(self)

    def test_both_halves(self):
        """One on each card, or one after the other."""
        each = 2//LAYOUT.cards
        for q in self.d.graphs:
            made = [(t, desc) for _, t, desc in q.ops if desc in [p[2] for p in v41_draft.programs(q) if p[0] == 'v41_draft_attention_io']]
            self.assertEqual(len(made), each*len(MODEL.draft.layers))
            for i, ((ctrl, aux, merged, ring, fresh, sinks, out), desc) in enumerate(made):
                layer, half = i//each, q.card + i%each
                defines = dict(desc.kernels[0].defines)
                self.assertEqual((defines['DRAFT_CARD'], defines['RAPIDTT_TILED_DRAFT']), (str(half), str(ROWS)))
                self.assertEqual(defines['RAPIDTT_ATTN_CONTEXT'], str(LONG_CONTEXT))     # the kernel adds the rows of the block
                self.assertIs(ctrl, q.ctrl)
                self.assertIs(ring, q.pages[f'draft.kv.{layer}'])
                self.assertIs(sinks, q.weights[f'mtp.{layer}.attn.attn_sink'])
                self.assertEqual((merged.shape, out.shape), ((ROWS, 34560), (4*ROWS, 4096)))
                # The leaf gets the phases and the fresh rows behind Q_a.
                self.assertEqual(aux is fresh, q.card == LEAF)
                self.assertEqual(len(v41_draft.cores(desc.kernels[0])), 80)
        self.assertEqual(len({id(window) for q in self.d.graphs for window in q.pages.values()}), len(MODEL.draft.layers)*LAYOUT.cards)

    def test_rows_of_several_sequences(self):
        """As many as six rows in a launch, and of a sequence that is alone in one 80 cores."""
        for k, depth, launches in (2, 3, [(0, 96)]), (3, 2, [(0, 96)]), (4, 1, [(0, 64)]), (4, 2, [(0, 64), (4, 64)]), (2, 4, [(0, 80), (4, 80)]), (6, 1, [(0, 96)]), (8, 1, [(0, 64), (4, 64)]):
            st = self.d._graphs(k, depth)
            for g in st.graphs:
                made = [desc for name, _, desc in v41_draft.programs(g) if name == 'v41_draft_attention_io']
                copies = (2//LAYOUT.cards)*len(MODEL.draft.layers)
                self.assertTrue(all(('DRAFT_ATTN_GROUP', '1') in op.defines for desc in made for op in desc.kernels))
                self.assertEqual([(desc.kernels[0].common_runtime_args[-1], len(v41_draft.cores(*desc.kernels))) for desc in made], launches*copies)
                self.assertTrue(all((('DRAFT_ATTN_TOGETHER', '1') in desc.kernels[0].defines) == (cores != 80) for desc, (_, cores) in zip(made, launches*copies)))

    def test_wrong_layers_and_shapes(self):
        g = self.d.graphs[HUB]
        for bad in (-1, len(MODEL.draft.layers)):
            with self.assertRaises(ValueError):
                window(g, bad)
        n = len(g.ops)
        for rows in (0, ROWS+1):
            with self.assertRaises(ValueError):
                heads(g, 0, 0, *[None]*4, rows=rows)
        self.assertEqual(len(g.ops), n)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device and librapidtt')
class DeviceTests(unittest.TestCase):
    def test_heads_against_the_formula(self):
        import ttnn as tt
        from rapidtt.v41.executor import controls
        from rapidtt.v41.weight_stream import allocate_expert_mailbox
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        rng = np.random.default_rng(1017)
        gamma, sink = np.linspace(.5, 1.5, 512, dtype='f'), np.linspace(-3, 6, 64, dtype='f')
        dev = NS(tt=tt, cards=[card], weight={'mtp.2.attn.kv_norm.weight': gamma, 'mtp.2.attn.attn_sink': sink}.__getitem__)
        storage = Storage(dev, 1, 1)
        self.addCleanup(storage.close)
        box = allocate_expert_mailbox(tt, card)
        g = Graph(storage, HUB, ROWS, [])
        self.addCleanup(g.close)
        g.draft_box = box.buffer_address()
        merged = rng.standard_normal((ROWS, 34560), dtype='f')
        merged[0] *= 1e-10                      # the epsilon of the norm
        rows, out, fresh = g.const(merged), g.bf16(4*ROWS, 4096), g.temp('fresh', ROWS, 512)
        coeffs = prepare(g, rows, None, None, fresh, settings(g, ROWS, ahead=ROWS), kv_norm='mtp.2.attn.kv_norm.weight',
                         fan=g.temp('fan', ROWS+2, 512))
        heads(g, 2, 0, coeffs, rows, fresh, out)
        history = rng.standard_normal((160, 512), dtype='f')
        ring = g.pages['draft.kv.2']
        tt.copy_host_to_device_tensor(host_u32(tt, history.view('I')), ring)
        qb, qa, kv = merged[:, :16384], merged[:, 32768:34048], merged[:, 34048:]
        q = qb.reshape(ROWS, 32, 512).astype('d')/np.sqrt(np.mean(qa*qa, axis=1)[:, None, None]+1e-20)
        for n in (145, 1, 27, 28, 127, 128, 161, 2047, LONG_CONTEXT-2):
            with self.subTest(n=n):
                ctrl = host_u32(tt, controls(range(n, n+ROWS), [0]*ROWS, LONG_CONTEXT+ROWS))
                tt.copy_host_to_device_tensor(ctrl, g.ctrl)
                if g.trace is None:
                    for fn, tensors, desc in g.ops:
                        fn(tensors, desc)
                    g.capture()
                else:
                    tt.execute_trace(card, g.trace, blocking=False)
                actual = tt.to_dtype(out.cpu(), tt.float32).to_numpy().reshape(ROWS, 32, 512)
                keys = np.vstack((history[np.arange(max(0, n-128), n) % 160],
                                  [rotary(key, n+i, False) for i, key in enumerate(rms(kv, gamma))]))
                for i in range(ROWS):
                    dots = rotary(q[i], n+i, False) @ keys.T / np.sqrt(512.)
                    logits = np.column_stack((dots, sink[:32]))
                    p = np.exp(logits-logits.max(axis=1, keepdims=True))
                    p /= p.sum(axis=1, keepdims=True)
                    want = rotary(p[:, :-1] @ keys, n+i, False, inverse=True)
                    self.assertLess((np.linalg.norm(actual[i]-want, axis=1)/np.linalg.norm(want, axis=1)).max(), .02)
        np.testing.assert_array_equal(ring.cpu().to_numpy().view('f'), history)


class Together(unittest.TestCase):
    def test_all_bits(self):
        """Each sequence has its own committed length, ring, fresh rows and rotary phases, including tails in a partial tile."""
        from rapidtt.v41.executor import controls
        from rapidtt.v41.weight_stream import allocate_expert_mailbox
        from tools import measure
        cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(cards.close)
        tt, card = cards.tt, cards.mesh
        rng = np.random.default_rng(413)
        data = {'mtp.2.attn.kv_norm.weight': np.linspace(0.7, 1.5, 512, dtype='f'),
                'mtp.2.attn.attn_sink': rng.standard_normal(64, dtype='f')}
        storage = Storage(NS(tt=tt, cards=[card], weight=data.__getitem__), LAYOUT.draft_rank, 6)
        self.addCleanup(storage.close)
        box = allocate_expert_mailbox(tt, card)
        windows = rng.standard_normal((6*160, 512), dtype='f')
        slots = (4, 3, 5, 0, 1, 2)

        def run():
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)

        def check(output, name):
            if name and 'RAPIDTT_SIMULATED' not in os.environ:
                measure.program(cards, name, run)
            else:
                run()
            return tt.to_dtype(output.cpu(), tt.float32).to_numpy().view('I').copy()

        for k, depth, half, positions in ((4, 1, 0, (611, 2047, 160, 128)), (3, 2, 1, (130, 126, 159)),
                                          (2, 3, 0, (192, 262)), (4, 1, 1, (1, 31, 32, 127)),
                                          (2, 2, 0, (161, 5)), (6, 1, 1, (1, 64, 95, 120, 200, 1197)),
                                          (4, 2, 0, (611, 2047, 160, 126)), (4, 2, 1, (3, 31, 330, 95)), (2, 4, 1, (157, 262))):       # several launches
            g = Graph(storage, HUB, k*depth, [])
            g.draft_box = box.buffer_address()
            ring = window(g, 2)
            tt.copy_host_to_device_tensor(host_u32(tt, windows.view('I')), ring)
            rows = [pos+r for pos in positions for r in range(depth)]
            ctrl = controls(rows, np.repeat(slots[:k], depth), LONG_CONTEXT+depth)
            tt.copy_host_to_device_tensor(host_u32(tt, ctrl), g.ctrl)
            x = g.const(rng.standard_normal((g.batch, 34560), dtype='f'))
            fresh = g.temp('fresh', g.batch, 512)
            coeffs = prepare(g, x, None, None, fresh, settings(g, depth, ahead=depth), kv_norm='mtp.2.attn.kv_norm.weight',
                             fan=g.temp('fan', g.batch+2, 512))
            run()
            g.ops.clear()
            name = f'draft.heads {k}x{depth}' if min(positions) >= 126 else None
            out = g.bf16(4*g.batch, 4096)
            for j in range(k):
                heads(g, 2, half, coeffs, x, fresh, out, row_base=j*depth, rows=depth)
            old = check(out, name and name+' separate')
            g.ops.clear()
            dest = g.bf16(4*g.batch, 4096)
            blocks(g, 2, half, coeffs, x, fresh, dest, depth)
            new = check(dest, name and name+' together')
            if 'TT_METAL_MOCK_CLUSTER_DESC_PATH' not in os.environ:
                self.assertTrue(old.any())
                np.testing.assert_array_equal(new, old, err_msg=f'{k}x{depth} half {half}, {positions}')
            g.close()


if __name__ == '__main__':
    unittest.main()
