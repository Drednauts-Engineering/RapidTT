"""The local, single-card calibration path for DeepSeek V4.1. No release, old recordings or cards required."""
from contextlib import closing, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import CONFIG, MACHINE, MODEL, PRECISION
from rapidtt.v41 import reference_attention, expert_packets, expert_store
from tests.test_weights import cards
from tools.convert import __main__ as entry, resume, v41, whole
from tools.weights import calibrate, card, experts, forward, proposals

NAME = 'deepseek-v4.1-flash-1214'


class Pass(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1214)
        self.enterContext(patch.dict(sys.modules, ttnn=cards()))
        self.card = self.enterContext(closing(card.Card()))

    def x(self, *shape):
        return self.rng.normal(0, .1, shape).astype('f')

    def test_causal(self):
        n = 139       # across a window boundary and the end of a pair
        q, kv, sink, extra = self.x(n, 3, 64), self.x(n, 64), self.x(3), self.x(n, 64)
        for ratio in (0, 2, 1):
            found = forward.causal(q, kv, sink, extra if ratio else None, ratio)
            for i in (0, 1, 63, 64, 128, n-1):
                keys = kv[max(0, i+1-128):i+1]
                if ratio:
                    keys = np.concatenate([keys, extra[:(i+1)//ratio]])
                score = np.exp((q[i] @ keys.T)/8)
                ref = score @ keys/(score.sum(1)+np.exp(sink))[:, None]
                np.testing.assert_allclose(found[i], ref, atol=1e-7)
        pos = np.arange(n)
        for compressed in (False, True):
            actual = forward.rotate(q.copy(), pos, compressed)
            np.testing.assert_allclose(actual, [reference_attention.rotary(x, i, compressed) for i, x in enumerate(q)], atol=1e-7)
            np.testing.assert_allclose(forward.rotate(actual, pos, compressed, inverse=True), q, atol=1e-7)

    def test_forward(self):
        """A target source layer and two draft proposals with small matrices. Changing the second text cannot affect the first."""
        a = replace(forward.A, heads=2, head_dim=64, kv_dim=64, q_rank=32, out_groups=2, out_rank=32)
        for module in forward, proposals:
            self.enterContext(patch.object(module, 'A', a))
        w = dict(attn_q_a=(32, 64), attn_q_b=(128, 32), attn_kv=(64, 64), attn_output_a=(64, 64), attn_output_b=(64, 64),
                 attn_compressor_kv=(64, 64), attn_compressor_gate=(64, 64), attn_compressor_norm=(64,), attn_kv_a_norm=(64,),
                 attn_q_a_norm=(32,), attn_norm=(64,), attn_sinks=(2,), ffn_norm=(64,), ffn_gate_shexp=(32, 64),
                 ffn_up_shexp=(32, 64), ffn_down_shexp=(64, 32))
        for part in ('attn', 'ffn'):
            for name, shape in dict(base=(24,), scale=(3,), fn=(24, 256)).items():
                w[f'hc_{part}_{name}'] = shape
        weights = {k: self.x(*shape) for k, shape in w.items()}
        def read(name):
            return weights[name.split('.')[2]]
        def draft(name):
            name = name.split('.', 2)[-1].removesuffix('.weight')
            table = {v: k for k, v in proposals.NAMES.items()} | {'attn.attn_sink': 'attn_sinks'}
            return weights[table.get(name, name)]
        h, pre = self.x(10, 4, 64), self.x(10, 4)
        positions, _ = proposals.seeds([5, 5])
        self.assertEqual(positions.tolist(), [0, 1, 2, 3, 4]*2)
        with closing(forward.Target(self.card, NS(_whole=read), 2)) as block:
            kv = np.full((10, 64), np.nan, '<f2')
            _, cuts = next(forward.chunks([5, 5]))
            out = block.rows(h, pre, np.arange(10), cuts, kv)
            self.assertEqual(set(block.grams), {'qb', 'oa0', 'oa1', 'ob', 'gu', 'down'})
            self.assertTrue(all(np.isfinite(x).all() for x in out))
            expected = block.rows(h[:5], pre[:5], np.arange(5), cuts[:1], kv[:5])
            for x, y in zip(out, expected):
                np.testing.assert_allclose(x[:5], y, atol=1e-6)
        with closing(proposals.Draft(self.card, draft, 1)) as block:
            keys, starts = self.x(10, 64), np.array([4, 7])
            out = block.rows(h, pre, keys, positions, starts)
            self.assertEqual(set(block.grams), {'qkva', 'qb', 'oa0', 'oa1', 'ob', 'shared_gu', 'shared_down'})
            keys[:5] = np.nan
            other = block.rows(h, pre, keys, positions, starts)
            for x, y in zip(out, other):
                np.testing.assert_array_equal(x[5:], y[5:])
        x, gate, up, down = self.x(21, 64), self.x(32, 64), self.x(32, 64), self.x(64, 32)
        out = forward.expert(self.card, x, np.ones(21, 'f'), gate, up, down)
        ref = experts.swiglu(x @ gate.T, x @ up.T) @ down.T
        self.assertLess(np.linalg.norm(out-ref)/np.linalg.norm(ref), .02)

    def test_shards(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for module in expert_store, expert_packets:
            self.enterContext(patch.object(module, 'MACHINE', replace(MACHINE, weights=root)))
        bits = np.array([[2, 2, 4, 4]])
        level = replace(PRECISION, calibration=None, experts=(bits, bits), source=dict(experts='pages'), packing=dict(PRECISION.packing, files='packets'))
        shared = NS(routes=np.array([[2, 0], [3, 2]]))

        def batches(shared, place, ids, formats, official, advance):
            for e in ids:
                pages = [(k, np.arange(4, dtype='u1')) for k in experts.keys(formats[e])]
                packets = [] if e >= 2 else [(key, expert_packets.TI, bytes(64)) for key in ('gu2', 'dn2')]
                yield e, int(place[e]), pages, packets, None
        with patch.object(experts, 'batches', batches), patch.object(experts, 'EXPERTS', 4), \
             patch.object(calibrate, 'MODEL', NS(moe=NS(experts=4))):
            calibrate.advance(None, None, 0, shared, None, level, root)
        for rank in (0, 1):
            store = expert_packets.NativeStore(level, rank)
            self.assertFalse(store.has(0, rank))
            self.assertTrue(store.has(0, 2+rank))
            self.assertEqual(store.wire_formats(0, rank), (expert_packets.TI, expert_packets.TI))
            self.assertEqual(store.wire_formats(0, 2+rank), (4, 4))

    def test_interrupted(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state, calls = dict(dense={}), []
        def one(card, store, source, tokens, sizes, layer, *args):
            calls.append(layer)
            if calls == [0, 1]:
                raise InterruptedError
            return {}
        def run():
            calibrate.record(None, None, None, None, None, root, root, state, lambda: resume.save(root/'state.json', state))
        with patch.object(calibrate, 'one', one), patch.object(proposals, 'record') as record, redirect_stdout(io.StringIO()):
            with self.assertRaises(InterruptedError):
                run()
            state = json.loads((root/'state.json').read_text())
            run()
            run()
            record.assert_called_once()
        self.assertEqual(calls, [0, 1, *range(1, MODEL.depth)])


class Command(unittest.TestCase):
    def test_room_resume_and_manifest(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out, docs = root/'weights', root/'texts.txt'
        docs.write_text('calibrate with this but do not copy this')
        settings = root/'config'
        levels = settings/'precision'/NAME
        levels.mkdir(parents=True)
        original = (CONFIG/'precision'/NAME/'compact.json').read_bytes()
        (levels/'compact.json').write_bytes(original)
        (settings/'calibration_1214.npz').touch()
        (root/'model.safetensors.index.json').write_text('{"weight_map":{}}')
        self.enterContext(patch.object(v41, 'CONFIG', settings))
        self.enterContext(patch('rapidtt.formats.deepseek_v41.Tokenizer', return_value=NS(encode=lambda text, **kw: [1, 2, 3])))
        self.enterContext(patch.object(whole, 'free_ram', return_value=1 << 40))
        log = self.enterContext(redirect_stdout(io.StringIO()))
        def run(*more):
            entry.main([NAME+':compact', '--texts', str(docs), '--release', str(root), '--out', str(out), *more])
        with patch.object(whole, 'room', return_value=100), patch('sys.stderr'), self.assertRaises(SystemExit):
            run()
        self.assertFalse(out.exists())
        self.enterContext(patch.object(whole, 'room', return_value=1 << 40))
        with patch.object(v41, 'run') as convert:
            entry.main([NAME, '--plan', '--release', str(root), '--out', str(out)])
            self.assertEqual(len(convert.call_args.args[4]), 18)  # one short chunk per standard text with this tokenizer
        run('--plan')
        self.assertIn('use at least 50,000 tokens', log.getvalue())
        self.assertFalse(out.exists())
        with patch.object(whole, 'cards_here', return_value=True), patch.object(v41, 'find_spec', return_value=True), \
             patch.object(whole, 'with_runtime'), patch.object(v41.tiles, 'own_library'), patch.object(v41, 'prepare'), \
             patch.object(calibrate, 'record') as record, patch.object(calibrate, 'finish'):
            run()
            run()
            record.assert_called_once()
        profile, = [p for p in levels.glob('*.json') if p.stem != 'compact']
        self.assertIsNone(json.loads(profile.read_text())['quality'])
        self.assertEqual(original, (levels/'compact.json').read_bytes())
        self.assertNotIn(docs.read_text(), next(out.rglob('index.json')).read_text())
        self.assertFalse(any(out.rglob('working')))
        self.assertNotIn('dense_pages.json', profile.read_text())
        self.assertTrue((settings/json.loads(profile.read_text())['source']['draft.attention']).is_file())
