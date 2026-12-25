"""tools/convert/qwen4.py on a small release with random weights: the names of a set, where its numbers come from, and how exact they are.
tests/check_qwen4_weights.py does the same with the real one."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn.weights import Weights, unpack
from rapidtt.ops import backend
from tests.check_qwen4_weights import check, check_ngrams
from tests.reference.qwen4 import toy_config, write_toy
from tools.convert import __main__ as entry, qwen4 as convert
from tools.convert.release import Release

TINY = dict(hidden_size=64, hc_lowrank=32, head_dim=64, indexer_head_dim=32, indexer_budget=16, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, ple_embed_dim=256, vocab_size=128, num_experts=16)
READ = {'norm': (1, 256), 'down': (256, 32), 'up': (32, 256)}
PARTS = {
    'mixer_read': {**READ, 'inject': (256, 4)}, 'moe_read': {**READ, 'inject': (256, 4)}, 'moe': {'router': (64, 17)},
    'experts': {'up': (16*64, 64), 'down': (16*32, 64)}, 'shared': {'up': (64, 64), 'down': (32, 64)}}
LINEAR = dict(q=(64, 64), k=(64, 64), v=(64, 128), z=(64, 128), a=(64, 4), b=(64, 4), out=(128, 64), taps=(4, 256), decay=(2, 4),
              norm=(1, 128))
SPARSE = dict(q=(64, 512), kv=(64, 256), iq=(64, 128), ik=(64, 32), out=(256, 64), q_norm=(1, 64), k_norm=(1, 64), iq_norm=(1, 32), ik_norm=(1, 32))
NGRAM = dict(key=(256, 256), value=(256, 64), key_norm=(1, 256), query_norm=(1, 256), conv_norm=(1, 256), taps=(4, 256))
BF16, FP32 = {'embed', 'router', 'a', 'b', 'iq', 'ik', 'inject', 'taps'}, {'decay'}


def names(prefix, parts):
    return {f'{prefix}.{part}.{name}': shape for part, some in parts.items() for name, shape in some.items()}


class Toy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        cls.folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_toy(cls.folder/'release', toy_config(**TINY))
        cls.release = Release(cls.folder/'release')

    def make(self, name, *more):
        with redirect_stdout(io.StringIO()):
            entry.main(['qwen4-35b-a3b', '--release', str(self.folder/'release'), '--out', str(self.folder/name), *more])
        return self.folder/name

    def test_a_set(self):
        expect = {'embed': (128, 64), 'head': (64, 128), 'draft.embed_norm': (1, 64), 'draft.hidden_norm': (1, 256),
                  'draft.embed': (64, 64), 'draft.hidden': (64, 64), 'draft.head': (64, 128), **names('read', {'x': READ}),
                  **names('draft.read', {'x': READ})}
        expect = {name.replace('read.x.', 'read.'): shape for name, shape in expect.items()}
        for at in 'layers.0', 'layers.1', 'layers.3':
            expect |= names(at, {**PARTS, 'mixer': LINEAR})
        expect |= names('layers.1', dict(ngram=NGRAM))
        expect |= names('layers.2', {**PARTS, 'mixer': SPARSE}) | names('draft.layers.0', {**PARTS, 'mixer': SPARSE})
        for profile, experts in ('standard', 'bfp4'), ('high', 'bfp8'):
            made = Weights(self.make(profile, '--level', profile, '--layers', '0-3'))
            check(self.release, made.folder, note=lambda line: None)
            self.assertEqual({name: made.shape(name) for name in made.tensors}, expect)
            for name in expect:
                last = name.split('.')[-1]
                want = experts if '.experts.' in name else 'bfp4' if name == 'draft.head' else 'bf16' if name == 'embed' or last in BF16-{'embed'} else \
                    'fp32' if last in FP32 or last.endswith('norm') else 'bfp8'
                self.assertEqual(made.format(name), want, name)
            self.assertEqual((made.about['level'], made.about['layers']), (profile, [0, 1, 2, 3]))

    def test_some_layers(self):
        made = Weights(self.make('some', '--layers', '1-2'))
        self.assertEqual({name.split('.')[1] for name in made.tensors if name.startswith('layers.')}, {'1', '2'})
        self.assertIn('head', made.tensors)

    def test_order_of_the_outputs(self):
        """Where heads and halves stand next to each other."""
        tensors, r, top = convert.Tensors(self.release), self.release, 'model.language_model.layers.'
        k, v = (r(f'{top}2.self_attn.{x}_proj.weight') for x in 'kv')
        np.testing.assert_array_equal(tensors('layers.2.mixer.kv').T, np.concatenate([k[:64], v[:64], k[64:], v[64:]]))
        qkv = r(top+'0.linear_attn.in_proj_qkv.weight')
        np.testing.assert_array_equal(np.concatenate([tensors(f'layers.0.mixer.{x}') for x in 'qkv'], 1).T, qkv)
        np.testing.assert_array_equal(tensors('layers.0.mixer.norm')[0], np.tile(r(top+'0.linear_attn.norm.weight'), 4))
        at, norm = top+'0.attn_hyper_connection.', 1+r(top+'0.attn_hyper_connection.hc_norm.weight')
        np.testing.assert_array_equal(tensors('layers.0.mixer_read.norm')[0], norm)
        for mine, theirs in ('down', 'input_mix_weight_down'), ('inject', 'block_inject_weight'):
            np.testing.assert_allclose(tensors('layers.0.mixer_read.'+mine), r(f'{at}{theirs}.weight').T*norm[:, None]/4, 1e-6)
        np.testing.assert_array_equal(tensors('layers.0.mixer_read.up').T, r(at+'input_mix_weight_up.weight'))
        np.testing.assert_array_equal(tensors('layers.0.moe.router')[:, 16], r(top+'0.mlp.shared_expert_gate.weight')[0])
        up = r(top+'2.mlp.experts.gate_up_proj')
        np.testing.assert_array_equal(tensors.expert('layers.2.experts.up', 5), up[5].T)
        np.testing.assert_array_equal(tensors('layers.2.experts.up', 300, 500), np.concatenate(list(up.swapaxes(1, 2)))[300:500])

    def test_the_table_of_the_ngrams(self):
        check_ngrams(self.release, self.make('table', '--ngrams'), note=lambda line: None)
        x = (np.random.default_rng(2).standard_normal((70, 64), 'f')*2.**np.arange(-30, 34)).astype('f')
        x = (x.view('<u4') >> 16).astype('<u2')
        made = convert.pack_rows(x)
        self.assertEqual(made.shape, (70, 68))
        want = unpack(convert.tiles.pack(np.pad(convert.fp32(x), ((0, 26), (0, 0))), 'bfp8'), 'bfp8', (70, 64))
        code = made[:, 4:].reshape(70, 4, 16)
        got = np.where(code & 128, -1, 1)*(code & 127)/64*2.**(made[:, :4, None].astype(int)-127)
        np.testing.assert_array_equal(got, want.reshape(70, 4, 16))


if __name__ == '__main__':
    unittest.main()
