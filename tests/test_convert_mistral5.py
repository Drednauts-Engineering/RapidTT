"""tools/convert/mistral5.py on a small release with random numbers: the names of a set, where its numbers come from, and a share of it."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import TILE_BYTES, Weights, pack, unpack
from rapidtt.ops import backend
from rapidtt.spec import CONFIG
from tests.test_convert import write
from tools.convert import __main__ as entry, mistral5

DIM, EXPERTS, LATENT, INNER = 64, 6, 64, 128
PATTERN = 'M-M*EME'                 # blocks: layers.0 and .1, layers.2, layers.3 and .4, layers.5 and .6
LINEAR = dict(wq=(64, DIM), wk=(192, DIM), wv=(96, DIM), wo_gate=(32, DIM), wo=(DIM, 32), w_decay=(2, DIM), w_beta=(6, DIM),
              q_conv1d=(64, 4), k_conv1d=(192, 4), v_conv1d=(96, 4), o_norm=(32,))
SPARSE = {'wq': (128, DIM), 'wk': (32, DIM), 'wv': (32, DIM), 'wo': (DIM, 128), 'indexer.wq_b': (64, DIM), 'indexer.wk': (32, DIM),
          'indexer.weights_proj': (2, DIM), 'indexer.q_input_norm': (DIM,), 'indexer.k_norm': (32,)}
MOE = {'gate': (EXPERTS, DIM), 'routed_expert_down_proj': (LATENT, DIM), 'routed_expert_up_proj': (DIM, LATENT),
       'routed_expert_norm': (LATENT,), 'shared_experts.w1': (INNER, DIM), 'shared_experts.w2': (DIM, INNER)}


def shapes():
    """Of the tensors of a release in BF16."""
    def mixer(at, kind):
        return {f'{at}attention.{name}.weight': shape for name, shape in (LINEAR if kind == 'M' else SPARSE).items()} | (
            {at+'attention.decay.A_log': (2,), at+'attention.decay.dt_bias': (2,)} if kind == 'M' else
            {at+'attention.indexer.q_input_norm.bias': (DIM,), at+'attention.indexer.k_norm.bias': (32,)})

    def moe(at):
        return {at+'router_biases': (EXPERTS,)} | {f'{at}{name}.weight': shape for name, shape in MOE.items()}

    def connection(at):
        return {f'{at}_connection.{x}': (3,) for x in ('reader.read_logit', 'writer.write_logit', 'writer.discount.retention_logit')}
    found = {'tok_embeddings.weight': (100, DIM), 'output.weight': (100, DIM), 'norm.weight': (DIM,),
             'wide_residual_readout.read_logit': (3,)}
    for kind, feed, at, dense in mistral5.blocks(dict(hybrid_layer_pattern=PATTERN)):
        found |= {at+'attention_norm.weight': (DIM,)} | mixer(at, kind) | connection(at+'attention')
        if feed:
            f = at if feed == 'E' else dense
            found |= {f+'ffn_norm.weight': (DIM,)} | connection(f+'ffn')
            found |= {f+'ffn.ffn.w1.weight': (INNER, DIM), f+'ffn.ffn.w2.weight': (DIM, INNER)} if feed == '-' else \
                moe(f) | {f+'shortcut_moe_reader.read_logit': (3,), f+'shortcut_moe_pre_norm.weight': (DIM,)}
    at = 'mtp_layers.0.'
    found |= {f'{name}.weight': (DIM,) for name in ('mtp_norm', 'mtp_norm_e', 'mtp_norm_h', at+'attention_norm', at+'ffn_norm',
                                                    at+'shortcut_moe_pre_norm')}
    return found | {'mtp_linear.weight': (DIM, 2*DIM)} | mixer(at, '*') | moe(at)


def write_experts(path, seed):
    """MXFP4 for the blocks with experts: bytes [outputs, inputs/2], and exponents for 32 inputs."""
    rng, made, head, data = np.random.default_rng(seed), {}, {}, b''
    for at in 'layers.3.', 'layers.5.', 'mtp_layers.0.':
        for e in range(EXPERTS):
            for w, outputs, inputs in ('w1', INNER, LATENT), ('w2', LATENT, INNER):
                name = f'{at}experts.{e}.{w}.weight'
                made[name] = rng.integers(0, 256, (outputs, inputs//2), np.uint8)
                made[name+'_scale'] = rng.integers(110, 130, (outputs, inputs//32), np.uint8)
    for name, x in made.items():
        head[name] = dict(dtype='U8', shape=x.shape, data_offsets=[len(data), len(data)+x.nbytes])
        data += x.tobytes()
    head = json.dumps(head).encode()
    head += b' '*(-len(head) % 8)
    path.write_bytes(len(head).to_bytes(8, 'little')+head+data)
    return {name: mistral5.mxfp4(x, made[name+'_scale']) for name, x in made.items() if not name.endswith('_scale')}


def sigmoid(x):
    return 1/(1+np.exp(-x.astype('d')))


class Toy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        cls.folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.t = write(cls.folder/'release', 1, shapes()) | write_experts(cls.folder/'release/experts.safetensors', 2)
        params = json.loads((CONFIG/'models/mistral-5-nano.json').read_text()) | dict(hybrid_layer_pattern=PATTERN)
        params['moe'] |= dict(num_experts=EXPERTS, expert_latent_dim=LATENT, expert_hidden_dim=INNER)
        cls.forget = params['residual']['wide_residual']['retention']['max_forget']
        (cls.folder/'release/params.json').write_text(json.dumps(params))

    def make(self, name, *more):
        with redirect_stdout(io.StringIO()):
            entry.main(['mistral-5-nano', '--release', str(self.folder/'release'), '--out', str(self.folder/name), *more])
        return Weights(self.folder/name)

    def wanted(self, inner=slice(None)):
        """The set before it is rounded: the names and shapes that nn/ and nets/ read, [inputs, outputs]. inner: of the experts."""
        t = self.t

        def side(*names):
            return np.concatenate([t[name+'.weight'] for name in names]).T

        def mixer(at, kind):
            a = at+'attention.'
            if kind == 'M':
                return {**{mine: side(a+theirs) for mine, theirs in dict(q='wq', k='wk', v='wv', z='wo_gate', out='wo', a='w_decay',
                                                                         b='w_beta').items()},
                        'taps': side(a+'q_conv1d', a+'k_conv1d', a+'v_conv1d'), 'norm': t[a+'o_norm.weight'][None],
                        'decay': np.stack([t[a+'decay.A_log'], t[a+'decay.dt_bias']])}
            i = a+'indexer.'
            return dict(q=side(a+'wq'), kv=side(a+'wk', a+'wv'), out=side(a+'wo'), iq=side(i+'wq_b'), ik=side(i+'wk'),
                        share=side(i+'weights_proj'), **{f'{mine}_norm': np.stack([t[f'{i}{theirs}.{x}'] for x in ('weight', 'bias')])
                                                         for mine, theirs in (('iq', 'q_input_norm'), ('ik', 'k_norm'))})

        def moe(at):
            up, down = ([t[f'{at}experts.{e}.{w}.weight'] for e in range(EXPERTS)] for w in ('w1', 'w2'))
            return {'mlp.router': side(at+'gate'), 'mlp.bias': t[at+'router_biases'][None], 'mlp.into': side(at+'routed_expert_down_proj'),
                    'mlp.outof': side(at+'routed_expert_up_proj'), 'mlp.norm': t[at+'routed_expert_norm.weight'][None],
                    'mlp.up': np.concatenate([x[inner].T for x in up]), 'mlp.down': np.concatenate([x[:, inner].T for x in down]),
                    'shared.up': side(at+'shared_experts.w1'), 'shared.down': side(at+'shared_experts.w2')}

        def write(at):
            at += '_connection.writer.'
            return 1-self.forget*sigmoid(-t[at+'discount.retention_logit']), 2*sigmoid(t[at+'write_logit'])
        found = {'embed': t['tok_embeddings.weight'], 'head': side('output'), 'head.few': side('output'), 'norm': t['norm.weight'][None],
                 'read': sigmoid(t['wide_residual_readout.read_logit'])[None]}
        for b, (kind, feed, at, dense) in enumerate(mistral5.blocks(dict(hybrid_layer_pattern=PATTERN))):
            have, f, shares = {f'mixer.{x}': a for x, a in mixer(at, kind).items()}, at if feed == 'E' else dense, np.zeros((7, 3))
            have['mixer_norm'] = t[at+'attention_norm.weight'][None]
            shares[0], shares[3:5] = sigmoid(t[at+'attention_connection.reader.read_logit']), write(at+'attention')
            if feed:
                have['ffn_norm'] = t[f+'ffn_norm.weight'][None]
                shares[2], shares[5:] = sigmoid(t[f+'ffn_connection.reader.read_logit']), write(f+'ffn')
            if feed == 'E':
                have |= moe(f) | {'mlp_norm': t[f+'shortcut_moe_pre_norm.weight'][None]}
                shares[1] = sigmoid(t[f+'shortcut_moe_reader.read_logit'])
            elif feed:
                have |= {'dense.up': side(f+'ffn.ffn.w1'), 'dense.down': side(f+'ffn.ffn.w2')}
            found |= {f'layers.{b}.{name}': x for name, x in (have | {'streams': shares}).items()}
        at, token, hidden = 'mtp_layers.0.', *np.split(t['mtp_linear.weight'], 2, 1)
        have = {f'mixer.{x}': a for x, a in mixer(at, '*').items()} | moe(at) | {
            mine: t[f'{at}{theirs}.weight'][None] for mine, theirs in dict(mixer_norm='attention_norm', ffn_norm='ffn_norm',
                                                                           mlp_norm='shortcut_moe_pre_norm').items()}
        return found | {f'draft.layers.0.{name}': x for name, x in have.items()} | {
            'draft.token': token.T, 'draft.hidden': hidden.T, 'draft.norm': t['mtp_norm.weight'][None], 'draft.head': np.split(side('output'), 2, 1)[0],
            'draft.token_norm': t['mtp_norm_e.weight'][None], 'draft.hidden_norm': t['mtp_norm_h.weight'][None]}

    def check(self, made, want):
        self.assertEqual({name: made.shape(name) for name in made.tensors}, {name: x.shape for name, x in want.items()})
        for name, x in want.items():
            format = made.format(name)
            got = unpack(made.tiles(name).reshape(-1, TILE_BYTES[format]), format, x.shape)
            np.testing.assert_array_equal(got, unpack(pack(x, format), format, x.shape), name)
            if format == 'mxfp4':
                np.testing.assert_array_equal(got, x, name)

    def test_every_value(self):
        made = self.make('all', '--layers', '0-3')
        self.check(made, self.wanted())
        self.assertEqual({made.format(f'layers.2.mlp.{x}') for x in ('up', 'down')}, {'mxfp4'})
        self.assertEqual((made.about['layers'], made.about['releases']), ([0, 1, 2, 3], {'mistral-5-nano': ['toys/release', '0123abcd']}))
        self.assertEqual({path.stem for path in made.folder.glob('*.bin')}, {
            'ends', 'head-few', 'draft', 'draft-experts', *(f'block-{b:02d}' for b in range(4)), 'block-02-experts', 'block-03-experts'})

    def test_where_the_experts_are(self):
        """What live.npz and often.npz are made for: all layers that have experts, the draft block too. An engine that misses one of them there does not start."""
        made = self.make('names', '--layers', '0-3')
        names = mistral5.experts(json.loads((self.folder/'release/params.json').read_text()))
        self.assertEqual({*names}, {name.removesuffix('.up') for name in made.tensors if name.endswith('.mlp.up')})
        for at in names.values():
            self.assertIn(f'{at}experts.0.w1.weight', self.t)

    def test_share_of_a_host(self):
        for i, inner in enumerate((slice(0, INNER//2), slice(INNER//2, INNER))):
            made = self.make(f'share-{i}', '--layers', '3-3', '--share', f'{i}/2')
            others = tuple(f'layers.{b}.' for b in range(3))
            self.check(made, {name: x for name, x in self.wanted(inner).items() if not name.startswith(others)})
            self.assertEqual([made.inner(2*i+card, 4) for card in (0, 1)], [(0, 2), (1, 2)])
            with self.assertRaises(ValueError):
                made.inner(2*(1-i), 4)

    def small_up(self, release, cache):
        """The fixture has none of a reference model's dimensions. Give every Up different tiles of the full set."""
        cache.mkdir()
        (cache/'index.json').write_text(json.dumps(dict(about={}, files={})))
        for at in mistral5.experts(release.params).values():
            data = np.stack([pack(self.t[f'{at}experts.{i}.w1.weight'].T, 'bfp2_t') for i in range(EXPERTS)])
            data.tofile(cache/f'{at}bin')
        return dict(rows=0)

    def test_beside_another_level(self):
        """Only what differs is made. With links to the files of the other set it is the same as one that was made alone."""
        self.enterContext(patch.object(mistral5, 'calibrate', self.small_up))
        more = '--layers', '0-3', '--share', '1/2'
        standard = self.make('standard', *more)
        for level in 'compact',:
            alone = self.make(level+'-alone', '--level', level, *more)
            made = self.make(level, '--level', level, *more, '--beside', str(standard.folder))
            links = (made.folder/'links').read_text().split()
            for path in links:
                (made.folder/Path(path).name).hardlink_to(made.folder/path)
            self.assertIn('../standard/block-02-experts.bin', links)
            if level == 'compact':
                self.assertIsNone(made.often)
                self.assertEqual(json.loads((made.folder/'index.json').read_text())['definition'], 2)
                for name, at in mistral5.experts(json.loads((self.folder/'release/params.json').read_text())).items():
                    self.assertEqual(made.format(name+'.up'), 'bfp2_t')
                    self.assertEqual(made.format(name+'.down'), 'mxfp4')
                    full = np.fromfile(self.folder/f'compact.up/{at}bin', np.uint8).reshape(EXPERTS*LATENT//32, INNER//32, -1)
                    np.testing.assert_array_equal(made.tiles(name+'.up'), full[:, INNER//64:])
            self.assertEqual({path.stem for path in made.folder.glob('*.bin')}, {t['file'] for t in made.tensors.values()})
            self.assertEqual({name for name, t in made.tensors.items() if t['file'].startswith(level)},
                             {name for name, t in alone.tensors.items() if t['format'] != standard.tensors.get(name, dict(format=None))['format']})
            self.assertEqual({name: (made.shape(name), made.format(name)) for name in made.tensors}, {name: (alone.shape(name), alone.format(name)) for name in alone.tensors})
            for name in alone.tensors:
                np.testing.assert_array_equal(made.tiles(name), alone.tiles(name), name)
            self.assertEqual((made.inner(3, 4), made.about['beside']['level']), ((1, 2), 'standard'))

    def test_flash_rows(self):
        """Both hosts get marks for the new format in live's order, not the half of the rows of the set beside them."""
        from tools.convert import live, often
        flash = json.loads((CONFIG/'models/mistral-5-flash.json').read_text())
        self.assertTrue(often.collect(flash))
        self.assertFalse(often.collect(json.loads((CONFIG/'models/mistral-5-nano.json').read_text())))
        flash['moe'] |= dict(num_experts=EXPERTS, expert_hidden_dim=INNER)
        shape = live.shape_of(flash, 2)
        names = mistral5.experts(json.loads((self.folder/'release/params.json').read_text()))
        more = '--layers', '0-3', '--share', '0/2'
        standard = self.make('standard-rows', *more)
        np.savez(standard.folder/'often.npz', shares=np.array(2))
        arrays = dict(shares=np.array(2), whole=np.array(1))
        for name in names:
            arrays[name+'.units'] = np.ones(EXPERTS, np.uint8)
            for i in range(2):
                arrays[f'{name}.slots.{i}'] = np.empty(0, '<u2')
        np.savez(standard.folder/'live.npz', **arrays)

        def with_counts(release, cache):
            recipe = self.small_up(release, cache)
            for at in names.values():
                values = np.r_[np.arange(64), np.arange(64)[::-1]]
                np.save(cache/f'{at}on.npy', np.tile(values, (EXPERTS, 1)).astype(np.uint16))
            return recipe
        self.enterContext(patch.object(mistral5, 'calibrate', with_counts))
        self.enterContext(patch.object(often, 'collect', return_value=True))
        self.enterContext(patch.object(live, 'shape_of', return_value=shape))
        self.enterContext(patch.object(live, 'make', return_value=arrays))
        for key, beside in [('new', ()), ('linked', ('--beside', str(standard.folder)))]:
            made = self.make(key+'-rows', '--level', 'compact', *more, *beside)
            if beside:
                links = (made.folder/'links').read_text().split()
                self.assertIn('../standard-rows/live.npz', links)
                self.assertNotIn('../standard-rows/often.npz', links)
            for name in names:
                for i in range(2):
                    for marks in made.often.marks(name, i).values():
                        wanted = np.r_[np.zeros(16), np.ones(48)]
                        np.testing.assert_array_equal(np.unpackbits(marks, bitorder='little'), wanted[::-1] if i else wanted)

    def test_inputs(self):
        """Document boundaries, truncation, and no body in the recipe."""
        from tools.convert.calibration_inputs import inputs
        texts = [('none', ''), ('first', 'private'), ('second', 'more')]
        chunks, recipe = inputs(iter(texts), lambda s: list(s.encode()), 5, 9)
        self.assertEqual([len(s) for s in chunks], [5, 2, 2])
        self.assertEqual([s['kind'] for s in recipe['documents']], ['first', 'second'])
        self.assertEqual(recipe['rows'], 9)
        self.assertNotIn('private', json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, 'no calibration text'):
            inputs([], str.encode)

    def test_what_a_model_does_not_have(self):
        for args in ('muse-glimmer-1.5', '--share', '0/2'), ('mistral-5-nano', '--ngrams'), ('mistral-5-nano', '--share', '2/2'):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                entry.main([*args, '--out', str(self.folder/'none')])


if __name__ == '__main__':
    unittest.main()
