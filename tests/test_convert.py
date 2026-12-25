"""tools/convert: a small release with random numbers becomes the set that the parts of nn/ read."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from shutil import copytree
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import BITS, TILE_BYTES, Weights, Writer, pack, unpack
from rapidtt.ops import backend
from rapidtt.spec import CONFIG, MACHINE
from rapidtt.spec.precision import Formats
from tools.convert import __main__ as convert, again, fit, release, tiles

TEXT = 'model.language_model.'


def write(folder, seed, shapes):
    """A release of random numbers in BF16, in two files. Returns them in FP32."""
    rng, tensors = np.random.default_rng(seed), {}
    folder.mkdir()
    (folder/'REVISION').write_text(f'toys/{folder.name} 0123abcd\n')
    for part in range(2):
        head, data = {'__metadata__': {'format': 'pt'}}, b''
        for name, shape in list(shapes.items())[part::2]:
            x = rng.standard_normal(shape, 'f')*np.exp(rng.standard_normal((*shape[:-1], 1), 'f'))
            x = (x.view('<u4') >> 16).astype('<u2')
            head[name] = dict(dtype='BF16', shape=shape, data_offsets=[len(data), len(data)+x.nbytes])
            data += x.tobytes()
            tensors[name] = (x.astype('<u4') << 16).view('f')
        head = json.dumps(head).encode()
        head += b' '*(-len(head) % 8)
        (folder/f'model-{part}.safetensors').write_bytes(len(head).to_bytes(8, 'little')+head+data)
    return tensors


def moment(seed, n):
    """Of inputs that depend on each other. One of them is always zero."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((4*n, n), 'f') @ (np.eye(n, dtype='f')+.3*rng.standard_normal((n, n), 'f'))*np.exp(rng.standard_normal(n, 'f'))
    x[:, 5] = 0
    return x.T @ x/len(x)


class Revision(unittest.TestCase):
    def test_what_the_directory_says(self):
        """What `hf download` leaves for every file: the commit, a tag and a time. Without anything a release can be converted, too."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()/'some-model'
        folder.mkdir()
        self.assertEqual(release.Release(folder).revision, ['some-model', 'unknown'])
        kept = folder/'.cache/huggingface/download'
        kept.mkdir(parents=True)
        for name in 'config.json', 'model-0.safetensors':
            (kept/f'{name}.metadata').write_text('89abcdef\n"0011"\n1798124547.1\n')
        self.assertEqual(release.Release(folder).revision, ['some-model', '89abcdef'])
        (folder/'REVISION').write_text('toys/some 0123abcd\n')
        self.assertEqual(release.Release(folder).revision, ['toys/some', '0123abcd'])


class Packed(unittest.TestCase):
    """Releases in 4 bits: any part of a matrix, by the formulas of the releases."""
    def test_values(self):
        folder, rng = Path(self.enterContext(tempfile.TemporaryDirectory())), np.random.default_rng(1)
        q = rng.integers(0, 16, (6, 64), np.uint8)
        scale, offset = rng.uniform(.01, .02, (6, 2)).astype('<f2'), rng.uniform(-9, -6, (6, 2)).astype('<f2')
        small, whole = rng.integers(1, 120, (6, 4), np.uint8), np.array([.003], '<f4')
        codes = (q[:, ::2] | q[:, 1::2] << 4).astype('u1')          # the even input in the low bits
        head, data = {}, b''
        for name, kind, x in (('a.weight_packed', 'U8', codes), ('a.weight_scale', 'F16', scale), ('a.weight_offset', 'F16', offset),
                              ('b.weight', 'U8', codes), ('b.weight_scale', 'F8_E4M3', small), ('b.weight_scale_2', 'F32', whole)):
            head[name] = dict(dtype=kind, shape=x.shape, data_offsets=[len(data), len(data)+x.nbytes])
            data += x.tobytes()
        head = json.dumps(head).encode()
        head += b' '*(-len(head) % 8)
        (folder/'m.safetensors').write_bytes(len(head).to_bytes(8, 'little')+head+data)
        (folder/'REVISION').write_text('toys/packed 0123abcd')
        r = release.Release(folder)
        magnitude = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])[q % 8]*np.where(q > 7, -1, 1)
        fp8 = np.where(small > 7, 1+small % 8/8, small % 8/8)*2.**(np.maximum(small//8, 1).astype(int)-7)
        want = dict(a=(q+offset.repeat(32, 1).astype('f'))*scale.repeat(32, 1).astype('f'), b=magnitude*fp8.repeat(16, 1)*whole)
        for name, x in want.items():
            got = r.raw(name+'.weight')
            self.assertEqual((got.shape, len(got)), (x.shape, 6))
            np.testing.assert_allclose(r(name+'.weight'), x, 1e-6)
            for at in (slice(2, 5), (slice(None), slice(8, 41)), (np.array([4, 1]), slice(33, 64))):
                np.testing.assert_allclose(got[at], x[at], 1e-6, err_msg=f'{name} {at}')


@unittest.skipUnless(os.environ.get('RAPIDTT_LIB'), 'librapidtt.so')
class Fit(unittest.TestCase):
    def setUp(self):
        self.w, self.h = np.random.default_rng(1).standard_normal((70, 100), 'f'), moment(2, 70)

    def fit(self, h, format):
        return unpack(fit.Fit(h)(self.w, format), format, self.w.shape)

    def nearest(self, w, format):
        """As pack() rounds it, but that in 2 and 4 bits the largest value of a group may also be cut off for the good of the others."""
        packed = unpack(pack(w, format), format, w.shape)
        if format == 'bfp8':
            return packed
        size, top = np.pad(np.abs(w), ((0, 0), (0, -w.shape[1] % 16))).reshape(len(w), -1, 16), 2**(BITS[format]-1)-1
        unit = np.exp2(np.floor(np.log2(np.maximum(size.max(-1, keepdims=True), 1e-30)))-1-(BITS[format]-2))
        cut = (np.minimum(np.rint(size/unit), top)*unit).reshape(len(w), -1)[:, :w.shape[1]]*np.sign(w)
        off = [np.add.reduceat(np.square(q-w), np.arange(0, w.shape[1], 16), 1) for q in (cut, packed)]
        return np.where(np.repeat(off[0] < off[1], 16, 1)[:, :w.shape[1]], cut, packed).astype('f')

    def one_by_one(self, format):
        """What the first lines of fit.py say, in FP64 and with nearest() for every input."""
        order = np.argsort(np.diagonal(self.h), kind='stable')
        h, w = self.h[order][:, order].astype('d'), self.w[order]
        r, q = np.linalg.cholesky(h+fit.DAMP*np.trace(h)/len(h)*np.eye(len(h))).T, np.empty_like(w)
        for i in reversed(range(len(w))):
            q[i:i+1] = self.nearest(w[i:i+1]+r[i:i+1, i+1:]/r[i, i] @ (w-q)[i+1:], format)
        return q[np.argsort(order)]

    def test_every_value(self):
        for format in ('bfp2', 'bfp4', 'bfp8'):
            for block, outputs in ((256, 512), (24, 32)):
                with patch.multiple(fit, BLOCK=block, OUTPUTS=outputs):
                    np.testing.assert_array_equal(self.fit(self.h, format), self.one_by_one(format), f'{format} {block}')

    def test_error(self):
        near, fitted = self.nearest(self.w, 'bfp4'), self.fit(self.h, 'bfp4')
        off, less = (np.trace((q-self.w).T @ self.h @ (q-self.w)) for q in (near, fitted))
        self.assertLess(less, off/2)
        np.testing.assert_array_equal(fitted[5], near[5])           # its input is always zero

    def test_inputs_that_do_not_depend_on_each_other(self):
        for h in (np.eye(70), np.zeros((70, 70)), np.diag(np.arange(70.))):
            np.testing.assert_array_equal(self.fit(h, 'bfp4'), self.nearest(self.w, 'bfp4'))
            np.testing.assert_array_equal(fit.Fit(h)(self.w, 'bfp8'), pack(self.w, 'bfp8'))
        off = [np.square(q-self.w).mean() for q in (self.nearest(self.w, 'bfp4'), unpack(pack(self.w, 'bfp4'), 'bfp4', self.w.shape))]
        self.assertLess(off[0], .95*off[1])

    def test_matrices_below_each_other(self):
        """Experts: each has its own inputs, or some share them. A set has them as one matrix."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        w, a, b = np.random.default_rng(3).standard_normal((3*64, 96), 'f'), moment(4, 64), moment(5, 64)
        np.save(folder/'a.npy', a), np.save(folder/'b.npy', b)
        (folder/'index.json').write_text(json.dumps(dict(about={}, files=dict(up=['a.npy', 'b.npy', 'a.npy']))))
        got, each = fit.Moments(folder)['up'], np.split(w, 3)
        want = np.concatenate([fit.Fit(h)(x, 'bfp4') for h, x in zip((a, b, a), each)])
        np.testing.assert_array_equal(got(w, 'bfp4'), want)
        w8 = tiles.pack(w, 'bfp8').reshape(6, 3, -1)            # as again.py gives it
        each = [unpack(t.reshape(-1, 1088), 'bfp8', (64, 96)) for t in np.split(w8, 3)]
        want = np.concatenate([fit.Fit(h)(x, 'bfp4') for h, x in zip((a, b, a), each)])
        np.testing.assert_array_equal(got(again.Values(w8, 'bfp8'), 'bfp4'), want)

    def test_from_a_set_with_more_bits(self):
        """again.py: a tensor that keeps its format stays, a matrix with a moment is rounded for it, the others to the nearest. Stopped
        after every file, and also in the middle of one, it goes on and makes the same."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        first, w = Writer(folder/'high', dict(model='toy', level='high')), np.random.default_rng(3).standard_normal((96, 1056), 'f')
        for name, format in dict(fits='bfp8', other='bfp8', stays='bfp8', norms='bf16', free='bfp8').items():
            first.add(name, w, format, file=name[:1])
        first.close()
        (folder/'moments').mkdir()
        np.save(folder/'moments/a.npy', h := moment(4, 96))
        (folder/'moments/index.json').write_text(json.dumps(dict(about=dict(tokens=5), files=dict(fits='a.npy'))))
        source, moments = Weights(folder/'high'), fit.Moments(folder/'moments')
        w8 = unpack(source.tiles('fits').reshape(-1, 1088), 'bfp8', w.shape)
        np.testing.assert_array_equal(again.Values(source.tiles('fits'), 'bfp8')[:, slice(32, 96)], w8[:, 32:96])
        formats, calls = Formats('low', dict(stays='bfp8', **{'*': 'bfp4'}), None), 1
        with patch('builtins.print'):
            self.assertTrue(again.convert([source], folder/'low', formats, moments, dict(level='low')))
            while not again.convert([source], folder/'slow', formats, moments, dict(level='low'), 0):
                calls += 1
                (folder/f'slow/{"osn"[min(calls-2, 2)]}.bin').write_bytes(b'half a file')       # stopped in the middle of the next one
        self.assertEqual(calls, 4)
        made = Weights(folder/'low')
        self.assertEqual(made.about, dict(model='toy', level='low', formats=dict(stays='bfp8', **{'*': 'bfp4'}), rounding='fitted',
                                          damping=fit.DAMP, moments=dict(tokens=5), nearest=['other', 'free']))
        four = pack(w8, 'bfp4')
        want = dict(fits=fit.Fit(h)(w8, 'bfp4'), other=four, stays=pack(w, 'bfp8'), norms=pack(w, 'bf16'), free=four)
        for name, x in want.items():
            np.testing.assert_array_equal(made.tiles(name).reshape(x.shape), x, name)
        files = [sorted((p.name, p.read_bytes()) for p in (folder/name).iterdir()) for name in ('low', 'slow')]
        self.assertEqual([x for x, _ in files[0]], [x for x, _ in files[1]])
        self.assertTrue(files[0] == files[1], 'the set that was made in parts is another one')
        # From two sets: what the first has in the format of the level, and the rest from the second. Nothing is rounded
        formats = Formats('both', dict(other='bfp8') | formats.value, None)
        with patch('builtins.print'), patch.object(again, 'nearest', None):
            self.assertTrue(again.convert([source, made], folder/'both', formats, {}, dict(level='both')))
        both = Weights(folder/'both')
        self.assertEqual(both.about, made.about | dict(level='both', formats=formats.value))
        for name in want:
            np.testing.assert_array_equal(both.tiles(name), (source if name == 'other' else made).tiles(name), name)


class Glimmer(unittest.TestCase):
    """96 numbers in a row, 4 heads of 32, 160 inner numbers, 100 tokens. The draft model has 2 KV heads and not 1, and 3 taps."""
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        cls.root = root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        config, draft, processor = (json.loads((CONFIG/f'models/muse-glimmer-1.5{x}.json').read_text())
                                    for x in ('', '/draft', '/processor'))
        sizes = dict(hidden_size=96, intermediate_size=160, head_dim=32, num_attention_heads=4, vocab_size=100)
        config['text_config'] |= sizes | dict(num_key_value_heads=1, num_hidden_layers=2, layer_rope_theta=[500000., 0],
                                              layer_types=['sliding_attention', 'full_attention'])
        draft |= sizes | dict(num_key_value_heads=2, num_hidden_layers=1, max_window_layers=1, layer_types=['sliding_attention'],
                              num_target_layers=2)
        draft['dflash_config'] |= dict(target_layer_ids=[0, 1, 1], selector_rank=40)
        copytree(CONFIG/'precision/muse-glimmer-1.5', root/'precision/toy')
        (root/'models/toy').mkdir(parents=True)
        mixed = dict(quality=None, value={'draft.*': 'bfp2', '*.down': 'bfp8', '*': 'bfp4'})
        for path, values in {'models/toy': config, 'models/toy/draft': draft, 'models/toy/processor': processor,
                             'precision/toy/mixed': mixed}.items():
            (root/f'{path}.json').write_text(json.dumps(values))

        both = {'self_attn.q_proj': (128, 96), 'self_attn.o_proj': (96, 128), 'mlp.gate_proj': (160, 96), 'mlp.up_proj': (160, 96),
                'mlp.down_proj': (96, 160), 'input_layernorm': (96,), 'post_attention_layernorm': (96,)}
        own = both | {'self_attn.k_proj': (32, 96), 'self_attn.v_proj': (32, 96), 'self_attn.gate_proj': (128, 96),
                      'pre_feedforward_layernorm': (96,), 'post_feedforward_layernorm': (96,)}
        more = both | {'self_attn.k_proj': (64, 96), 'self_attn.v_proj': (64, 96), 'self_attn.q_norm': (32,), 'self_attn.k_norm': (32,),
                       'attention_conv.kernel_projection': (24, 96), 'mlp_conv.kernel_projection': (24, 96)}
        cls.body = write(root/'body', 1, {
            'lm_head.weight': (100, 96), TEXT+'embed_tokens.weight': (100, 96), TEXT+'norm.weight': (96,),
            'model.vision_projection.weight': (96, 64),
            **{f'{TEXT}layers.{i}.{name}.weight': shape for i in range(2) for name, shape in own.items()}})
        cls.draft = write(root/'draft', 2, {
            'fc.weight': (96, 288), 'hidden_norm.weight': (96,), 'norm.weight': (96,), 'candidate_selector.predecessor_codebook': (100, 40),
            'candidate_selector.successor_codebook': (100, 40), 'candidate_selector.hidden_projection.weight': (40, 96),
            'layers.0.attention_conv.base_kernel': (2, 2, 96), 'layers.0.mlp_conv.base_kernel': (2, 2, 96),
            **{f'layers.0.{name}.weight': shape for name, shape in more.items()}})

    def wanted(self):
        """The set before it is rounded: the names and shapes that nn/ and nets/ read, [inputs, outputs]."""
        def layer(at, t, norms, **more):
            names = dict(q='self_attn.q_proj', k='self_attn.k_proj', v='self_attn.v_proj', out='self_attn.o_proj', **more)
            return {'norms': np.stack([t[f'{at}{x}_layernorm.weight'] for x in norms]),
                    **{f'mixer.{mine}': t[f'{at}{theirs}.weight'].T for mine, theirs in names.items()},
                    **{f'ffn.{x}': t[f'{at}mlp.{x}_proj.weight'].T for x in ('gate', 'up', 'down')}}
        t, d, table = self.body, self.draft, self.body[TEXT+'embed_tokens.weight']
        rms = np.sqrt(np.square(table, dtype='d').mean(-1)+1e-5).astype('f')
        want = {'embed': table/rms[:, None], 'embed_rms': rms[None], 'norm': t[TEXT+'norm.weight'][None], 'head': t['lm_head.weight'].T}
        for i in range(2):
            have = layer(f'{TEXT}layers.{i}.', t, ('input', 'post_attention', 'pre_feedforward', 'post_feedforward'),
                         gate='self_attn.gate_proj')
            have['norms'] += 1
            want |= {f'layers.{i}.{name}': x for name, x in have.items()}
        have = layer('layers.0.', d, ('input', 'post_attention'))
        have['mixer.norms'] = np.stack([d['layers.0.self_attn.q_norm.weight'], d['layers.0.self_attn.k_norm.weight']])
        for mine, theirs in dict(mixer='attention', ffn='mlp').items():
            have[mine+'_conv.kernel'] = d[f'layers.0.{theirs}_conv.kernel_projection.weight'].T
            (this, last), (this_behind, last_behind) = d[f'layers.0.{theirs}_conv.base_kernel']
            have[mine+'_conv.base'] = np.stack([this, last, this_behind, last_behind])
        have = {f'0.{name}': x for name, x in have.items()} | {
            'into': d['fc.weight'].T, 'into_norm': d['hidden_norm.weight'][None], 'norm': d['norm.weight'][None],
            'before': d['candidate_selector.predecessor_codebook'], 'after': d['candidate_selector.successor_codebook'],
            'hidden': d['candidate_selector.hidden_projection.weight'].T}
        return want | {f'draft.{name}': x for name, x in have.items()}

    def convert(self, *args):
        out = self.root/'-'.join(['set', *args])
        places = {'toy': '/nowhere', 'toy-dflash2': str(self.root/'draft')}
        with patch.object(convert, 'CONFIG', self.root), patch.dict(MACHINE.releases, places), redirect_stdout(io.StringIO()):
            convert.main(['toy', '--out', str(out), '--release', str(self.root/'body'), *args])
        return Weights(out)

    def check(self, w, want, level):
        """level(name): the format of a matrix. Norms and tables have the same one in every level."""
        self.assertEqual({name: w.shape(name) for name in w.tensors}, {name: x.shape for name, x in want.items()})
        for name, x in want.items():
            part = name.split('.')[-1]
            fixed = 'norm' in part or part in ('embed', 'base', 'before', 'after', 'hidden')
            format = 'fp32' if part == 'embed_rms' else 'bf16' if fixed else level(name)
            self.assertEqual(w.format(name), format, name)
            got = unpack(w.tiles(name).reshape(-1, TILE_BYTES[format]), format, x.shape)
            np.testing.assert_array_equal(got, unpack(pack(x, format), format, x.shape), name)

    @staticmethod
    def standard(name):
        """Keys and values of the model have 8 bits: they are few, and lose most."""
        return 'bfp8' if name.startswith('layers.') and name[-2:] in ('.k', '.v') else 'bfp4'

    def test_every_value(self):
        want = self.wanted()
        self.check(self.convert('--set-only'), want, self.standard)
        with patch.object(release, 'AT_ONCE', 1 << 12):             # 32 inputs at a time
            self.check(self.convert('--set-only', '--level', 'high'), want, lambda name: 'bfp8')
        self.check(self.convert('--set-only', '--level', 'mixed'), want,
                   lambda name: 'bfp2' if name.startswith('draft.') else 'bfp8' if name.endswith('.down') else 'bfp4')

    def test_some_layers(self):
        w = self.convert('--layers', '1-1')
        self.check(w, {name: x for name, x in self.wanted().items() if not name.startswith('layers.0.')}, self.standard)
        self.assertEqual(sorted(f.name for f in w.folder.iterdir()), ['draft.bin', 'ends.bin', 'index.json', 'layer-01.bin'])
        self.assertEqual((w.about['layers'], w.about['releases']['toy-dflash2']), ([1], ['toys/draft', '0123abcd']))
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            self.convert('--layers', '1-2')

    def test_moments(self):
        """Matrices with a moment are rounded for it. The set says which ones have none."""
        folder, want = self.root/'moments', self.wanted()
        files = {f'layers.1.mixer.{x}': 'mixer.npy' for x in ('q', 'k', 'v', 'gate')}
        files |= {'layers.1.ffn.down': 'down.npy', 'head': 'head.npy'}
        folder.mkdir()
        h = {'mixer.npy': moment(3, 96), 'down.npy': moment(4, 160), 'head.npy': moment(5, 96)}
        for name, x in h.items():
            np.save(folder/name, x)
        (folder/'index.json').write_text(json.dumps(dict(about=dict(tokens=5), files=files)))
        w = self.convert('--layers', '1-1', '--moments', str(folder))
        for name, x in want.items():
            if name in w.tensors:
                format = w.format(name)
                tiles = fit.Fit(h[files[name]])(x, format) if name in files else pack(x, format)
                np.testing.assert_array_equal(w.tiles(name).reshape(tiles.shape), tiles, name)
        self.assertEqual([w.about[x] for x in ('rounding', 'damping', 'moments')], ['fitted', fit.DAMP, dict(tokens=5)])
        self.assertEqual([x for x in w.about['nearest'] if not x.startswith('draft.')],
                         ['layers.1.mixer.out', 'layers.1.ffn.gate', 'layers.1.ffn.up'])
