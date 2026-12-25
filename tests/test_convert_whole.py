"""python -m tools.convert MODEL[:LEVEL] with small models and no card: texts -> calibration -> rounding -> set, and the readers of the engine open it."""
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn.weights import Weights
from rapidtt.ops import backend
from rapidtt.spec import CONFIG, MACHINE, model as models
from tests import nn_glimmer
from tests.reference import qwen4 as reference
from tests import test_convert as toy_glimmer
from tests import test_convert_mistral5 as toy_mistral
from tools.convert import __main__ as entry, glimmer, glimmer_cpu, mistral5, qwen4, resume, texts, tiles, whole
from tools.convert.fit import Moments
from tools.convert.release import fp32

SECRET = 'a sentence that no set may contain'


class Letters:
    """A tokenizer of bytes, for models with few tokens."""
    bos = None

    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text, add_bos=False):
        return [b % self.vocab for b in text.encode()]

    def render_chat(self, messages, *, tools=None, continue_final_message=False, **_):
        return SimpleNamespace(ids=self.encode(''.join(f'<{m["role"]}>{m["content"]}' for m in messages)))

    def decode(self, ids, **_):
        return ''.join(chr(i) for i in ids)


def write_texts(folder):
    """The three forms."""
    (folder/'docs/deeper').mkdir(parents=True)
    (folder/'docs/a.md').write_text(f'{SECRET}. '+'The cat sat on the mat. '*20)
    (folder/'docs/deeper/b.py').write_text('def f(x):\n    return x*x\n'*20)
    (folder/'docs/.hidden').write_bytes(b'\xff\x00')
    (folder/'one.txt').write_text('A plain file of text, long enough to be worth something. '*10)
    (folder/'lines.jsonl').write_text('\n'.join(json.dumps(x) for x in (
        dict(text='The first line. '*8, kind='notes'),
        dict(messages=[dict(role='user', content='What is 2+2? '*5), dict(role='assistant', content='Four. '*5)]),
        dict(messages=[dict(role='user', content='Again. '*8)])))+'\n\n')
    return [folder/'docs', folder/'one.txt', folder/'lines.jsonl']


def run(*args):
    said = io.StringIO()
    with redirect_stdout(said):
        entry.main(list(map(str, args)))
    return said.getvalue()


def files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


class Texts(unittest.TestCase):
    def test_three_forms(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = write_texts(folder)
        found = texts.read(paths, texts.renderer(Letters(128), 'qwen4'))
        self.assertEqual([kind for kind, _ in found], ['a.md', 'deeper/b.py', 'one.txt', 'notes', 'lines.jsonl', 'lines.jsonl'])
        self.assertTrue(found[4][1].endswith('Four. <|im_end|>'))       # a last answer is whole
        self.assertFalse(found[5][1].endswith('<|im_end|>'))
        (folder/'bad.jsonl').write_text('{"content": 1}\n')
        with self.assertRaisesRegex(ValueError, 'bad.jsonl:1'):
            texts.read([folder/'bad.jsonl'], None)
        with self.assertRaisesRegex(ValueError, 'not text in UTF-8'):
            texts.read([folder/'docs/.hidden'], None)
        with self.assertRaisesRegex(ValueError, 'no such file'):
            texts.read([folder/'none'], None)

    def test_the_standard_ones(self):
        for path, format, count, digest in (
                (texts.STANDARD, None, 18, 'dd8fd8371b7e23901aa2ef17aa0b95091a3ef5fb5111220a4101f92bcad98a2e'),
                (texts.MISTRAL, 'mistral5', 8, '31d52863995a7d9a124ea94a737d0bb55bc0336a603ef3e0821f9cd237fdfeea')):
            if format == 'mistral5' and not path.exists():            # a copy of the tree without the excerpts of the published sets
                self.assertEqual([name for name, _ in texts.standard(format)], [name for name, _ in texts.standard()])
                continue
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
            found = texts.standard(format)
            self.assertEqual(len(found), count)
            self.assertTrue(all(name and len(text) > 1000 for name, text in found))
        for format in 'qwen4', 'glimmer', 'deepseek_v41':
            self.assertEqual(texts.standard(format), texts.standard())


class V41(unittest.TestCase):
    def test_with_the_standard_texts(self):
        with patch.object(whole, 'v41') as convert:
            run('deepseek-v4.1-flash-1214:high')
        args, _ = convert.call_args.args
        self.assertIsNone(args.texts)
        self.assertEqual(args.level, 'high')
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            run('deepseek-v4.1-flash-1214', '--cpu')


class Release:
    """The weights of nn_glimmer under the names that a release has, as glimmer_cpu reads them."""
    def __init__(self, model, w):
        at = 'model.language_model.'
        self.tensors = {at+'embed_tokens.weight': w['embed'], at+'norm.weight': w['norm'][0]-1, 'lm_head.weight': w['head'].T}
        for l, layer in enumerate(model.layers):
            for i, x in enumerate(('input', 'post_attention', 'pre_feedforward', 'post_feedforward')):
                self.tensors[f'{at}layers.{l}.{x}_layernorm.weight'] = w[f'layers.{l}.norms'][i]-1
            for mine, theirs in dict(q='q', k='k', v='v', gate='gate', out='o').items():
                self.tensors[f'{at}layers.{l}.self_attn.{theirs}_proj.weight'] = w[f'layers.{l}.mixer.{mine}'].T
            for x in ('gate', 'up', 'down'):
                self.tensors[f'{at}layers.{l}.mlp.{x}_proj.weight'] = w[f'layers.{l}.ffn.{x}'].T

    def raw(self, name):
        return self.tensors[name]


class GlimmerMoments(unittest.TestCase):
    def test_against_numpy(self):
        """The moments of the CPU pass are those of what the matrices multiply in nn_glimmer, also if it is stopped between two layers."""
        from tests.test_convert_moments import seen_by
        model = nn_glimmer.small(depth=4, window=64, heads=4, hidden=64, inner=96, vocab=300)
        w, rng = nn_glimmer.weights(model), np.random.default_rng(1)
        folder, sizes = Path(self.enterContext(tempfile.TemporaryDirectory())), (50, 30, 64, 20, 9, 5, 40)
        sentences = [rng.integers(0, model.vocab, n) for n in sizes]
        ids, ends, counts = np.concatenate(sentences), np.cumsum(sizes), rng.integers(0, 3, sum(sizes)).astype('f')

        class Stop(Exception):
            pass

        def stop(line):
            if 'layer 1 ' in line:
                raise Stop
        layers = glimmer_cpu.Glimmer(Release(model, w), model)
        with patch.multiple(glimmer_cpu, ROWS=128, ALONG=16, SIDE=48):
            with self.assertRaises(Stop):
                glimmer_cpu.collect(layers, folder, dict(t=1), ids, ends, counts, say=stop)
            self.assertFalse((folder/'index.json').exists())
            with self.assertRaises(ValueError):
                glimmer_cpu.collect(layers, folder, dict(t=2), ids, ends, counts, say=stop)
            glimmer_cpu.collect(layers, folder, dict(t=1), ids, ends, counts, say=lambda _: None)
        inputs, files_ = seen_by(model, w, sentences), Moments(folder).files
        self.assertEqual(files_.keys(), inputs.keys())
        for name, x in inputs.items():
            scaled = x*np.sqrt(counts/np.square(x).mean(-1))[:, None]
            want = scaled.T @ scaled
            off = np.linalg.norm(np.load(folder/files_[name])-want)/np.linalg.norm(want)
            self.assertLess(off, 1e-4, name)

    def test_shared_beginnings_count_once(self):
        counts = glimmer.counted([[1, 2, 3, 4], [1, 2, 9, 4], [5]])
        self.assertEqual(counts.tolist(), [1, 1, 1, 1, 0, 0, 1, 1, 1])


class Machine(unittest.TestCase):
    """What the estimates and the checks of a real model would ask of this machine is not asked of the toys."""
    def setUp(self):
        for patched in (patch.object(whole, 'free_ram', lambda: None), patch.object(whole, 'room', lambda _: 1e18),
                        patch.object(whole, 'vision_folder', lambda *_: None), patch.dict(os.environ, OMP_NUM_THREADS='2')):
            self.enterContext(patched)


class Glimmer(Machine):
    """The release of test_convert.Glimmer: the set that `standard` asks for, calibrated on the CPU."""
    @classmethod
    def setUpClass(cls):
        toy_glimmer.Glimmer.__dict__['setUpClass'].__func__(cls)
        cls.paths = write_texts(cls.root/'texts')

    def convert(self, out, *more):
        places = {'toy': str(self.root/'body'), 'toy-dflash2': str(self.root/'draft')}
        with patch.object(entry, 'CONFIG', self.root), patch.object(whole, 'CONFIG', self.root), patch.dict(MACHINE.releases, places), \
                patch.object(glimmer, 'tokenizer', lambda _: Letters(100)), patch.object(glimmer, 'has_card', lambda: False):
            return run('toy', '--texts', *self.paths, '--out', out, *more)

    def test_in_one_go_and_stopped(self):
        whole_, parts = self.root/'whole', self.root/'parts'
        said = self.convert(whole_)
        self.assertIn('6 documents', said)
        self.assertNotIn('warning: few rows', said)
        made = Weights(whole_/'standard', 1)
        self.assertEqual({name: made.shape(name) for name in made.tensors},
                         {name: x.shape for name, x in toy_glimmer.Glimmer.wanted(self).items()})
        about = made.about
        self.assertEqual((about['rounding'], about['moments']['texts']['documents'][3]['kind'], about['moments']['device']), ('fitted', 'notes', 'cpu'))
        self.assertEqual(about['texts']['documents'], 6)
        self.assertNotIn(SECRET[:20], (whole_/'standard/index.json').read_text())
        self.assertEqual(sorted(p.name for p in whole_.iterdir()), ['standard'])        # the calibration is gone
        self.assertNotIn('layers.0.mixer.q', about['nearest'])
        self.assertIn('layers.0.mixer.k', about['nearest'])                             # 8 bits: to the nearest, as the published sets
        self.assertIn('there already', self.convert(whole_))

        add, calls = resume.Resumable.add_tiles, []

        def stops(self_, name, *rest, **more):
            if len(calls) == 12:
                raise KeyboardInterrupt
            calls.append(name)
            add(self_, name, *rest, **more)
        with patch.object(resume.Resumable, 'add_tiles', stops), self.assertRaises(KeyboardInterrupt):
            self.convert(parts)
        self.assertFalse((parts/'standard/index.json').exists())
        with patch.object(glimmer_cpu, 'collect', wraps=glimmer_cpu.collect) as collected:
            said = self.convert(parts)
        self.assertIn('going on', said)
        self.assertEqual(collected.call_count, 1)                                        # it finds all layers done
        self.assertNotIn('calibration: layer', said)
        first, second = files(whole_/'standard'), files(parts/'standard')
        self.assertEqual(first.keys(), second.keys())
        self.assertTrue(all(first[name] == second[name] for name in first if name.endswith('.bin')))

    def test_other_texts_do_not_mix(self):
        out, short = self.root/'other', self.root/'short.txt'
        self.convert(out)
        short.write_text('Too short. '*3)
        with patch.object(self, 'paths', [short]):
            with self.assertRaisesRegex(SystemExit, 'other texts'):
                self.convert(out)
            self.assertIn('warning: few rows', self.convert(self.root/'few', '--plan'))


class Mistral5(Machine):
    """The release of test_convert_mistral5 and its two levels. The calibration needs PyTorch (test_mistral5_reference.py): here one that keeps the same
    promise stands for it: moments of the inputs in the folder, the Up of compact in 2 bits beside them, and returns how it made them."""
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        cls.root = root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.t = toy_mistral.write(root/'release', 1, toy_mistral.shapes()) | toy_mistral.write_experts(root/'release/experts.safetensors', 2)
        official = models.load(CONFIG/'models/mistral-5-nano.json')
        params = json.loads((CONFIG/'models/mistral-5-nano.json').read_text()) | dict(hybrid_layer_pattern=toy_mistral.PATTERN)
        cls.spec = replace(official, layers=official.layers[:len(mistral5.blocks(params))])      # the converter takes what is in the blocks from the release
        params['moe'] |= dict(num_experts=toy_mistral.EXPERTS, expert_latent_dim=toy_mistral.LATENT, expert_hidden_dim=toy_mistral.INNER)
        (root/'release/params.json').write_text(json.dumps(params))
        (root/'models').mkdir()
        (root/'models/toy.json').write_text('{}')
        (root/'precision/toy').mkdir(parents=True)
        for level in 'standard', 'compact':
            (root/f'precision/toy/{level}.json').write_text((CONFIG/f'precision/mistral-5-nano/{level}.json').read_text())
        cls.paths = write_texts(root/'texts')

    def calibrate(self, release, cache, texts_=None):
        self.calls += 1
        cache.mkdir(parents=True, exist_ok=True)
        x = np.random.default_rng(3).standard_normal((4*toy_mistral.DIM, toy_mistral.DIM), 'f')
        np.save(cache/'head.npy', x.T @ x)
        (cache/'index.json').write_text(json.dumps(dict(about=dict(rows=7), files=dict(head='head.npy'))))
        for at in mistral5.experts(release.params).values():
            np.stack([tiles.pack(self.t[f'{at}experts.{i}.w1.weight'].T, 'bfp2_t') for i in range(toy_mistral.EXPERTS)]).tofile(cache/f'{at}bin')
        return dict(rows=7, method='ldlq', documents=[dict(kind=kind, rows=1) for kind, _ in texts_])

    def convert(self, out, level, *more):
        self.calls = 0
        have = lambda name: True if name in ('torch', 'tiktoken') else find_spec(name)
        with patch.object(entry, 'CONFIG', self.root), patch.object(whole, 'CONFIG', self.root), patch.object(whole, 'find_spec', have), \
                patch.object(whole, 'tokenizer', lambda *_: Letters(100)), patch.object(mistral5, 'calibrate', self.calibrate), \
                patch.object(entry.model, 'load', lambda _: self.spec):
            return run(f'toy:{level}', '--release', self.root/'release', '--out', out, *more)

    def test_both_levels(self):
        out = self.root/'made'
        self.convert(out, 'standard', '--texts', *self.paths)
        self.assertEqual(self.calls, 1)
        made = Weights(out/'standard', 1)
        self.assertEqual((made.about['rounding'], made.format('layers.3.mlp.up'), 'up' in made.about), ('fitted', 'mxfp4', False))
        self.assertNotIn('head', made.about['nearest'])
        self.convert(out, 'compact', '--texts', *self.paths)
        compact = Weights(out/'compact', 2)
        self.assertEqual((compact.format('layers.3.mlp.up'), compact.format('layers.3.mlp.down')), ('bfp2_t', 'mxfp4'))
        self.assertEqual([d['kind'] for d in compact.about['up']['documents']][:3], ['a.md', 'deeper/b.py', 'one.txt'])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['compact', 'standard'])
        with self.assertRaisesRegex(SystemExit, 'not with --nearest'):
            self.convert(self.root/'no', 'compact', '--nearest')
        self.convert(self.root/'near', 'standard', '--nearest')
        self.assertEqual((self.calls, Weights(self.root/'near/standard', 1).about['rounding']), (0, 'nearest'))

    def test_without_pytorch_it_says_so(self):
        with patch.object(entry, 'CONFIG', self.root), patch.object(whole, 'CONFIG', self.root), patch.object(whole, 'find_spec', lambda _: None), \
                patch.object(entry.model, 'load', lambda _: self.spec), patch.object(whole, 'tokenizer', lambda *_: Letters(100)):
            with self.assertRaisesRegex(SystemExit, 'PyTorch'):
                run('toy', '--release', self.root/'release', '--out', self.root/'none')


class Stuck:
    """What a process of the calibration holds, and never ends or dies."""
    def __init__(self, how):
        self.how = how

    def fit(self, expert):
        if self.how == 'dies':
            os._exit(1)
        time.sleep(60)


class Processes(unittest.TestCase):
    def test_texts_from_another_directory(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        here, runtime = root/'my texts', root/'runtime'
        here.mkdir()
        (here/'one.txt').write_text('a text')
        python = runtime/'py/bin/python3.12'
        python.parent.mkdir(parents=True)
        (runtime/'env.sh').write_text('rapid_python() { "$PWD/py/bin/python3.12" "$@"; }')
        python.write_text('#!/bin/sh\nset -eu\ntest "$5" = --texts && cat "$6"\n')
        python.chmod(0o700)
        with patch.object(whole, 'find_spec', return_value=None), patch.object(whole, 'cards_here', return_value=True), \
             patch.object(whole, 'MACHINE', replace(MACHINE, runtime=runtime)), patch('os.execvp') as start:
            whole.with_runtime(['toy', '--texts', 'one.txt'])
        result = subprocess.run(start.call_args.args[1], cwd=here, stdout=subprocess.PIPE, check=True)
        self.assertEqual(result.stdout, b'a text')

    def test_no_waiting_for_ever(self):
        """A child that is stuck, or gone: the conversion stops and says which layer it was. The processes are spawned, so a parent with threads is fine."""
        from tests.reference import qwen4_moments
        busy = threading.Thread(target=time.sleep, args=(5,), daemon=True)
        busy.start()
        for how in 'sleeps', 'dies':
            with patch.object(qwen4_moments, 'LIMIT', 8), patch.dict(os.environ, OMP_NUM_THREADS='2'), self.assertRaisesRegex(RuntimeError, 'layer 7'):
                with qwen4_moments.processes(Stuck, how) as pool:
                    qwen4_moments.finish(pool, qwen4_moments._fit, range(4), 1, 0, 'rounding the experts of layer 7')


class Qwen4(Machine):
    """A small release with random weights: the experts are rounded for what the texts give them."""
    @classmethod
    def setUpClass(cls):
        try:
            backend()
        except OSError:
            raise unittest.SkipTest('librapidtt.so')
        from tests.test_convert_qwen4 import TINY
        cls.root = root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.spec = reference.write_toy(root/'release', reference.toy_config(**TINY))
        (root/'models').mkdir()
        (root/'models/toy.json').write_text((root/'release/config.json').read_text())
        (root/'models/toy').mkdir()
        (root/'models/toy/processor.json').write_text((root/'release/config/processor.json').read_text())
        (root/'precision/toy').mkdir(parents=True)
        (root/'precision/toy/standard.json').write_text((CONFIG/'precision/qwen4-35b-a3b/standard.json').read_text())
        cls.paths = write_texts(root/'texts')

    def convert(self, out, *more):
        with patch.object(entry, 'CONFIG', self.root), patch.object(whole, 'CONFIG', self.root), \
                patch.object(qwen4, 'tokenizer', lambda _: Letters(128)):
            return run('toy', '--release', self.root/'release', '--out', out, *more)

    def test_a_set_that_the_reader_opens(self):
        out = self.root/'made'
        from tests.reference import qwen4_moments
        rounded, calls = qwen4_moments.rounded, []

        def stops(weights, s, l, folders):
            if l == 2 and not calls:
                calls.append(l)
                raise KeyboardInterrupt
            return rounded(weights, s, l, folders)
        with patch.object(qwen4_moments, 'rounded', stops):
            with self.assertRaises(KeyboardInterrupt):
                self.convert(out, '--texts', *self.paths)
            self.assertFalse((out/'standard/index.json').exists())
            with patch.object(qwen4_moments, 'inputs', side_effect=AssertionError('calibrated twice')):
                self.assertIn('going on', self.convert(out, '--texts', *self.paths))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['ngrams', 'standard'])
        made = Weights(out/'standard', 1)
        self.assertEqual((made.about['rounding'], made.about['moments']['texts']['length']), ('fitted', 2048))
        self.assertNotIn(SECRET[:20], (out/'standard/index.json').read_text())
        self.assertNotIn('layers.0.experts.up', made.about['nearest'])
        self.assertIn('layers.0.mixer.q', made.about['nearest'])
        # The reader of the reference takes the set and the table as the engine does, and computes with them. On the calibration's own texts the
        # fitted experts are closer to the exact ones than the nearest ones
        nearest = self.root/'nearest'
        self.assertIn('every value is rounded to the nearest', self.convert(nearest, '--nearest'))
        self.assertEqual(sorted(p.name for p in nearest.iterdir()), ['ngrams', 'standard'])
        self.assertEqual(Weights(nearest/'standard', 1).about['rounding'], 'nearest')
        nearest = nearest/'standard'
        chunk = np.array(Letters(128).encode((self.paths[0]/'a.md').read_text()))
        exact = reference.Exact(qwen4.Release(self.root/'release'))

        def logits(weights):
            model = reference.Model(weights, self.spec)
            return model.logits(model.read(model([reference.Sequence(model)], [chunk])))

        def experts(folder, l):
            """The error of what the experts of layer l give, on the rows of the texts."""
            name = f'layers.{l}.experts.'
            stored = reference.Set(folder, out/'ngrams')
            x = fp32(np.random.default_rng(0).standard_normal((64, self.spec.hidden), 'f'))
            error = 0
            for e in range(16):
                want, got = (reference.parts.feed(x, w.expert(name+'up', e), w.expert(name+'down', e), 'silu', True) for w in (exact, stored))
                error += np.square(got-want).sum()/np.square(want).sum()
            return error
        a, b = logits(reference.Set(out/'standard', out/'ngrams')), logits(reference.Set(nearest, out/'ngrams'))
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(np.isfinite(a).all())
        self.assertFalse(np.array_equal(a, b))
        self.assertLess(np.abs(a-logits(exact)).mean(), 2*np.abs(b-logits(exact)).mean())
        self.assertTrue(experts(out/'standard', 0) < 2*experts(nearest, 0))


if __name__ == '__main__':
    unittest.main()
