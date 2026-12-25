"""The reference of Mistral 5 (tests/reference/mistral5.py) agrees with itself, whether rows come together, in parts or beside
other sequences: it needs that the states are right. mistral5_fast.py agrees with it, mistral5_quality.py with the converter, mistral5_moments.py
with what it multiplies, and the counting of mistral5_routes.py with a plain version."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import safetensors                                  # noqa: F401
    import torch
except ImportError:
    torch = None

MODELS = Path(__file__).resolve().parents[1]/'config/models'


@unittest.skipIf(torch is None, 'PyTorch')
class Toy(unittest.TestCase):
    def near(self, got, want, limit=2e-3):
        self.assertLess((got-want).abs().max(), limit)

    def toy(self, name):
        from tests.reference.mistral5 import toy_params, write_toy
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_toy(folder, toy_params(json.loads((MODELS/f'{name}.json').read_text())))
        return folder, torch.randint(0, 1024, (2, 100), generator=torch.Generator().manual_seed(1))

    def check(self, name):
        from tests.reference.mistral5 import Model, Release, Sequence
        folder, ids = self.toy(name)
        release = Release(folder)
        model = Model(release, rounded=False)
        together, apart, fed = [Sequence(model.c) for _ in ids], [Sequence(model.c) for _ in ids], [0, 0]
        whole = model(together, ids).view(2, 100, -1)
        for chunk in ((7, 60), (1, 3), (92, 0), (0, 37)):
            got = model(apart, [row[a:a+n] for row, a, n in zip(ids, fed, chunk)])
            self.near(got, torch.cat([row[a:a+n] for row, a, n in zip(whole, fed, chunk)]))
            fed = [a+n for a, n in zip(fed, chunk)]
        for a, b in zip(together, apart):
            for x, y in zip(a.blocks, b.blocks):
                for name, value in vars(x).items():
                    self.near(getattr(y, name), value)
        draft = model.draft(together, ids[:, 1:91], whole[:, :90].flatten(0, 1))
        self.near(torch.cat([model.draft([s], [row[a+1:a+46]], x[a:a+45]) for s, row, x in zip(apart, ids, whole) for a in (0, 45)]), draft)
        rounded = Model(release)([Sequence(model.c)], ids[:1])
        self.assertLess((rounded-whole[0]).norm(), .2*whole[0].norm())

    def check_fast(self, name):
        from tests.reference.mistral5 import Model, Release, Sequence
        from tests.reference.mistral5_fast import Fast, FastRelease
        folder, ids = self.toy(name)
        for rounded in (True, False):                   # a block at a time: what BF16 does to the last bit grows from block to block
            slow, fast = Model(Release(folder), rounded=rounded), Fast(FastRelease(folder), rounded=rounded)
            a, b, streams = [Sequence(slow.c) for _ in ids], [Sequence(slow.c) for _ in ids], slow.embed(ids.flatten()).expand(3, -1, -1)
            for i, block in enumerate(slow.c.blocks):
                states = [[s.blocks[i] for s in sequences] for sequences in (a, b)]
                want = slow.block(i, streams, [slice(0, 100), slice(100, 200)], states[0])
                got = torch.cat([fast.block(i, streams[:, part], cuts, states[1]) for part, cuts in (
                    (torch.arange(0, 170), [slice(0, 100), slice(100, 170)]), (torch.arange(170, 200), [slice(0, 0), slice(0, 30)]))], 1)
                self.assertLess((got-want).norm(), (2e-3 if rounded else 2e-6)*want.norm(), block)
                streams = want
        x = slow.read(streams, 'wide_residual_readout.read_logit', 'norm')
        drafts = fast.drafts([Sequence(slow.c) for _ in ids], ids, x, 3)
        for row in (5, 80):                             # as they are made after one row
            s, last = Sequence(slow.c), x[100:101+row]
            for stage, first in enumerate((1, row+2, row+3)):
                last = slow.draft([s], [ids[1, first:row+stage+2]], last)[-1:]
                self.assertLess((drafts[stage, 100+row]-last[0]).norm(), 2e-5*last.norm(), (row, stage))

    def test_formats(self):
        """The weights of a case are what the converter stores, under the names that it gives them."""
        from rapidtt.nn.weights import Weights, Writer
        from rapidtt.ops import backend
        from tests.reference.mistral5_quality import Stored, bfp8, changed, rounded
        from tools.convert import mistral5 as convert
        try:
            backend()
        except OSError as error:                        # built for the Python of the other tests
            self.skipTest(str(error))
        folder, _ = self.toy('mistral-5-nano')
        (folder/'REVISION').write_text('toy 0')
        formats = changed({'*.mlp.up': 'bfp4', 'head': 'bfp2', '*.mixer.out': 'bfp4', 'draft.head': 'bfp4', 'head.few': 'bfp4'})
        written = Writer(folder/'set', {})
        converter = convert.Converter(convert.Release(folder), written, formats)
        converter.run(range(len(converter.blocks)))
        written.close()
        made, stored, sources = Weights(folder/'set'), Stored(folder, formats), {}

        # What a product gets in BFP8 is rounded alike, but for a group whose largest number rounds up to the next power of two
        x = torch.randn(64, 512, generator=torch.Generator().manual_seed(2))
        off = bfp8(x)-rounded(x.T.contiguous(), 'bfp8').T
        self.assertGreater((off == 0).float().mean(), .95)
        self.assertLess(off.abs().max(), 2*x.abs().max()/64)

        def get(name):
            return torch.from_numpy(made.values(name).T)
        self.assertTrue(torch.equal(torch.cat([get('draft.token'), get('draft.hidden')], 1), stored('mtp_linear.weight')))
        self.assertTrue(torch.equal(get('draft.head'), rounded(stored.raw('output.weight')[:512].float(), 'bfp4')))         # half of the tokens
        self.assertTrue(torch.equal(get('head.few'), rounded(stored.raw('output.weight').float(), 'bfp4')))
        for source, (name, _) in stored.set.named.items():
            if source != 'mtp_linear':
                sources.setdefault(name, []).append(source)
        for name, parts in sources.items():
            self.assertTrue(torch.equal(get(name), torch.cat([stored(part+'.weight') for part in parts])), name)
        for block, (_, ffn, prefix, _) in enumerate(stored.set.blocks):
            for matrix, want in zip(('up', 'down'), stored.expert(prefix, 5) if ffn == 'E' else ()):
                name = f'layers.{block}.mlp.{matrix}'
                self.assertTrue(torch.equal(get(name)[:, 5*want.shape[1]:6*want.shape[1]], want), name)
                sources[name] = prefix
        self.assertEqual({name for name, t in made.tensors.items() if t['format'][:3] == 'bfp'}-sources.keys(),
                         {'draft.layers.0.mlp.up', 'draft.token', 'draft.hidden', 'draft.head', 'head.few'})

    def test_up(self):
        """Two candidates, transposed tiles, and the entire compact path on a release with no precomputed moments."""
        from rapidtt.nn.weights import Weights, unpack
        from rapidtt.ops import backend
        from tools.convert import __main__ as entry, mistral5_up as fit
        try:
            backend()
        except OSError as error:
            self.skipTest(str(error))
        w = torch.full((64, 256), .4)
        w[:, ::16] = 1.       # e-1 would give 1/2 also to all the neighbours. e, e+1 give them 0.
        q = fit.up(w, torch.eye(w.shape[1])).transpose(1, 0, 2).copy()
        self.assertTrue(torch.equal(torch.from_numpy(unpack(q.reshape(-1, 320), 'bfp2', w.shape)), w.round()))
        folder, ids = self.toy('mistral-5-nano')
        cache = folder/'set.up'
        seqs = folder/'examples.json'
        seqs.write_text(json.dumps(dict(first='a', second='b')))
        with patch.multiple(fit, TEXTS=seqs, LENGTH=ids.shape[1]), patch.object(fit, 'Tokenizer') as tok:
            tok.return_value.encode.side_effect = ids.tolist()*3
            args = ['mistral-5-nano', '--release', str(folder), '--level', 'compact', '--layers', '0-6']
            with patch.object(entry.mistral5.Converter, 'draft', side_effect=InterruptedError), self.assertRaises(InterruptedError):
                entry.main([*args, '--out', str(folder/'set')])
            previous = (folder/'set/block-03-up.bin').stat().st_mtime_ns
            with patch.object(fit, 'run', side_effect=AssertionError('calibrated twice')):
                entry.main([*args, '--out', str(folder/'set')])
                self.assertEqual(previous, (folder/'set/block-03-up.bin').stat().st_mtime_ns)
                entry.main([*args, '--out', str(folder/'half'), '--share', '1/2', '--up-cache', str(cache)])
        whole, half = (Weights(folder/name, 2) for name in ('set', 'half'))
        self.assertEqual(whole.about['up']['rows'], ids.numel())
        self.assertEqual(whole.about['rounding'], 'fitted')
        self.assertEqual([v['kind'] for v in whole.about['up']['documents']], ['first', 'second'])
        self.assertIn('layers.3.shared.down', json.loads((cache/'index.json').read_text())['files'])
        from rapidtt.spec.precision import load
        from tests.reference.mistral5_quality import Stored
        stored = Stored(folder, load(MODELS.parent/'precision/mistral-5-nano/compact.json', None), up=cache)
        for prefix, key in stored.set.names.items():
            w1, w2 = stored.expert(prefix, 3)
            x = torch.from_numpy(whole.values(key+'.up')).T
            self.assertTrue(torch.equal(x[:, 3*w1.shape[1]:4*w1.shape[1]], w1), key)
        for name in [x for x in whole.tensors if x.endswith('.mlp.up')]:
            self.assertEqual(whole.format(name), 'bfp2_t')
            self.assertTrue((whole.tiles(name)[:, whole.tiles(name).shape[1]//2:] == half.tiles(name)).all())
            self.assertEqual(whole.format(name[:-2]+'down'), 'mxfp4')

    def test_fitted(self):
        """The moments are those of what the plain reference multiplies, and matrices that are rounded for them lose less than to the nearest."""
        import numpy as np
        from rapidtt.nn.weights import Weights
        from rapidtt.ops import backend
        from tests.reference.mistral5 import Model, Release, Sequence
        from tests.reference.mistral5_moments import collect, fit
        from tests.reference.mistral5_quality import Stored, changed, head_of, rounded
        try:
            backend()
        except OSError as error:                        # built for the Python of the other tests
            self.skipTest(str(error))
        folder, ids = self.toy('mistral-5-nano')
        (folder/'REVISION').write_text('toy 0')
        (folder/'texts.json').write_text(json.dumps(dict(seqs=ids.tolist())))
        seen = {}
        model = Model(Release(folder), rounded=False, note=seen.__setitem__)
        last = model([Sequence(model.c) for _ in ids], ids)
        collect(folder, folder/'texts.json', folder/'moments', 60)
        fit(folder, folder/'moments', folder/'bfp4', 'bfp4')
        made = Weights(folder/'bfp4')
        stored = Stored(folder, changed({'*': 'bfp4'}), dict(bfp4=made))
        parts = [(last, 'output', 'head')]
        for i, b in enumerate(model.c.blocks):
            at = b.at if b.ffn == 'E' else b.dense
            parts += [(seen[b.at+'x'], b.at+'attention.'+name, f'layers.{i}.x') for name in ('wq', 'wk', 'wv')]
            parts += [(seen[at+'y'], at+{'E': 'shared_experts.w1', '-': 'ffn.ffn.w1'}[b.ffn], f'layers.{i}.y')] if b.ffn else []
            parts += [(seen[at+'z'], at+'routed_expert_down_proj', f'layers.{i}.z')] if b.ffn == 'E' else []
        for x, source, moment in parts:
            x = x*torch.rsqrt(x.square().mean(1, keepdim=True)+1e-12)
            self.near(torch.from_numpy(np.load(folder/f'moments/{moment}.npy'))/len(x), x.T @ x/len(x), 1e-4)
            w = stored.raw(source+'.weight').float()
            have = head_of(stored, 'bfp4', made=made).float() if source == 'output' else stored(source+'.weight')
            self.assertLess((x @ (have-w).T).norm(), .7*(x @ (rounded(w, 'bfp4')-w).T).norm(), source)
        self.assertEqual({name for name in stored.set.named.values() if name[0][:5] != 'draft'}-{(name, 'bfp4') for name in made.tensors},
                         {(f'layers.{i}.mixer.{x}', 'bfp4') for i, b in enumerate(model.c.blocks) if b.mixer == '*' for x in ('iq', 'ik', 'share')})

    def test_fetched(self):
        """Experts that a ring beside the ones at home does not have, for each rule by which one goes for another."""
        import numpy as np
        from tests.reference.mistral5_routes import RULES, fetched

        def plain(numbers, order, fixed, room, rule):
            home, ring, used, out = set(order[:fixed]), list(order[fixed:fixed+room][::-1]), set(), []
            for e in numbers:
                out.append(e not in home and e not in ring)
                if e in ring:
                    used.add(e)
                    if rule == 2:
                        ring.remove(e), ring.append(e)
                elif out[-1] and room:
                    while len(ring) == room:
                        first = ring.pop(0)
                        if rule == 1 and first in used:
                            ring.append(first)
                        used.discard(first)
                    ring.append(e)
            return out
        rng = np.random.default_rng(0)
        for fixed, room in ((10, 7), (0, 20), (20, 1), (49, 0), (5, 30)):
            order, numbers = rng.permutation(50), rng.choice(50, 3000, p=rng.dirichlet(np.full(50, .3)))
            for rule in range(len(RULES)):
                self.assertEqual(fetched(numbers, order, fixed, room, rule).tolist(), plain(numbers.tolist(), order.tolist(), fixed, room, rule))

    def test_nano(self):
        self.check('mistral-5-nano')

    def test_flash(self):
        self.check('mistral-5-flash')

    def test_fast_nano(self):
        self.check_fast('mistral-5-nano')

    def test_fast_flash(self):
        self.check_fast('mistral-5-flash')


if __name__ == '__main__':
    unittest.main()
