"""What the precision profile "standard" means, that the engine reads it, and that a wrong profile is refused."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import nets
from rapidtt.nn.weights import BITS, TILE, TILE_BYTES
from rapidtt.placement import load_calibration
from rapidtt.spec import ACTIVE, CONFIG, LAYOUT, MACHINE, MODEL, PRECISION, PRECISIONS, kernels
from rapidtt.spec.model import load as load_model
from rapidtt.spec.precision import FORMATS, LAYERED, PREFILL, SINGLE, Formats, load
from rapidtt.v41 import dense_pages, draft_formats, draft_converted, release_weights, expert_packets, expert_store
from rapidtt.v41.draft_weights import DraftWeights

RELEASE = release_weights.Store()


class Standard(unittest.TestCase):
    """The profile that is measured and in use."""
    @classmethod
    def setUpClass(cls):
        cls.p = load(PRECISIONS/'standard.json', MODEL)

    def test_value(self):
        layered = {'attention.q_a': 8, 'attention.q_b': 4, 'attention.output_a': 4, 'attention.output_b': 4,
                   'shared.gate': 4, 'shared.up': 4, 'shared.down': 4, 'ngram': 8}
        single = {'head': 8, 'draft.attention': 4, 'draft.shared': 4, 'draft.head': 4, 'draft.main': 8, 'draft.seed': 8,
                  'draft.experts': 2}
        self.assertEqual([{part: self.p.bits(part, l) for part in LAYERED} for l in range(40)], [layered]*40)
        self.assertEqual({part: self.p.bits(part) for part in SINGLE}, single)
        # 15,360 experts: 598 have BFP4 Gate and Up, 1,376 BFP4 Down, the rest is BFP2.
        self.assertEqual([(t.shape, int((t == 4).sum()), int((t == 2).sum())) for t in self.p.experts],
                         [((40, 384), 598, 14762), ((40, 384), 1376, 13984)])

    def test_source_packing_and_placement(self):
        self.assertEqual({self.p.origin(part, l) for part in (*LAYERED, 'head') for l in range(40)}, {'dense_pages.json'})
        self.assertEqual(self.p.origin('experts'), 'devconv/h32v2-1214')
        self.assertEqual({part: self.p.origin('draft.'+part) for part in ('attention', 'shared', 'head', 'experts')},
                         dict.fromkeys(('attention', 'shared', 'head', 'experts'), 'draft_converted.json'))
        self.assertEqual((self.p.origin('draft.main'), self.p.origin('draft.seed')), ('official', 'official'))
        self.assertEqual(self.p.packing, {'host': 't1792-i', 'card': 'tb1920', 'files': 't1792/h32v2-1214-bfp2'})
        self.assertEqual((self.p.placement, self.p.calibration), ('tb_w4', CONFIG/'calibration_1214.npz'))
        counts, routes = load_calibration(self.p.calibration)
        self.assertEqual((set(counts.sum(axis=1)), routes.shape), ({6*72553}, (13176, 40, 6)))      # mirror_jobs in spec/room.py is a number of jobs in so many rows

    def test_the_prefill_reads_it(self):
        kernels.check(MODEL, LAYOUT, self.p, prefill=True)

    @unittest.skipUnless(ACTIVE['precision'] == 'standard', 'another profile is active')
    def test_the_engine_reads_it(self):
        self.assertEqual(PRECISION, self.p)
        dense = dense_pages.Store(0, RELEASE)
        names = ['blk.0.attn_q_a.weight', 'blk.39.attn_q_b.weight', 'blk.7.attn_output_a.weight', 'blk.7.attn_output_b.weight',
                 'blk.3.ffn_gate_shexp.weight', 'blk.3.ffn_up_shexp.weight', 'blk.3.ffn_down_shexp.weight',
                 'blk.14.engram_kv.weight', 'output.weight']
        self.assertEqual([dense.bits(n) for n in names], [8, 4, 4, 4, 4, 4, 4, 8, 8])
        self.assertEqual(draft_formats.FORMATS, dict(attention=4, shared=4, head=4, main=8, seed=8, experts=2))
        draft = draft_converted.SETTINGS
        self.assertEqual(draft['store'].path, MACHINE.weights/'dspark_ldlq1214/a22d-v1')
        self.assertEqual(set(draft['files']), {'store.json', 'dense.bin', 'L0.bin', 'L1.bin', 'L2.bin'})
        store = expert_packets.NativeStore(PRECISION, 1)
        self.assertEqual((store.place.path, store.wire_place.path, store.warm_packet),
                         (MACHINE.weights/'devconv/h32v2-1214', MACHINE.weights/'t1792/h32v2-1214-bfp2', 1920))


class Levels(unittest.TestCase):
    def test_they_differ_in_the_experts_only(self):
        levels = {path.stem: json.loads(path.read_text()) for path in PRECISIONS.glob('*.json')}
        experts = {name: p['value'].pop('experts') for name, p in levels.items()}
        self.assertEqual(experts, dict(compact='bfp2', **{name: f'precision/{ACTIVE["model"]}/{name}.npz' for name in ('standard', 'high', 'max')}))
        for name, profile in levels.items():
            with self.subTest(name):
                self.assertEqual(profile | dict(quality=None), levels['standard'] | dict(quality=None))
                kernels.check(MODEL, LAYOUT, load(PRECISIONS/f'{name}.json', MODEL), prefill=True)


class Places(unittest.TestCase):
    def test_a_missing_file_is_named_with_what_names_its_directory(self):
        empty = replace(MACHINE, weights=Path(self.enterContext(TemporaryDirectory())))
        for module in (release_weights, dense_pages, expert_store, expert_packets, draft_converted):
            self.enterContext(patch.object(module, 'MACHINE', empty))
        bits = np.full((40, 384), 2)
        bits[3, 7] = 4
        release, experts = release_weights.Store(), expert_packets.NativeStore(replace(PRECISION, experts=(bits, bits)), 1)
        for read, file, text in (
                (lambda: release.require(0), 'embed.npz', '"directory" of config/official.json names '),
                (lambda: release.read('blk.0.attn_norm.weight'), 'layer-00.npz', '"directory" of config/official.json names '),
                (lambda: release.rows_f32([0]), 'engram-rows.bin', '"directory" of config/official.json names '),
                (lambda: DraftWeights(release), 'model-00044-of-00048.safetensors', '"directory" of config/official.json names '),
                (lambda: dense_pages.Store(0, release).get('blk.0.attn_q_a.weight', 2304, 5120), 'L00.qa.8.bin',
                 '"directory" of config/dense_pages.json names '),
                (lambda: experts.matrices(3, 7), 'rank1/layer-03.json', f'source.experts of precision {PRECISION.name} names '),
                (lambda: experts.matrices(3, 5), 'rank1/layer-03.json', f'packing.files of precision {PRECISION.name} names '),
                (lambda: experts.wire_parts(4, 5), 'rank1/layer-04.json', f'packing.files of precision {PRECISION.name} names '),
                (lambda: draft_converted.Store(draft_converted.load(PRECISION)), 'L0.bin', '"store" of config/draft_converted.json names ')):
            with self.assertRaises(FileNotFoundError) as error:
                read()
            message = str(error.exception)
            self.assertTrue(message.startswith(str(empty.weights)), message)
            self.assertIn(f'{file} is not on this host. {text}', message)
            self.assertTrue(message.endswith(f', below the weights of machine {MACHINE.name}.'), message)

    def test_what_a_rank_needs_is_known_before_it_reads(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        release = release_weights.Store()
        release.place = replace(release.place, path=root)
        (root/'dspark').mkdir()
        for entry in (*(a.entry for a in release.archives.values()), release.engram, *release.draft):
            if 1 in entry['hosts']:
                (root/entry['file']).touch()
        release.require(1, draft=True)
        with self.assertRaisesRegex(FileNotFoundError, 'layer-00.npz'):
            release.require(0)
        with self.assertRaisesRegex(FileNotFoundError, 'layer-00.npz'):
            release.require(None)                   # one host for the whole model
        (root/'dspark/model-00045-of-00048.safetensors').unlink()
        release.require(1)
        with self.assertRaisesRegex(FileNotFoundError, 'model-00045'):
            release.require(1, draft=True)


class Nets(unittest.TestCase):
    """The profiles of the other models."""
    def test_every_model_has_a_standard_one(self):
        for path in (CONFIG/'models').glob('*.json'):
            p = load(CONFIG/f'precision/{path.stem}/standard.json', load_model(path))
            self.assertEqual((p.name, isinstance(p, Formats)), ('standard', path.stem != ACTIVE['model']))

    def test_formats(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'mixed.json'

            def profile(**value):
                path.write_text(json.dumps(dict(value=value, quality=None)))
                return load(path, None)
            p = profile(kv='bfp8', **{'layers.[01].*': 'bf16', '*experts*': 'bfp2', 'layers*': 'bfp4'})
            self.assertEqual([p.of(name) for name in ('kv', 'layers.1.experts.7.up', 'layers.12.experts.7.up', 'layers.12.q')],
                             ['bfp8', 'bf16', 'bfp2', 'bfp4'])
            with self.assertRaisesRegex(ValueError, 'precision mixed does not say how to store head'):
                p.of('head')
            with self.assertRaisesRegex(ValueError, "precision mixed: {'kv': 'fp8'} are not among the formats bfp2, "):
                profile(kv='fp8')


    def test_memory(self):
        """`gb` is what a set takes, by the shapes of the matrices (fixtures/sets): with it a level is refused before a card is taken, where it cannot fit."""
        for path in sorted((CONFIG/'precision').glob('*/*.json')):
            model, level = path.parent.name, load(path, None) if path.parent.name != ACTIVE['model'] else None
            if not level:
                continue
            with self.subTest(model, level=path.stem):
                sizes = dict(cards=0, experts=0)
                for name, (*shape, format) in json.loads(gzip.decompress((Path(__file__).parent/f'fixtures/sets/{model}.json.gz').read_bytes()))['tensors'].items():
                    format = level.of(name) if format in BITS else format
                    if name not in ('head.few', 'head.turn', 'head.first', 'head.rest'):        # only where there is room for them
                        sizes['experts' if format in ('mxfp4', 'bfp2_t') else 'cards'] += int(np.prod([-(-n//TILE) for n in shape]))*TILE_BYTES[format]/1e9
                sizes['experts'] *= 2 if model == 'mistral-5-flash' else 1      # the file there has those for one of two hosts
                self.assertEqual(level.gb, {k: round(v, 1) for k, v in sizes.items() if v})

    def test_what_cannot_fit(self):
        """On so many hosts with so many cards each."""
        fits = {('muse-glimmer-1.5', 'high'): ((1, 2), (2, 2)), ('qwen4-35b-a3b', 'high'): ((1, 2), (2, 2)), 'mistral-5-flash': ((2, 1), (2, 2))}
        for path in sorted((CONFIG/'precision').glob('*/*.json')):
            model = path.parent.name
            if model != ACTIVE['model']:
                for hosts, cards in (1, 1), (1, 2), (2, 1), (2, 2):
                    with self.subTest(model, level=path.stem, hosts=hosts, cards=cards):
                        room = fits.get((model, path.stem), fits.get(model, ((1, 1), (1, 2), (2, 1), (2, 2))))
                        self.assertEqual(not nets.missing(load(path, None), hosts, cards), (hosts, cards) in room or (hosts*cards == 2 and (1, 2) in room))
        with patch.multiple(nets, PRECISION=load(CONFIG/'precision/qwen4-35b-a3b/high.json', None), PRECISIONS=CONFIG/'precision/qwen4-35b-a3b', ACTIVE=dict(model='qwen4-35b-a3b'),
                            MODEL=load_model(CONFIG/'models/qwen4-35b-a3b.json'), LAYOUT=SimpleNamespace(ranks=1, cards=1)):
            with self.assertRaisesRegex(ValueError, 'does not fit on 1 card of 32 GiB: 6 GB .* It takes --cards 2. On 1 card there is room for standard '):
                nets.require()


class Choices(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.root = Path(folder)
        self.here = self.root/PRECISIONS.relative_to(CONFIG)
        self.here.mkdir(parents=True)
        self.profile = json.loads((PRECISIONS/'standard.json').read_text())
        for name in (self.profile['value']['experts'], 'calibration_1214.npz'):
            (self.root/name).symlink_to(CONFIG/name)

    def load(self, **parts):
        """The standard profile with other entries: section__part=choice."""
        profile = json.loads(json.dumps(self.profile))
        for name, choice in parts.items():
            section, _, part = name.partition('__')
            if part:
                profile[section][part.replace('__', '.')] = choice
            else:
                profile[section] = choice
        (self.here/'new.json').write_text(json.dumps(profile))
        return load(self.here/'new.json', MODEL)

    def refused(self, text, **parts):
        with self.assertRaisesRegex(ValueError, 'precision new: '+text):
            self.load(**parts)

    def test_layers_that_differ(self):
        p = self.load(value__attention__q_b={'bfp8': [0, 1], 'bfp4': '*'},
                      source__attention__q_b={'official': [0, 1], 'dense_pages.json': '*'})
        self.assertEqual([p.bits('attention.q_b', l) for l in range(40)], [8, 8]+[4]*38)
        self.assertEqual([p.origin('attention.q_b', l) for l in (0, 1, 2)], ['official', 'official', 'dense_pages.json'])
        for choice in ({'bfp8': [0, 1]}, {'bfp8': [0], 'bfp4': [0, *range(1, 40)]}, {'bfp8': [40], 'bfp4': '*'}, {}):
            self.refused('value of attention.q_b must name one entry for every layer 0..39', value__attention__q_b=choice)
        self.refused('value of head must name one entry, not', value__head={'bfp8': [39]})

    def test_one_format_for_all_experts(self):
        p = self.load(value__experts='bfp2')
        self.assertEqual([(t.shape, set(t.ravel().tolist())) for t in p.experts], [((40, 384), {2})]*2)

    def test_calibration(self):
        self.assertIsNone(self.load(placement__calibration=None).calibration)
        self.refused('.*/other.npz does not exist', placement__calibration='other.npz')

    def test_quality(self):
        self.assertIsNone(self.load(quality=None).quality)
        self.assertEqual(self.load(quality=dict(kl=.5, top1=.75)).quality, dict(kl=.5, top1=.75))
        self.refused('quality has kl and top1, or is null', quality=dict(kl=.5))

    def test_formats_without_programs(self):
        """Every part says what it can be, and all parts at once."""
        for part, formats in FORMATS.items():
            key, can = 'value__'+part.replace('.', '__'), ' or '.join(formats).replace('*', r'\*')
            for bad in {'bfp2', 'bfp4', 'bfp8', 'mxfp4'}.difference(formats):
                self.refused(f'{part} is {bad}: it must be {can}$', **{key: bad})
        self.refused('attention.q_a is bfp4 in layers 3, 21: it must be bfp8; shared.down is bfp8: it must be bfp4; '
                     r'experts is mxfp4: it must be bfp2 or bfp4 or \*.npz$', value__attention__q_a={'bfp4': [3, 21], 'bfp8': '*'},
                     value__shared__down='bfp8', value__experts='mxfp4')

    def test_unknown_parts(self):
        self.refused('unknown packing zip for the card', packing__card='zip')
        self.refused('value has missing or unknown parts: attention.q_c', value__attention__q_c='bfp4')
        with self.assertRaisesRegex(ValueError, 'precision other: .* does not exist'):
            load(self.here/'other.json', MODEL)

    def test_tables_of_the_wrong_shape(self):
        good = np.full((40, 384), 2, np.int8)
        np.savez(self.root/'bad.npz', gu=good, dn=good[:, :256])
        self.refused(r'bad.npz has tables of shape \[\(40, 384\), \(40, 256\)\], the model has 40 layers with 384 experts',
                     value__experts='bad.npz')
        np.savez(self.root/'bad.npz', gu=good, dn=good*4)
        self.refused('bad.npz: there are programs for experts of 2 or 4 bits', value__experts='bad.npz')

    def test_dense_pages_that_the_set_does_not_have(self):
        for text, choices in (
                ('dense_pages.json has no bfp8 pages of attention.q_b for layer 3',
                 dict(value__attention__q_b={'bfp8': [3], 'bfp4': '*'})),
                ('official has no bfp4 pages of attention.output_a for layer 0',
                 dict(source__attention__output_a='official')),
                ('official has no bfp8 pages of head for layer 39', dict(source__head='official'))):
            with patch.object(dense_pages, 'PRECISION', self.load(**choices)), self.assertRaisesRegex(ValueError, text):
                dense_pages.Store(0, RELEASE)
        with patch.object(dense_pages, 'PRECISION', self.load(value__attention__q_b='bfp8', source__attention__q_b='official')):
            store = dense_pages.Store(0, RELEASE)
            self.assertEqual(store.bits('blk.5.attn_q_b.weight'), 8)
            self.assertEqual(store.get('blk.5.attn_q_b.weight', 32768, 1280), (8, None))

    def test_experts_that_the_set_does_not_have(self):
        folder = self.root/'set/rank1'
        folder.mkdir(parents=True)
        row = dict(calib_rank=0, gu2=[0, 1], dn2=[0, 1], dn4i=[0, 1])
        (folder/'layer-03.json').write_text(json.dumps(dict(experts={'5': dict(row, gu4=[0, 1]), '301': row})))
        gu, dn = (np.full((40, 384), 2, np.int8) for _ in 'ab')
        p = replace(PRECISION, source=dict(PRECISION.source, experts=str(self.root/'set')), experts=(gu, dn))
        gu[3, 5] = dn[3, 301] = 4
        self.assertEqual(expert_store.Store(p, 1).entry(3, 5), dict(row, gu4=[0, 1]))
        self.assertEqual(expert_store.Store(p, 1).entry(3, 301), row)
        gu[3, 301] = 4
        with self.assertRaisesRegex(ValueError, 'has no gu4 pages of expert 3/301, which the precision profile asks for'):
            expert_store.Store(p, 1).entry(3, 5)

    def against_prefill(self, p):
        kernels.check(MODEL, LAYOUT, p)                         # without the prefill there is nothing against it
        with self.assertRaises(ValueError) as e:
            kernels.check(MODEL, LAYOUT, p, prefill=True)
        return str(e.exception).splitlines()[1:]

    def test_formats_that_the_prefill_cannot_read(self):
        """Each part of its table in every other format that a profile can name: in all layers, and in one or two."""
        for part, (good,) in PREFILL.items():
            others = set(FORMATS[part])-{good}
            self.assertTrue(others, 'nobody can name another format')
            for bad in others:
                for choice, where in ((bad, ''), ({bad: [5], good: '*'}, ' in layer 5'), ({bad: [3, 21], good: '*'}, ' in layers 3, 21')):
                    with self.subTest(part, choice=choice):
                        p = self.load(**{'value__'+part.replace('.', '__'): choice})
                        self.assertEqual(self.against_prefill(p), [f'  {part} is {bad}{where}: with the chunked prefill it must be {good}'])

    def test_the_reasons_against_model_and_precision_come_together(self):
        model = replace(MODEL, vocab=151936)
        with self.assertRaisesRegex(ValueError, '(?s)129,280 tokens.*attention.output_b is bfp8'):
            kernels.check(model, replace(LAYOUT, model=model), self.load(value__attention__output_b='bfp8'), prefill=True)

    def test_formats_that_the_prefill_can_read(self):
        kernels.check(MODEL, LAYOUT, self.load(value__attention__q_b='bfp8', value__attention__output_a='bfp8',
                                               value__experts='bfp2', packing__card='t1792-i'), prefill=True)

    def test_draft_sources_that_do_not_go_together(self):
        for part, source in (('attention', 'official'), ('experts', 'official'), ('head', 'another.json'), ('seed', 'draft_converted.json')):
            with self.subTest(part), self.assertRaisesRegex(ValueError, 'precision new: .*come from one converted set'):
                draft_converted.load(self.load(**{'source__draft__'+part: source}))


if __name__ == '__main__':
    unittest.main()
