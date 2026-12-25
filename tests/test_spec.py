"""The description of DeepSeek V4.1 on two hosts with two cards each gives the numbers the engine used to spell out."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from rapidtt.spec import ACTIVE, CONFIG, HERE, LAYOUT, MODEL, PRECISIONS, STATE, machine, ngram, precision
from rapidtt.spec.layout import HUB, LEAF, Layout
from rapidtt.spec.model import FeedForward, GroupedAttention, ImageRope, load
from rapidtt.spec.state import ANY, PAGES, State, declare


TEXT, VISION = ('model_type', 'attention_dropout', 'initializer_range', 'use_cache'), ('model_type', 'initializer_range')
MISTRAL = {'rope_theta', 'converted', 'dsa.fp8_indexer', 'dsa.fp8_kv_cache', 'mtp.dsa.fp8_indexer', 'mtp.dsa.fp8_kv_cache',
           'moe.expert_parallel', 'moe.expert_model_parallel', 'moe.experts_fake_quant', 'residual.wide_residual.write_init_scale',
           'residual.wide_residual.retention.init'}
# Nothing that is computed depends on these keys of the official files: file: key.key.
FREE = {
    'deepseek-v4.1-flash-1214': {'architectures', 'transformers_version', 'vision_config.model_type',
                                 *('text_config.'+k for k in (*TEXT, 'engram_vocab_size'))},
    'muse-glimmer-1.5': {'architectures', 'transformers_version', 'video_token_id', *('text_config.'+k for k in TEXT),
                         'vision_config.model_type', 'vision_config.video_compression_ratio',
                         *('processor:'+k for k in ('processor_class', 'video_processor')),
                         *('draft:'+k for k in ('architectures', 'model_type', 'use_cache', 'bos_token_id', 'eos_token_id',
                                                'pad_token_id'))},
    'qwen4-35b-a3b': {'architectures', 'transformers_version', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id',
                      *('text_config.'+k for k in (*TEXT, 'output_router_logits', 'router_aux_loss_coef', 'full_attention_interval',
                                                   'make_ngram_vocab_size_divisible_by', 'split_ngram_parts')),
                      *('vision_config.'+k for k in VISION),
                      *('processor:'+k for k in ('processor_class', 'auto_map'))},
    'mistral-5-nano': MISTRAL | {'quantization'},
    'mistral-5-flash': MISTRAL,
}


class ConfigTest(unittest.TestCase):
    """The builder has decided about every key of config.json, and of the other files of a release that it reads."""
    def files(self, name):
        path = CONFIG/f'models/{name}.json'
        return {None: path, **{f.stem: f for f in path.with_suffix('').glob('*.json')}}

    def model(self, *way, value, name=ACTIVE['model'], file=None):
        """The model with another value at the end of the way."""
        with tempfile.TemporaryDirectory() as tmp:
            for key, path in self.files(name).items():
                config = section = json.loads(path.read_text())
                if key == file:
                    for k in way[:-1]:
                        section = section[k]
                    section[way[-1]] = value(section.get(way[-1]))
                to = Path(tmp)/'config'/f'{key}.json' if key else Path(tmp)/'config.json'
                to.parent.mkdir(exist_ok=True)
                to.write_text(json.dumps(config))
            return load(Path(tmp)/'config.json')

    def test_there_is_a_set_of_keys_for_every_model(self):
        self.assertEqual({f.stem for f in (CONFIG/'models').glob('*.json')}, FREE.keys())

    def test_every_key_changes_the_model_or_is_refused(self):
        def other(v):
            if isinstance(v, list):
                return [other(v[0]), *v[1:]] if v else ['another']
            return not v if isinstance(v, bool) else v+1 if isinstance(v, (int, float)) else 'another'

        def ways(section, file, *way):
            for key, v in section.items():
                free = '.'.join((*way, key)) in free_here
                yield from ways(v, file, *way, key) if isinstance(v, dict) and not free else [(*way, key)]
        for name, free in FREE.items():
            model, without = load(CONFIG/f'models/{name}.json'), set()
            for file, path in self.files(name).items():
                prefix = f'{file}:' if file else ''
                free_here = {k.removeprefix(prefix) for k in free if k.startswith(prefix)}
                for way in ways(json.loads(path.read_text()), file):
                    try:
                        same = self.model(*way, value=other, name=name, file=file) == model
                    except ValueError:
                        continue
                    if same:
                        without.add(prefix+'.'.join(way))
            with self.subTest(name):
                self.assertEqual(without, free)

    def test_what_the_kernels_have_built_in(self):
        for key, value in (('hidden_act', 'gelu'), ('attention_bias', True), ('tie_word_embeddings', True), ('topk_method', 'greedy'),
                           ('norm_topk_prob', False)):
            with self.subTest(key), self.assertRaisesRegex(ValueError, key):
                self.model('text_config', key, value=lambda _: value)
        with self.assertRaisesRegex(ValueError, 'rope_type'):
            self.model('text_config', 'rope_scaling', 'rope_type', value=lambda _: 'longrope')
        with self.assertRaisesRegex(ValueError, 'quantization_config'):
            self.model('quantization_config', 'weight_block_size', value=lambda _: [32, 64])

    def test_a_key_that_nobody_knows(self):
        v41 = 'deepseek-v4.1-flash-1214'
        for name, file, *way in ((v41, None, 'attn_scale'), (v41, None, 'text_config', 'attn_scale'),
                                 (v41, None, 'text_config', 'rope_scaling', 'attn_scale'),
                                 ('muse-glimmer-1.5', 'draft', 'dflash_config', 'attn_scale'), ('qwen4-35b-a3b', 'processor', 'crop'),
                                 ('mistral-5-nano', None, 'residual', 'wide_residual', 'retention', 'max')):
            with self.subTest(way), self.assertRaisesRegex(ValueError, 'does not say what these keys mean: '+'.'.join(way)):
                self.model(*way, value=lambda _: 1, name=name, file=file)


class ModelTest(unittest.TestCase):
    def test_dimensions(self):
        m = MODEL
        self.assertEqual((m.depth, m.hidden, m.streams_dim, m.vocab, m.context), (40, 5120, 20480, 129280, 1 << 20))
        self.assertEqual((m.bos, m.eos, m.pad, m.norm_eps), (0, 1, 2, 1e-20))
        a = m.attention
        self.assertEqual((a.heads, a.head_dim, a.kv_dim, a.q_rank, a.out_groups*a.out_rank, a.window),
                         (64, 512, 512, 1280, 8192, 128))
        self.assertEqual((m.moe.experts, m.moe.top_k, m.moe.inner, m.moe.shared_inner), (384, 6, 2304, 2304))
        self.assertEqual((m.hc.streams, m.hc.gates), (4, 24))
        self.assertEqual((m.ngram.order, m.ngram.rows, m.ngram.width, m.ngram_kv_dim), (4, 24, 6144, 25600))
        self.assertEqual((m.ngram.tokens, m.ngram.table, [m.layers[l].ngram.table for l in m.ngram_layers]),
                         (99092, None, [384006168, 384016682]))
        self.assertEqual((m.index.keep, m.index.heads, m.index.dim), (512, 32, 128))

    def test_layers(self):
        self.assertEqual(MODEL.ngram_layers, (1, 14))
        self.assertEqual(MODEL.sources, (2, 8, 14, 20))
        self.assertEqual(MODEL.selectors, (2, 8, 14, 20, 24, 28, 32, 36))
        self.assertEqual(MODEL.nominators, (20,))
        for l, layer in enumerate(MODEL.layers):
            look = layer.mixer.lookup
            if l < 2:
                self.assertIsNone(look)
                continue
            self.assertEqual((look.source, look.selector, look.ratio),
                             (2+(l-2)//6*6,)*2 + (2,) if l < 20 else (20, l//4*4, 1))
            self.assertEqual(look.candidates is not None, l >= 24)
            self.assertEqual(look.ranked_from, 1025 if l < 20 else 512)
        c = MODEL.layers[24].mixer.lookup.candidates
        self.assertEqual((c.layer, c.blocks, c.block, c.records), (20, 2048, 8, 16384))
        self.assertEqual(MODEL.candidates, c)

    def test_draft(self):
        d = MODEL.draft
        self.assertEqual((len(d.layers), d.block, d.taps, d.noise_token, d.markov_rank), (3, 5, (37, 38, 39), 128799, 256))
        self.assertEqual((d.layers[0].ffn.experts, d.layers[0].ffn.top_k, d.layers[0].ffn.inner), (128, 3, 2304))
        self.assertTrue(all(l.mixer.lookup is None for l in d.layers))

    def test_common_part_of_layers_that_differ(self):
        layers = list(MODEL.layers)
        layers[3] = replace(layers[3], ffn=replace(MODEL.moe, experts=256))
        with self.assertRaisesRegex(ValueError, 'layers'):
            replace(MODEL, layers=tuple(layers)).moe


class ReleaseTest(unittest.TestCase):
    """The other models. Every shape in their releases follows from these numbers."""
    @classmethod
    def setUpClass(cls):
        cls.glimmer, cls.qwen, cls.nano, cls.flash = (load(CONFIG/f'models/{name}.json') for name in (
            'muse-glimmer-1.5', 'qwen4-35b-a3b', 'mistral-5-nano', 'mistral-5-flash'))

    def where(self, m, part, kind):
        return [i for i, l in enumerate(m.layers) if isinstance(getattr(l, part), kind)]

    def test_ends(self):
        for m, *want in ((self.glimmer, 'muse_glimmer', 52, 6656, 202048, 200000, 200001, 1e-5),
                         (self.qwen, 'qwen4_moe', 40, 2048, 248320, 248044, 248044, 1e-6),
                         (self.nano, 'mistral_large5', 40, 3072, 262144, 1, 2, 1e-5),
                         (self.flash, 'mistral_large5', 52, 5632, 262144, 1, 2, 1e-5)):
            self.assertEqual([m.name, m.depth, m.hidden, m.vocab, m.bos, m.eos, m.norm_eps], want)
            self.assertEqual((m.context, m.embed_norm, m.softcap is not None), (1 << 20, m is self.glimmer, m is self.glimmer))
            self.assertEqual((m.sources, m.selectors, m.nominators), ((), (), ()))

    def test_attention(self):
        everywhere = [i for i, l in enumerate(self.glimmer.layers) if l.mixer.window is None]
        self.assertEqual(everywhere, list(range(3, 52, 4)))
        for i, l in enumerate(self.glimmer.layers):
            a = l.mixer
            self.assertEqual((a.heads, a.head_dim, a.kv_heads, a.gated, a.norm.queries, a.norm.scaled), (32, 128, 2, True, 3.87, False))
            self.assertEqual((a.window, a.rope and (a.rope.theta, a.rope.dims)), (None, None) if i in everywhere else (2048, (500000, 128)))
        a = self.qwen.layers[3].mixer
        self.assertEqual((a.heads, a.head_dim, a.kv_heads, a.gated, a.rope.dims), (16, 256, 2, True, 64))
        self.assertEqual((a.index.keep, a.index.block, a.index.heads, a.index.dim, a.index.weighted), (2048, 4, 4, 128, False))
        self.assertIsInstance(a.rope, ImageRope)
        for m, heads, own in (self.nano, 16, 4), (self.flash, 32, 8):
            a = m.layers[3].mixer
            self.assertEqual((a.heads, a.head_dim, a.kv_heads, a.gated, a.rope, a.norm), (heads, 256, 1, False, None, None))
            self.assertEqual((a.index.keep, a.index.block, a.index.heads, a.index.dim, a.index.weighted), (2048, 1, own, 128, True))

    def test_linear_attention(self):
        for m, sparse, heads, values, channels, fade in ((self.qwen, range(3, 40, 4), 32, 128, 8192, None),
                                                         (self.nano, (3, 7, 12, 17, 22, 27, 32, 36), 24, 64, 16896, None),
                                                         (self.flash, (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48), 40, 64, 28160, -20)):
            self.assertEqual(self.where(m, 'mixer', GroupedAttention), list(sparse))
            a = m.layers[0].mixer
            self.assertEqual((a.heads, a.key_dim, a.value_dim, a.conv, a.channels, a.state, a.fade),
                             (heads, 128, values, 4, channels, heads*128*values, fade))
        self.assertEqual([m.layers[0].mixer.updates for m in (self.qwen, self.nano, self.flash)], [1, 3, 3])

    def test_experts(self):
        for m, layers, experts, top_k, inner, latent in ((self.qwen, 40, 256, 8, 512, None), (self.nano, 28, 512, 10, 4096, 768),
                                                         (self.flash, 36, 512, 10, 7168, 1536)):
            self.assertEqual(len(m.routed), layers)
            self.assertEqual((m.moe.experts, m.moe.top_k, m.moe.expert.inner, m.moe.latent), (experts, top_k, inner, latent))
        self.assertEqual([m.moe.bias for m in (self.qwen, self.nano, self.flash)], [None, 'score', 'logit'])
        self.assertEqual([sum(l.ffn is None for l in m.layers) for m in (self.nano, self.flash)], [8, 12])
        self.assertEqual([[l.ffn.inner for l in m.layers if isinstance(l.ffn, FeedForward)] for m in (self.nano, self.flash)],
                         [[12288]*4, [22528]*4])
        self.assertEqual([m.hc.streams for m in (self.glimmer, self.qwen, self.nano, self.flash)], [1, 4, 3, 3])
        self.assertEqual([m.draft.layers[0].ffn.early for m in (self.nano, self.flash)], [True, False])

    def test_drafts(self):
        d = self.glimmer.draft
        self.assertEqual((len(d.layers), d.block, d.taps, d.noise_token), (5, 15, (1, 13, 25, 37, 49), 201818))
        self.assertEqual([(len(m.draft.layers), m.draft.depth) for m in (self.qwen, self.nano, self.flash)], [(1, None), (1, 3), (1, 3)])

    def test_ngrams(self):
        """The first and the last numbers in the release."""
        self.assertEqual(self.qwen.ngram_layers, (1,))
        n, h = self.qwen.layers[1].ngram, ngram.load(None, self.qwen)
        self.assertEqual((n.rows, n.width, n.conv, n.dilation, n.pad, n.table), (16, 2048, 4, 3, 248044, 160003086))
        self.assertEqual(h.factors, {1: [23703573157769, 20109073645365, 8052911324071]})
        self.assertEqual((h.primes[1][0], h.primes[1][-1], h.offsets[1][:2], h.offsets[1][-1]),
                         (10000019, 10000339, [0, 10000019], 150002747))
        self.assertTrue(all(ngram.load(None, m) is None for m in (self.glimmer, self.nano, self.flash)))


    def test_state(self):
        """What the layers keep, and how far a sequence can go back: Glimmer in its windows, the others not at all."""
        for m, rewind, grain, latest, planes in (
                (self.glimmer, 2048, 1, False, {'keys.0': 'ring', 'values.0': 'ring', 'keys.3': 'pages', 'values.51': 'pages',
                                                'draft.keys.4': 'ring'}),
                (self.qwen, 0, 4, True, {'matrix.0': 'latest', 'conv.38': 'latest', 'ngram.1': 'latest', 'keys.3': 'pages',
                                         'index.39': 'pages', 'block.3': 'ring', 'draft.index.0': 'pages', 'draft.block.0': 'ring',
                                         'draft.hidden': 'latest'}),
                (self.nano, 0, 1, True, {'matrix.39': 'latest', 'values.36': 'pages', 'index.36': 'pages', 'draft.values.0': 'pages',
                                         'draft.hidden': 'latest'})):
            state = declare(m)
            self.assertEqual((state.rewind, state.grain, state.latest), (rewind, grain, latest))
            self.assertLessEqual(planes.items(), {p.name: p.kind for p in state}.items())
            self.assertEqual({p.layer for p in state}, {None, *range(m.depth)})
        self.assertEqual(len(declare(self.glimmer).planes), 2*(52+5))
        p = declare(self.qwen)['matrix.0']
        self.assertEqual((p.rewind, p.record(7), p.row(7)), (0, None, None))
        self.assertEqual(State({}).rewind, ANY)                 # nothing but pages


class OtherModelTest(unittest.TestCase):
    def test_a_model_need_not_have_ngrams_a_draft_or_lookup(self):
        """Qwen4 and the Mistral models have none of the three. This loads what rapidtt.spec loads."""
        parts = 'ngram', 'draft', 'lookup'
        for missing in (*((part,) for part in parts), parts):
            with self.subTest(missing=missing):
                has = {part: part not in missing for part in parts}
                m = replace(MODEL, draft=MODEL.draft if has['draft'] else None, layers=tuple(
                    replace(l, ngram=l.ngram if has['ngram'] else None,
                            mixer=l.mixer if has['lookup'] else replace(l.mixer, lookup=None)) for l in MODEL.layers))
                layout = Layout(m)
                precision.load(PRECISIONS/f'{ACTIVE["precision"]}.json', m)
                machine.load(HERE, ACTIVE['model'], layout)
                table = ngram.load(CONFIG/f'models/{ACTIVE["model"]}.npz', m)
                self.assertEqual((m.ngram_layers, table is not None), ((1, 14), True) if has['ngram'] else ((), False))
                self.assertEqual([l for l in range(m.depth) if layout.ends_run(l)], [0, 13, 19, 39] if has['ngram'] else [19, 39])
                self.assertEqual([bool(layers) for layers in (m.sources, m.selectors, m.nominators)], [has['lookup']]*3)
                self.assertEqual({p.name.rpartition('.')[0] for p in declare(m)},
                                 {'attn.window', *['attn.global', 'attn.tiles', 'attn.keys', 'attn.partial']*has['lookup'],
                                  *['draft.kv']*has['draft']})

    def test_a_config_without_layers_of_a_draft_has_none(self):
        config = json.loads((CONFIG/f'models/{ACTIVE["model"]}.json').read_text())
        config['text_config'].update(num_nextn_predict_layers=0, compress_ratios=config['text_config']['compress_ratios'][:40])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.json'
            path.write_text(json.dumps(config))
            self.assertEqual(load(path), replace(MODEL, draft=None))


class LayoutTest(unittest.TestCase):
    def test_two_by_two(self):
        y = LAYOUT
        self.assertEqual([y.layer_rank(l) for l in range(40)], [l//20 for l in range(40)])
        self.assertEqual([y.layers(r) for r in (0, 1)], [range(0, 20), range(20, 40)])
        self.assertEqual([l for l in range(40) if y.ends_run(l)], [0, 13, 19, 39])
        self.assertEqual([y.expert_rank(e) for e in range(384)], [e % 2 for e in range(384)])
        self.assertEqual([y.experts(r) for r in (0, 1)], [range(0, 384, 2), range(1, 384, 2)])
        self.assertEqual([y.shard(r, c) for r in (0, 1) for c in (0, 1)], [0, 1, 2, 3])
        self.assertEqual([y.parts_of(r, c) for r in (0, 1) for c in (0, 1)], [range(i, i+1) for i in range(4)])
        self.assertEqual([y.heads(p) for p in range(4)], [range(16*i, 16*i+16) for i in range(4)])
        self.assertEqual((y.shards, y.embed_rank, y.ngram_rank, y.head_rank, y.draft_rank), (4, 0, 0, 1, 1))

    def test_a_layer_begins_with_the_experts_of_the_same_shard_on_any_number_of_ranks(self):
        for ranks in (1, 2):
            y = Layout(MODEL, ranks=ranks)
            self.assertEqual([y.first_shard(l) for l in range(40)], [LAYOUT.layer_rank(l) for l in range(40)])

    def test_one_card_has_all_parts(self):
        for ranks in (1, 2):
            y = Layout(MODEL, ranks=ranks, cards=1)
            self.assertEqual([p for r in range(ranks) for p in y.parts_of(r, HUB)], list(range(4)))
            self.assertEqual(y.shared_card, HUB)

    def test_one_rank_keeps_the_arithmetic(self):
        y = Layout(MODEL, ranks=1)
        self.assertEqual([y.stage(l) for l in range(40)], [LAYOUT.stage(l) for l in range(40)])
        self.assertEqual({y.layer_rank(l) for l in range(40)}, {0})
        self.assertEqual([l for l in range(40) if y.ends_run(l)], [0, 13, 39])
        self.assertEqual(y.layers(0), range(40))
        self.assertEqual(list(y.experts(0)), list(range(384)))
        self.assertEqual((y.shards, y.head_rank, y.draft_rank), (2, 0, 0))
        self.assertEqual([y.parts_of(0, c) for c in (0, 1)], [range(2), range(2, 4)])
        self.assertEqual(y.shared_card, LEAF)

    def test_what_cannot_be_divided(self):
        with self.assertRaises(ValueError):
            Layout(MODEL, ranks=3)


class StateTest(unittest.TestCase):
    def test_planes(self):
        names = [f'attn.window.{l}' for l in range(40)] + [f'draft.kv.{i}' for i in range(3)]
        names += [f'attn.{kind}.{s}' for kind in ('global', 'tiles', 'keys') for s in (2, 8, 14, 20)]
        names += [f'attn.partial.{s}' for s in (2, 8, 14)]
        self.assertEqual(sorted(p.name for p in STATE), sorted(names))
        rows = {p.name: (p.rows, p.words, p.ratio) for p in STATE}
        self.assertEqual(rows['attn.window.0'], (160, 512, 1))
        self.assertEqual(rows['draft.kv.2'], (160, 512, 1))
        self.assertEqual(rows['attn.partial.2'], (17, 1024, 2))
        self.assertEqual((rows['attn.keys.2'], rows['attn.keys.20']), ((256, 128, 2), (256, 128, 1)))
        self.assertEqual((rows['attn.global.8'], rows['attn.global.20']), ((0, 96, 2), (0, 96, 1)))
        self.assertEqual(rows['attn.tiles.14'], (0, 272, 2))
        self.assertEqual([p.name for p in STATE if p.paneled], [f'attn.tiles.{s}' for s in (2, 8, 14, 20)])
        self.assertTrue('attn.keys.2' in STATE and 'attn.page_table' not in STATE)

    def test_every_card_has_what_the_heads_read(self):
        def kinds(rank, card):
            return {(p.name.split('.')[1], LAYOUT.plane_rank(p)) for p in STATE if LAYOUT.has_plane(rank, card, p)}
        shared = {('window', 0), ('window', 1), ('global', 0), ('global', 1), ('partial', 0)}
        self.assertEqual([kinds(0, 1), kinds(1, 1)], [shared, shared])
        self.assertEqual(kinds(0, 0) - shared, {('tiles', 0), ('keys', 0)})
        self.assertEqual(kinds(1, 0) - shared, {('tiles', 1), ('keys', 1), ('kv', 1)})     # and the draft's rings
        for p in STATE:
            self.assertEqual(p.layer, None if p.name.startswith('draft.') else int(p.name.split('.')[2]))

    def test_live_rows(self):
        def live(name, *n):
            return [STATE[name].live(i) for i in n]
        self.assertEqual(live('attn.window.7', 0, 1, 160, 161), [0, 1, 160, 160])
        self.assertEqual(live('attn.global.2', 1, 2, 3, 4096), [0, 1, 1, 2048])
        self.assertEqual(live('attn.tiles.20', 1, 32, 33, 4096), [4, 4, 8, 512])
        self.assertEqual(live('attn.partial.8', 1, 2, 3), [17, 0, 17])

    def test_a_position_writes_the_same_rows_as_before(self):
        for pos in range(1000):
            self.assertEqual(STATE['attn.window.3'].row(pos), pos % 160)
            self.assertEqual(STATE['attn.global.20'].row(pos), pos)
            self.assertEqual(STATE['attn.global.2'].row(pos), pos//2 if pos % 2 else None)
            self.assertEqual(STATE['attn.keys.2'].row(pos), pos//2 % 256 if pos % 2 else None)
            self.assertEqual(STATE['attn.partial.2'].row(pos), None if pos % 2 else pos//2 % 17)
        for p in STATE:
            for q in STATE:
                same = all(p.row(pos) == q.row(pos) for pos in range(600))
                self.assertEqual(p.addressing == q.addressing, same, (p.name, q.name))

    def test_rewind(self):
        self.assertEqual({p.name.split('.')[1]: p.rewind for p in STATE if p.name.endswith('.2')},
                         {'window': 32, 'global': None, 'tiles': None, 'keys': 448, 'partial': 33, 'kv': 32})
        self.assertEqual(STATE.rewind, 32)
        self.assertTrue(all(p.rewind is None for p in STATE if p.kind == PAGES))

    def test_grain(self):
        self.assertEqual(STATE.grain, 2)
        for n in range(0, 100, STATE.grain):
            self.assertFalse(any(p.live(n) for p in STATE if p.carry))
        ratios = [replace(p, ratio=3) if p.name == 'attn.global.20' else p for p in STATE]
        self.assertEqual(State({p.name: p for p in ratios}).grain, 6)


if __name__ == '__main__':
    unittest.main()
