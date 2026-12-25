"""The kernels that DeepSeek V4.1 uses, and what they can compute besides. A change of the choice changes the speed, or, if a
kernel is not exact, the results."""
from collections import defaultdict
from contextlib import ExitStack, suppress
from dataclasses import fields, is_dataclass, replace
from functools import partial, reduce
from importlib import import_module
from itertools import product
from pathlib import Path
import re
import tempfile
from typing import get_args, get_type_hints
import unittest
from unittest.mock import patch

from rapidtt import kernel_files
from rapidtt.kernel_files import KERNELS as KERNEL_FILES
from rapidtt.spec import LAYOUT, MODEL, PRECISION, kernels
from rapidtt.spec.kernels import KERNELS, Kernel, choose
from rapidtt.spec.layout import Layout
from rapidtt.spec.model import SoftCap
from rapidtt.v41.chunk_prime import LOOKUP_MIB
from rapidtt.v41.executor import Step
from tests import v41_graph

# Every module that asks for a kernel.
ASKERS = [import_module(f'rapidtt.v41.{p.stem}') for p in sorted((KERNEL_FILES.parent/'v41').glob('*.py')) if ' choose(' in p.read_text()]


def by_rows(operation, **case):
    return [choose(operation, rows=n, **case) for n in range(1, 9)]


class ChoiceTest(unittest.TestCase):
    def test_v41_attention(self):
        self.assertEqual(by_rows('attention.query', lookup=True), ['apart']*2 + ['split']*6)
        self.assertEqual(by_rows('attention.query', lookup=True, alone=True), ['apart']*2 + ['before']*3 + ['beside']*3)
        self.assertEqual(by_rows('attention.query', lookup=False), ['apart']*2 + ['packet']*6)
        self.assertEqual(by_rows('attention.heads'), ['parts']*3 + ['crush']*5)
        self.assertEqual(by_rows('projection.linear'), ['plain']*4 + ['pipeline']*4)

    def test_v41_scan(self):
        """The executor records a step for positions below 2,048, one for a sequence from 262,144 on, and one for the rest."""
        steps = dict(short=True, far=False), dict(short=False, far=False), dict(short=False, far=True)
        self.assertEqual([choose('index.scan', **step) for step in steps], ['short', 'hub', 'cards'])

    def test_v41_scores(self):
        def one_sequence(records):
            return [choose('index.score', records=records, rows=n, group=n, solo=True) for n in range(1, 9)]
        self.assertEqual(one_sequence('full'), ['rows'] + ['cast']*5 + ['pairs']*2)
        self.assertEqual(one_sequence('short'), ['rows'] + ['pairs']*7)
        self.assertEqual(one_sequence('subset'), ['rows']*8)
        # Eight sequences with a row each. Two or four sequences with a drafted block each.
        self.assertEqual(choose('index.score', records='full', rows=8, group=1, solo=False), 'rows')
        for sequences, block in (2, 3), (2, 6), (4, 4):
            self.assertEqual(choose('index.score', records='full', rows=sequences*block, group=block, solo=False), 'cast')

    def test_v41_top(self):
        # All records on one card and on four, with one position in a record and with two. Then the blocks to nominate.
        for mode, pages in ('full', 512), ('full', 256), ('full', 128), ('full', 64), ('blocks', 64):
            self.assertEqual(by_rows('index.top', mode=mode, pages=pages, beside=False), ['levels'] + ['fused']*7)
        # The first 2,048 records. With Q_b beside it, a step gets the slower kernel.
        self.assertEqual(by_rows('index.top', mode='short', pages=1, beside=False), ['short']*8)
        self.assertEqual(by_rows('index.top', mode='short', pages=1, beside=True), ['levels']*8)
        # The records of the nominated blocks, and the lists of four cards. The prefill has 32 rows.
        self.assertEqual(by_rows('index.top', mode='subset', pages=8, beside=False), ['short']*8)
        self.assertEqual(by_rows('index.top', mode='subset', pages=8, beside=True), ['levels']*8)
        self.assertEqual(by_rows('index.top', mode='merge', pages=1, beside=False), ['levels']*8)
        self.assertEqual(choose('index.top', mode='subset', rows=32, pages=8, beside=False), 'short')

    def test_v41_residual_and_experts(self):
        """A step has one microbatch of 1 to 8 rows, or of up to 16 if it predicts nothing or has blocks of several
        sequences. Only a step of more independent rows has two microbatches: then none is alone."""
        def by_rows(operation, last=16, **case):
            return [choose(operation, rows=n, **case) for n in range(1, last+1)]
        self.assertEqual(by_rows('gates.card'), ['leaf']*3 + ['hub']*5 + ['leaf']*8)
        self.assertEqual(by_rows('gates.card', alone=False), ['leaf']*16)
        self.assertEqual(by_rows('gates'), ['tail']*8 + ['slices']*8)
        self.assertEqual(by_rows('router'), ['tail']*3 + ['sends']*5 + ['slices']*8)
        self.assertEqual(by_rows('router', alone=False), ['tail']*8 + ['slices']*8)
        self.assertEqual(by_rows('residual', target=True), ['any']*5 + ['six'] + ['spill']*2 + ['any']*8)
        self.assertEqual(by_rows('experts.gate'), ['root'] + ['each']*3 + ['multicast']*4 + ['each']*8)
        self.assertEqual(by_rows('experts.return'), ['whole']*4 + ['early']*4 + ['links']*8)
        self.assertEqual(by_rows('experts.return', alone=False), ['whole']*8 + ['links']*8)
        self.assertEqual([choose('experts.sum', last=last) for last in (False, True)], ['residual', 'alone'])
        # The weights of the heads of the index, its keys and its queries: these on one card and on four.
        for strips, kernel in (8, 'grid'), (32, 'once'), (1024, 'once'), (128, 'once'):
            self.assertEqual(by_rows('product.fp32', 10, strips=strips), [kernel]*8 + ['panels']*2)
        self.assertEqual(by_rows('ngram.gate'), ['passes']*16)
        self.assertEqual([choose('ngram.gate', rows=512, halves=n) for n in (1, 2)], ['rows']*2)      # prefill
        with self.assertRaisesRegex(ValueError, 'no kernel for ngram.gate'):
            choose('ngram.gate', rows=64)
        self.assertEqual([choose('head', alone=alone) for alone in (True, False)], ['ids', 'logits'])

    def test_v41_draft(self):
        """Five rows for one sequence, and two to eight single ones."""
        self.assertEqual(by_rows('product.fp32', strips=6), ['grid']*8)
        self.assertEqual([choose('residual', rows=n, target=False) for n in range(1, 9)], ['any']*8)

    def test_the_last_kernel_is_the_general_one_or_the_case_is_refused(self):
        with patch.dict(KERNELS, {'x': (Kernel('fast', lambda rows, **_: rows < 4, 'under 4 rows'),)}):
            self.assertEqual(choose('x', rows=3), 'fast')
            with self.assertRaisesRegex(ValueError, 'no kernel for x .*under 4 rows'):
                choose('x', rows=4)


class StepTest(unittest.TestCase):
    """What the steps of the executor really take, for 1 to 8 rows of one sequence. The tests above show what they would
    get for a case; here a case that changed shows as well."""
    # Of a step that predicts, at any position. The last layer of a run adds the experts without the next residual.
    ALWAYS = {'attention.query': ['apart']*2 + ['packet split']*6,
              'attention.heads': ['parts']*3 + ['crush']*5,
              'projection.linear': ['plain']*4 + ['pipeline']*4,
              'gates.card': ['leaf']*3 + ['hub']*5, 'gates': ['tail']*8,
              'router': ['tail']*3 + ['sends']*5,
              'experts.gate': ['root'] + ['each']*3 + ['multicast']*4,
              'experts.return': ['whole']*4 + ['early']*4,
              'experts.sum': ['alone residual']*8,
              'residual': ['any']*5 + ['six'] + ['spill']*2,
              'head': ['ids']*8}

    def chosen(self, rank, scan):
        """{operation: the kernels of all layers, for each number of rows}"""
        table = defaultdict(list)
        for rows in range(1, 9):
            e = v41_graph.engine(rank)
            e.small_index, e.scan4 = scan == 'short', scan == 'cards'
            names = defaultdict(set)

            def spy(operation, **case):
                name = choose(operation, **case)
                names[operation].add(name)
                return name
            with ExitStack() as patches:
                for module in ASKERS:
                    patches.enter_context(patch.object(module, 'choose', spy))
                patches.enter_context(patch('rapidtt.v41.executor.Graph', v41_graph.Census))
                Step(e, rows, 8, True).close()
            for operation, found in names.items():
                table[operation].append(' '.join(sorted(found)))
        return table

    def test_v41_steps(self):
        # On rank 1, layer 20 nominates blocks and four later layers rank them in L1.
        for rank, scan, score, top in (
                (0, 'short', ['rows'] + ['pairs']*7, ['short']*8),
                (1, 'short', ['rows'] + ['pairs']*7, ['short']*8),
                (0, 'hub', ['rows'] + ['cast']*5 + ['pairs']*2, ['levels'] + ['fused']*7),
                (1, 'hub', ['rows'] + ['cast rows']*5 + ['pairs rows']*2, ['levels short'] + ['fused short']*7),
                # The lists of the four cards are merged level by level.
                (0, 'cards', ['rows'] + ['cast']*5 + ['pairs']*2, ['levels'] + ['fused levels']*7),
                (1, 'cards', ['rows'] + ['cast rows']*5 + ['pairs rows']*2, ['levels short'] + ['fused levels short']*7)):
            with self.subTest(rank=rank, scan=scan):
                self.assertEqual(self.chosen(rank, scan), {
                    **self.ALWAYS, **({} if rank else {'ngram.gate': ['passes']*8}),
                    'index.scan': [scan]*8, 'index.score': score, 'index.top': top,
                    'product.fp32': ['grid once']*8})


def places(part, way=()):
    """Every field of a description and of the parts in it: the way there, the value, and whether it may be None."""
    types = get_type_hints(type(part))
    for f in fields(part):
        value, there = getattr(part, f.name), (*way, f.name)
        yield there, value, type(None) in get_args(types[f.name])
        if is_dataclass(value):
            yield from places(value, there)
        for i, v in enumerate(value if isinstance(value, tuple) else ()):
            if is_dataclass(v):
                yield from places(v, (*there, i))


def put(part, way, change):
    """The description with change(value) at the end of the way. A part that is not there stays away."""
    if not way or part is None:
        return part if way else change(part)
    key, *way = way
    if isinstance(key, int):
        return (*part[:key], put(part[key], way, change), *part[key+1:])
    return replace(part, **{key: put(getattr(part, key), way, change)})


def everywhere(part, layers=range(MODEL.depth), **numbers):
    """V4.1 with other numbers in one part of these layers."""
    return replace(MODEL, layers=tuple(
        put(l, part.split('.'), lambda v: v and replace(v, **numbers)) if i in layers else l for i, l in enumerate(MODEL.layers)))


def lookups(sources=MODEL.sources, selectors=MODEL.selectors, nominator=20, **numbers):
    """V4.1 with records from other layers and other rankings, of candidates in the layers after the nominator."""
    def change(i, look):
        source, selector = (max(l for l in ids if l <= i) for ids in (sources, selectors))
        candidates = replace(MODEL.candidates, layer=nominator) if selector > nominator else None
        return replace(look, source=source, selector=selector, candidates=candidates, **numbers)
    return replace(MODEL, layers=tuple(put(l, ('mixer', 'lookup'), partial(change, i)) if l.mixer.lookup else l
                                       for i, l in enumerate(MODEL.layers)))


def ngrams(*layers, model=MODEL):
    """The model with its n-gram rows in these layers."""
    rows = dict(zip(layers, (l.ngram for l in model.layers if l.ngram)))
    return replace(model, layers=tuple(replace(l, ngram=rows.get(i)) for i, l in enumerate(model.layers)))


def draft(**numbers):
    return replace(MODEL, draft=replace(MODEL.draft, **numbers))


CHANGES = {bool: (lambda v: not v,),
           int: (lambda v: v//2, lambda v: v-1, lambda v: v+1, lambda v: 2*v), float: (lambda v: v/2, lambda v: 2*v),
           str: (lambda v: 'another',), tuple: (lambda v: v[:-1], lambda v: v+v[-1:])}
# Fields that do not change alone: a model or a layout with all that another value implies.
TOGETHER = {
    'ranks': replace(LAYOUT, ranks=4, stages=4, expert_shards=4, parts=8),
    'model.layers': replace(MODEL, layers=MODEL.layers+MODEL.layers[-2:]),
    'model.layers.ngram': ngrams(2, 15),
    'model.layers.mixer.lookup.source': lookups(sources=(2, 8, 20), selectors=(2, 8, 20, 24, 28, 32, 36)),
    'model.layers.mixer.lookup.selector': lookups(selectors=(2, 8, 14, 20, 22, 30, 37)),
    'model.layers.mixer.lookup.ratio': everywhere('mixer.lookup', ratio=1),
    'model.layers.mixer.lookup.candidates.layer': lookups((*MODEL.sources, 26), (*MODEL.sources, 26, 30, 34, 38), 26),
    'model.draft.layers.mixer.lookup': draft(layers=tuple(
        replace(l, mixer=replace(l.mixer, lookup=MODEL.layers[39].mixer.lookup)) for l in MODEL.draft.layers)),
    'model.draft.layers.ngram': draft(layers=tuple(replace(l, ngram=MODEL.layers[1].ngram) for l in MODEL.draft.layers)),
    'model.draft.taps': draft(taps=(20, 30, 39)),
    'model.vision.ratio': replace(MODEL, vision=replace(MODEL.vision, ratio=4)),
    'model.vision.side': replace(MODEL, vision=replace(MODEL.vision, side=1540)),
    'model.vision.whole': replace(MODEL, vision=replace(MODEL.vision, window=32, whole=(3,))),
    'model.vision.projection': replace(MODEL, vision=replace(MODEL.vision, projection=((4096, 'gelu'), (5120, None)))),
    'model.vision.final_eps': replace(MODEL, vision=replace(MODEL.vision, final_eps=1e-5)),
    'model.vision.marks': replace(MODEL, vision=replace(MODEL.vision, marks=(None,)*3)),
    'model.softcap': replace(MODEL, softcap=SoftCap(.2, 20.)),
}


def others():
    """{field: layouts with another value there}: in all layers alike, and in the last of them alone."""
    ways, table = defaultdict(list), {}
    for way, value, optional in places(LAYOUT):
        ways['.'.join(k for k in way if isinstance(k, str))].append((way, value, optional))
    for field, found in ways.items():
        last, value, optional = found[-1]
        if field.startswith('model.layers.mixer.'):         # the draft model attends like the target
            found = found + ways.get(field.replace('model.', 'model.draft.', 1), [])
        other = [TOGETHER[field]] if field in TOGETHER else []
        changes = CHANGES.get(type(value), ()) + ((lambda v: None),)*(optional and value is not None)
        for change, where in product(changes, ([way for way, *_ in found], [last])):
            with suppress(ValueError):                      # the description itself refuses it
                other.append(reduce(lambda y, way: put(y, way, change), where, LAYOUT))
        if other or not is_dataclass(value):                # a part has fields of its own
            table[field] = [y for y in (y if isinstance(y, Layout) else replace(LAYOUT, model=y) for y in other) if y != LAYOUT]
    return table


ANGLES = 'executor.controls() sends the angles that reference_attention.frequencies() makes of it'
# Fields that no limit holds, and why the programs are right with any value that a description can have.
FREE = {
    'ranks': 'one has the layers and the experts of both, and expert_fold.py adds the results in the same order',
    'cards': 'a hub without a leaf computes its parts too (parallel.py), one after the other, and the shared expert',
    'stages': 'layout.layer_rank() and first_shard() give the hosts, or the shards of the only one, equal parts of the layers',
    'model.name': 'chat_format.py, which refuses a model without a conversation format, and texts of errors',
    'model.bos': 'the conversation format puts it before a prompt (formats/)',
    'model.eos': 'only the host ends a text (lookup.py, batch_sched.py, server.py), the sampler of the cards knows no token',
    'model.pad': 'nobody reads it, rows are never padded with tokens',
    'model.layers.mixer.rope.theta': ANGLES,
    'model.layers.mixer.rope.factor': ANGLES,
    'model.layers.mixer.rope.original_context': ANGLES,
    'model.layers.mixer.rope.beta_fast': ANGLES,
    'model.layers.mixer.rope.beta_slow': ANGLES,
    'model.layers.mixer.lookup.rope.theta': ANGLES,
    'model.layers.mixer.lookup.rope.factor': ANGLES,
    'model.layers.mixer.lookup.rope.original_context': ANGLES,
    'model.layers.mixer.lookup.rope.beta_fast': ANGLES,
    'model.layers.mixer.lookup.rope.beta_slow': ANGLES,
    'model.layers.mixer.lookup': 'kv_plan.plan() makes a program without records for a layer without lookup, as for 0 and 1',
    'model.layers.mixer.lookup.source': 'kv_plan.plan() asks which layer writes, index._prefix() binds the buffers of that layer',
    'model.layers.mixer.lookup.selector': 'kv_plan.plan() asks which layer ranks, index._prefix() has the others reuse the result',
    'model.layers.mixer.lookup.ratio': '1 and 2 are both in V4.1: kv_plan.plan() chooses the compressor and the length of the prefix',
    'model.layers.mixer.lookup.candidates.layer': 'index._index() and index_quarters.full() nominate after the ranking of all records',
    'model.layers.ngram': 'executor.begin_layer() asks for the two layers',
    'model.layers.ngram.pad': 'engram.py hashes on the host',
    'model.layers.ngram.tokens': 'ngram.load() refuses a hash with another number, and engram.py hashes on the host',
    'model.layers.ngram.table': 'ngram.load() refuses a hash with another number, and the host reads the rows',
    'model.draft.taps': 'executor.begin_layer() asks for them, and each has a buffer of its own (draft_features.py)',
    'model.draft.noise_token': 'draft.py sends the embedding of this token with the one of the last token',
    'model.vision': 'no program of the text model depends on it: images.py makes rows of embeddings of an image',
    **dict.fromkeys(('model.vision.'+f for f in ('patch', 'merge', 'scaling', 'tokens', 'pixels', 'side', 'ratio', 'token')),
                    'images.py plans the grid of an image and its tokens on the host'),
    'model.vision.corners': 'only a table of positions has them',
    **dict.fromkeys(('model.vision.'+f for f in ('layers', 'dim', 'heads', 'inner', 'theta')),
                    'vision.py builds the encoder from the description'),
}


class VersionTest(unittest.TestCase):
    def test_a_kernel_is_new_if_it_or_a_file_that_it_includes_is(self):
        """TT-Metal does not look into the files of a kernel that it has compiled before. And a kernel that is not new is not compiled again."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = {'a.cpp': '#include <cstdint>\n#include "api/dataflow.h"\n  # include "b.hpp"   // text\n', 'b.hpp': '#include "c.cpp"\n#include "a.cpp"\n',
                 'c.cpp': 'int c;\n', 'other.hpp': 'int other;\n'}
        self.enterContext(patch.object(kernel_files, 'KERNELS', folder))
        self.addCleanup(kernel_files.version.cache_clear)

        def version(changed=None):
            for name, text in files.items():
                (folder/name).write_text(text+'// new\n'*(name == changed))
            kernel_files.version.cache_clear()
            return kernel_files.version('a.cpp')
        old = version()
        self.assertRegex(old, '^0x[0-9a-f]{8}$')
        self.assertEqual({name: version(name) != old for name in files}, {'a.cpp': True, 'b.hpp': True, 'c.cpp': True, 'other.hpp': False})


class LimitTest(unittest.TestCase):
    def test_v41_is_supported(self):
        kernels.check(MODEL, LAYOUT, PRECISION)

    def test_every_field_has_a_limit_or_a_reason(self):
        """A new field fails here until somebody has looked where the kernels, and the modules that build their programs, use it."""
        table = others()
        for field, layouts in table.items():
            works = [y for y in layouts if all(kernels._holds(limit, y.model, y) for limit in kernels.LIMITS)]
            with self.subTest(field):
                self.assertTrue(layouts, 'put a model with another value into TOGETHER')
                self.assertFalse(works and field not in FREE, 'no limit refuses another value, and FREE does not say why it works')
                self.assertFalse(field in FREE and not works, 'the limits refuse every other value')
        self.assertLessEqual(FREE.keys(), table.keys())

    def test_all_reasons_at_once(self):
        """Numbers of other models."""
        other = replace(MODEL, hidden=3072, vocab=151936, norm_eps=1e-6, layers=tuple(replace(
            l, residual=replace(l.residual, streams=2), ffn=replace(l.ffn, experts=256, top_k=8, inner=1024, score='softmax'))
            for l in MODEL.layers))
        with self.assertRaises(ValueError) as e:
            kernels.check(other, replace(LAYOUT, model=other), PRECISION)
        for reason in ('rows of 5,120 numbers', 'four residual streams', '384 experts, six of them for a token', 'the root of softplus',
                       '2,304 numbers inside', '129,280 tokens', 'token IDs of 17 bits', 'every norm adds 1e-20'):
            self.assertIn(reason, str(e.exception))

    def test_an_order_of_layers_that_a_step_cannot_run(self):
        ranks, later = 'the layer that writes records ranks all of them', (20, 24, 28, 32, 36)
        second = lookups((*MODEL.sources, 28), (*MODEL.sources, 28, 32, 36), 28)
        for reason, other in (
                (ranks, lookups(selectors=(2, 8, *later))),                         # 14 writes and does not rank
                (ranks, lookups(nominator=28)),                                     # 24 ranks all records of 20
                (ranks, lookups(nominator=24)),                                     # and nominates some
                (ranks, lookups((2, 8, 14), (2, 8, 14, *later), 14, ratio=1)),      # 14 is on the other host
                ('one layer nominates', lookups(nominator=99)),
                ('one layer nominates', replace(MODEL, layers=MODEL.layers[:28]+second.layers[28:])),
                ('two n-gram layers', ngrams(1, 10)),
                ('two n-gram layers', ngrams(1, 25)),
                ('two n-gram layers', ngrams(1)),
                ('three layers on the host of the head', draft(taps=(38, 39))),
                ('three layers on the host of the head', draft(taps=(19, 38, 39)))):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                kernels.check(other, replace(LAYOUT, model=other), PRECISION)

    def test_no_limit_without_a_use(self):
        layouts = [y for changed in others().values() for y in changed]
        for limit in kernels.LIMITS:
            with self.subTest(limit.text):
                self.assertFalse(all(kernels._holds(limit, y.model, y) for y in layouts))

    def test_the_places_in_the_reasons_exist(self):
        def text(module):
            path = KERNEL_FILES.parent
            return next(p for p in (path, path/'v41', path/'spec') if (p/f'{module}.py').is_file()).joinpath(f'{module}.py').read_text()
        for field, why in FREE.items():
            with self.subTest(field):
                for module, function in re.findall(r'(\w+)\.(\w+)\(\)', why):
                    self.assertIn(f'def {function}(', text(module))
                for module in re.findall(r'(\w+)\.py', why):
                    self.assertTrue(text(module))

    def test_the_files_exist(self):
        for limit in kernels.LIMITS:
            for name in limit.kernels.split():
                self.assertTrue(any((p/name).is_file() for p in (KERNEL_FILES, KERNEL_FILES.parent, KERNEL_FILES.parent/'v41')), name)


class PrefillLimitTest(unittest.TestCase):
    """The chunked prefill has more numbers compiled in than the other kernels."""

    def reasons(self, model, layout=LAYOUT):
        """What the prefill alone has against a model."""
        layout = replace(layout, model=model)
        with patch.object(kernels, 'LIMITS', ()):
            kernels.check(model, layout, PRECISION)
            with self.assertRaises(ValueError) as e:
                kernels.check(model, layout, PRECISION, prefill=True)
        return [line.split(': ', 1)[1] for line in str(e.exception).splitlines()[1:]]

    def test_v41_is_supported(self):
        kernels.check(MODEL, LAYOUT, PRECISION, prefill=True)

    def test_the_files_exist(self):
        for limit in kernels.PREFILL_LIMITS:
            for name in limit.kernels.split():
                self.assertTrue(any((p/name).is_file() for p in ((KERNEL_FILES.parent, KERNEL_FILES.parent/'v41') if name.endswith('.py') else (KERNEL_FILES,))), name)

    def test_every_limit_alone(self):
        """Each of these models breaks one limit, and no limit is left out."""
        def nominator(layer, layers=range(24, 40)):
            return everywhere('mixer.lookup.candidates', layers, layer=layer)
        short, wide = (replace(MODEL.attention.rope, dims=dims) for dims in (32, 128))
        broken = set()
        for reason, model, *layout in (
                ('two hosts with two cards', everywhere('mixer', heads=128), replace(LAYOUT, cards=4, parts=8)),
                ('with even IDs', MODEL, replace(LAYOUT, expert_shards=4)),
                ('rows of 5,120 numbers', replace(MODEL, hidden=4096)),
                ('four residual streams', everywhere('residual', streams=2)),
                ('20 rounds', everywhere('residual', iterations=10)),
                ('with 1e-6', everywhere('residual', eps=1e-5)),
                ('every norm', replace(MODEL, norm_eps=1e-6)),
                ('16 heads', everywhere('mixer', heads=32)),
                ('heads of 512 numbers', everywhere('mixer', head_dim=128)),
                ('a key and value of 512 numbers', everywhere('mixer', kv_dim=1024)),
                ('1,280 numbers', everywhere('mixer', q_rank=1536)),
                ('1,024 numbers each', everywhere('mixer', out_rank=512)),
                ('eight groups', everywhere('mixer', out_groups=4, out_rank=2048)),
                ('the last 64 numbers', everywhere('mixer', rope=wide)),
                ('the last 64 numbers', everywhere('mixer.lookup', rope=short)),
                ('a window of 128 positions', everywhere('mixer', window=256)),
                ('512 records', everywhere('mixer.lookup', keep=1024)),
                ('1,048,576 positions', replace(MODEL, context=1 << 18)),
                ('each position or for two', everywhere('mixer.lookup', range(2, 20), ratio=4)),
                ('an index of 32 heads', everywhere('mixer.lookup', heads=16)),
                ('with 128 numbers', everywhere('mixer.lookup', dim=64)),
                ('2,048 blocks', everywhere('mixer.lookup.candidates', blocks=1024)),
                ('blocks of eight records', everywhere('mixer.lookup.candidates', block=16)),
                ('one layer nominates', nominator(24, range(36, 40))),
                ('the host that ranks records', everywhere('mixer.lookup', range(24, 28), source=14, ratio=2, candidates=None)),
                ('the layers that rank', everywhere('mixer.lookup', (30, 31), selector=30)),
                ('384 experts', everywhere('ffn', experts=256)),
                ('six experts', everywhere('ffn', top_k=8)),
                ('experts with 2,304 numbers', everywhere('ffn', inner=1024)),
                ('a shared expert', everywhere('ffn', shared_inner=4608)),
                ('clamps at 10', everywhere('ffn', clamp=7.)),
                ('n-gram rows of 6,144 numbers', everywhere('ngram', heads=4)),
                ('up to four tokens', everywhere('ngram', order=3, heads=12)),
                ('rows of 256 numbers', everywhere('ngram', heads=16, dim=128)),
                ('on the host without the draft model', ngrams(1, 24, model=nominator(36))),
                ('before the layer that nominates', nominator(8)),
                ('the last layer reads records', everywhere('mixer', (MODEL.depth-1,), lookup=None)),
                ('129,280 tokens', replace(MODEL, vocab=151936)),
                ('three taps', draft(taps=(38, 39))),
                ('in the last layer', draft(taps=(36, 37, 38))),
                ('a draft model', replace(MODEL, draft=None))):
            with self.subTest(reason=reason):
                found = self.reasons(model, *layout)
                self.assertEqual(len(found), 1, found)
                self.assertIn(reason, found[0])
                broken.update(found)
        self.assertEqual(broken, {limit.text for limit in kernels.PREFILL_LIMITS})

    def test_missing_parts_are_reasons_too(self):
        def without(part):
            return replace(MODEL, layers=tuple(replace(l, **{part: None}) for l in MODEL.layers))
        for model, *parts in (
                (everywhere('mixer', lookup=None), 'an index', 'one layer nominates', 'the last layer reads records'),
                (without('residual'), 'four residual streams', '20 rounds'),
                (without('ffn'), '384 experts', 'six experts', 'experts with', 'a shared expert', 'SwiGLU'),
                (without('ngram'), 'n-gram rows')):
            with self.subTest(parts=parts):
                found = self.reasons(model)
                self.assertEqual(len(found), len(parts), found)
                for part, reason in zip(parts, found):
                    self.assertIn(part, reason)

    def test_the_reasons_of_both_lists_come_together(self):
        model = everywhere('mixer', heads=32)
        with self.assertRaises(ValueError) as e:
            kernels.check(model, replace(LAYOUT, model=model), PRECISION, prefill=True)
        self.assertEqual(str(e.exception).count('a part has 16 heads'), 2)

    def test_the_layers_with_measured_traces(self):
        self.assertEqual(set(LOOKUP_MIB), set(MODEL.selectors))


if __name__ == '__main__':
    unittest.main()
