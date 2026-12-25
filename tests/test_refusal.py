"""A model that the kernels cannot compute, or a precision that they cannot read, is refused with every reason, before a part of the
engine is loaded or a card taken."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rapidtt import run
from rapidtt import run
from rapidtt.spec import ACTIVE, kernels, precision
from rapidtt.spec.layout import Layout
from tests import other_model

MODELS = dict(vocabulary=dict(vocab_size=100352), streams=dict(hc_mult=2), experts=dict(num_experts_per_tok=8),
              bare=dict(builder=other_model.bare))
# Every start on the cards, and whether the chunked prefill runs there.
ENTRIES = dict(
    run=(('--graph', '--rank', '0', '--ids', '5'), False),
    check_teacher=(('--rank', '1', '--inputs', 'requests'), False),
    serve_worker=(('--rank', '0', '--kv-pool', '2m', '--batch', '8', '--chunked-prefill', '--dspark'), True),
    paged_answers=(('--rank', '1', '--graph', '--session', '--kv-pool', '2m', '--chunked-prefill', '--dspark'), True))
ENGINE = {'ttnn', 'rapidtt.v41.batch_plans', 'rapidtt.v41.draft', 'rapidtt.v41.kv_plan', 'rapidtt.v41.executor', 'rapidtt.v41.fabric', 'rapidtt.v41.graph', 'rapidtt.v41.reference_model',
          'rapidtt.v41.release_weights', 'rapidtt.v41.card_weights', 'rapidtt.v41.weight_stream', 'rapidtt.v41.parallel', 'rapidtt.v41.prefill'}
# An entry with the real command line and imports, up to the engine.
START = """
import importlib, sys
from rapidtt import run
def engine(args, **options):
    raise SystemExit('the engine starts')
run.engine = engine
sys.exit(importlib.import_module(sys.argv.pop(1)).main())
"""


def module(entry):
    return f'rapidtt.v41.{entry}' if (Path(run.__file__).parent/f'v41/{entry}.py').is_file() else f'rapidtt.{entry}'


def profile(tree):
    return tree/f'config/precision/{ACTIVE["model"]}/{ACTIVE["precision"]}.json'


def reasons(tree, chunked):
    """Why this tree does not start, None if it does."""
    model = other_model.load(tree)
    try:
        kernels.check(model, Layout(model), precision.load(profile(tree), model), chunked)
    except ValueError as exc:
        return str(exc)


class Refusal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.trees = {name: other_model.tree(root/name, **changes) for name, changes in dict(MODELS, v41={}, formats={}).items()}
        path = profile(cls.trees['formats'])                    # V4.1 in formats that only the chunked prefill cannot read
        formats = json.loads(path.read_text())
        formats['value']['attention.output_b'] = 'bfp8'
        path.write_text(json.dumps(formats))
        for tree in cls.trees.values():
            (tree/'requests').write_text('{"ids": [5]}\n')

    def python(self, tree, *args):
        return subprocess.run([sys.executable, '-B', *args], cwd=tree, env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)

    def test_what_is_refused(self):
        for chunked, names in (False, [*MODELS]), (True, [*MODELS, 'formats']):
            self.assertEqual([name for name, tree in self.trees.items() if reasons(tree, chunked)], names)

    def test_every_entry_names_all_reasons_and_loads_nothing_of_the_engine(self):
        for name in *MODELS, 'formats':
            for entry, (flags, chunked) in ENTRIES.items():
                if name == 'formats' and not chunked:
                    continue
                with self.subTest(tree=name, entry=entry):
                    done = self.python(self.trees[name], '-X', 'importtime', '-m', module(entry), *flags)
                    lines = done.stderr.splitlines()
                    imports = {line.split('|')[-1].strip() for line in lines if line.startswith('import time:')}
                    said = '\n'.join(line for line in lines if not line.startswith('import time:'))
                    self.assertIn(reasons(self.trees[name], chunked), said)
                    self.assertEqual(done.returncode, 1)
                    self.assertIn('rapidtt.spec.kernels', imports)
                    self.assertFalse(imports & ENGINE)

    def test_the_others_pass_every_entry(self):
        for name in 'v41', 'formats':
            for entry, (flags, chunked) in ENTRIES.items():
                if name == 'formats' and chunked:
                    continue
                with self.subTest(tree=name, entry=entry):
                    self.assertIn('the engine starts', self.python(self.trees[name], '-c', START, module(entry), *flags).stderr)

    def test_the_reference_on_the_cpu_needs_no_kernels(self):
        model = other_model.load(self.trees['experts'])
        with patch.multiple(run, MODEL=model, LAYOUT=Layout(model)):
            self.assertFalse(run.options(['--ids', '5']).graph)
            with self.assertRaisesRegex(SystemExit, 'there are no kernels'):
                run.options(['--ids', '5', '--graph', '--rank', '0'])


if __name__ == '__main__':
    unittest.main()
