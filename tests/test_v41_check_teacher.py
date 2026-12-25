"""Real Executor cursors and control frames, host-only graph readbacks."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.v41.check_teacher import dump, main, read_inputs
from rapidtt.v41.greedy import VOCAB
from rapidtt.v41.kv_plan import LONG_CONTEXT
from tests.test_lookup import engine
from tools.quality import measure


class TeacherTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'inputs.jsonl'

    def test_causal_groups_match_serial_steps_and_reset(self):
        ids = [0, 23, 1, 19, 12, 5, 33, 10, 8, 4, 9]
        self.path.write_text(json.dumps({'ids': [ids], 'tokens': 1}) + '\n{"ids":[[5]]}\n')
        jobs = read_inputs(self.path, LONG_CONTEXT)
        e = engine(micro=8, positions=LONG_CONTEXT)
        dump(e, 0, ids, 1, self.root / 'serial')
        self.assertEqual(e.plans.positions, [[i] for i in range(len(ids))])
        serial = e.plans.histories.copy()
        e.plans.positions.clear()
        e.plans.histories.clear()
        first = dump(e, 0, jobs[0], 32, self.root)
        dump(e, 1, jobs[1], 32, self.root)
        self.assertEqual(e.plans.positions, [list(range(8)), [8, 9, 10], [0]])
        self.assertEqual(sum(e.plans.histories, []), sum(serial, []) + [[5]])
        self.assertTrue(all(e.plans.full))
        self.assertFalse(e.slots)
        self.assertEqual((first['count'], first['first_id'], first['last_id']), (11, 0, 9))
        self.assertEqual((first['first_prediction'], first['last_prediction']), (1, 10))
        self.assertEqual((self.root / '0.ids').read_text().strip(), ','.join(map(str, ids)))
        self.assertEqual((self.root / '1.ids').read_text().strip(), '5')
        target = Path(first['logits']), Path(first['ids'])
        baseline = tuple(self.root / 'serial' / path.name for path in target)
        report = measure(target, baseline=baseline)
        self.assertEqual(report['runs']['target'], report['runs']['baseline'])
        self.assertEqual(report['rows'], len(ids))

    def test_the_rows_of_a_step_and_the_engine_that_serves(self):
        ids = list(range(33))
        self.path.write_text(json.dumps({'ids': [ids]}))
        argv = ['teacher', '--rank', '1', '--inputs', str(self.path), '--out', str(self.root)]
        # The engine has the rows of the one that serves, whatever the steps of this check are.
        for extra, width in (([], 8), (['--chunk', '1'], 1), (['--chunk', '5'], 5)):
            model = engine(micro=8, positions=LONG_CONTEXT)
            model.link.hello = Mock()
            with (self.subTest(extra=extra), patch('sys.argv', argv + extra), patch('sys.stderr', io.StringIO()) as out,
                  patch('rapidtt.run.engine') as build):
                build.return_value.__enter__.return_value = model
                main()
                (options,), _ = build.call_args
                self.assertEqual((options.rank, options.graph, options.ids_only, options.dspark), (1, True, False, False))
                self.assertEqual(json.loads(out.getvalue())['group_width'], width)
                self.assertEqual(model.plans.positions, [ids[i:i+width] for i in range(0, len(ids), width)])
        with patch('sys.argv', argv + ['--chunk', '9']), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            main()

    def test_rank_zero_does_not_write(self):
        e = engine(rank=0)
        self.assertIsNone(dump(e, 0, [0, 1, 2], 2, self.root / 'peer'))
        self.assertEqual(e.plans.positions, [[0, 1], [2]])
        self.assertEqual(e.plans.full, [True, True])
        self.assertFalse((self.root / 'peer').exists())

    def test_reject_bad_inputs(self):
        for item in ({'ids': []}, {'ids': [[]]}, {'ids': [[0], [1]]}, {'ids': [[0, 1, 2]]},
                     {'ids': [[-1]]}, {'ids': [[VOCAB]]}, {'ids': [[True]]}, {'ids': [[2.]]},
                     {'ids': [[0]], 'tokens': 2}, {'prompt': 'text'}, None):
            self.path.write_text(json.dumps(item))
            with self.subTest(item=item), self.assertRaises(ValueError):
                read_inputs(self.path, 2)

    def test_bad_tail_never_publishes_a_partial_dump(self):
        for bad in (None, np.zeros((2, VOCAB), 'f'), np.full((1, VOCAB), np.nan, 'f')):
            e = engine()
            execute = e.plans.execute

            def corrupt(model, full):
                result = execute(model, full)
                return bad if model.input_rows else result

            e.plans.execute = corrupt
            with self.assertRaises(FloatingPointError):
                dump(e, 0, [9, 2, 4], 2, self.root)
            self.assertFalse(e.slots)
            self.assertFalse(list(self.root.iterdir()))
