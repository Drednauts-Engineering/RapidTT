"""--save-routes: the experts of every row that a rank fed, with synthetic graph buffers."""
from functools import partial
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rapidtt.link import HELLO
from rapidtt.placement import load_calibration
from rapidtt.run import main
from rapidtt.spec import MODEL
from rapidtt.v41.card_weights import Resident
from rapidtt.v41.executor import Group, Step
from tests.test_run_prompts import PromptPlans


class RouteBuffer:
    def __init__(self, ids):
        self.data = np.zeros((len(ids), 32), np.uint32)
        self.data[:, :6] = ids

    def cpu(self):
        return self

    def to_numpy(self):
        return self.data


def group(rows, rank=0):
    g = Group.__new__(Group)
    g.g = SimpleNamespace(rank=rank, batch=len(rows), tt=Mock(), device=None)    # tt: the event behind the read of the IDs
    g.edges = SimpleNamespace(direct=None)
    g.routes = [RouteBuffer(ids) for ids in rows.swapaxes(0, 1)]
    return g


def resident(rank=0):
    dev = Resident.__new__(Resident)
    dev.on_card = {(layer, eid) for layer in range(40) for eid in range(rank, 384, 2)}
    dev.ram, dev.recorded, dev.chunked, dev.boards = {}, [], False, []
    return dev


def routes(tokens):
    return (np.asarray(tokens)[:, None, None] + np.arange(40)[:, None] + [383, 1, 2, 4, 5, 6]) % 384


class RoutePlans(PromptPlans):
    def execute(self, engine, full):
        tokens = np.array([h[-1] for h in self.histories[-1]], '<i4')
        values = tokens + 1 if self.predict else np.zeros_like(tokens)
        g = group(routes(tokens), engine.link.rank)
        g.ids = Mock()
        g.ids.cpu.return_value.to_numpy.return_value = values[:, None]
        engine.link.predictions = values.tobytes()+bytes(36)      # with the signature and `again`
        step = SimpleNamespace(groups=[g], batch=len(tokens), predict=self.predict, hold=[], early=None, entry=None, commands=Mock(), signature=bytes(32),
                               drafts=False)     # there is no draft model, so the IDs go at once
        step.commands.submit.return_value = len(self.positions) == 1
        step.message = partial(Step.message, step)
        return Step.execute(step, engine, full)


class SaveRoutesTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'global.npz'

    def session(self, rank, requests, limit=None):
        argv = ['rapidtt', '--rank', str(rank), '--graph', '--session', '--save-routes', str(self.path)]
        source = io.BytesIO(''.join(json.dumps(item)+'\n' for item in requests).encode())
        link = Mock(rank=rank, step=0, sent=0, received=0, source=source)
        link.recv.side_effect = lambda kind, *_: link.send.call_args.args[-1] if kind == HELLO else link.predictions
        dev = resident(rank)
        dev.budgets, dev.bank, dev.pin_bytes, dev.used, dev.load_seconds = (), {}, 0, 0, 0
        dev.stats, dev.close = Mock(), Mock()
        if limit is not None:
            dev.ROUTE_LIMIT = limit
        embedding = np.zeros(MODEL.vocab*MODEL.hidden, '<u2')
        self.plans = RoutePlans()
        self.plans.close = Mock()
        with (patch('sys.argv', argv), patch('sys.stderr', io.StringIO()), patch('sys.stdout', io.StringIO()),
              patch('rapidtt.v41.release_weights.Store', return_value=Mock(read=lambda name: embedding)), patch('rapidtt.v41.executor._warm_embed_mmap'),
              patch('rapidtt.v41.fabric.Fabric.stdio', return_value=link),
              patch('rapidtt.v41.card_weights.Resident', return_value=dev), patch('rapidtt.v41.expert_loading.preload'),
              patch('rapidtt.v41.weight_shares.distribute'), patch('rapidtt.v41.executor.coverage'), patch('rapidtt.v41.executor.Edges'),
              patch('rapidtt.v41.executor.Graph'),
              patch('rapidtt.v41.expert_store.attach'), patch('rapidtt.v41.l1_gammas.install'),
              patch('rapidtt.v41.engram.Engram', return_value=None), patch('rapidtt.v41.executor.Executor.stats'),
              patch('rapidtt.v41.executor.PlanCache', return_value=self.plans)):
            main()
        return dev

    def test_the_head_records_every_input_row(self):
        prompt = [0]+list(range(2, 256))
        jobs = [dict(ids=[prompt], tokens=3), dict(ids=[[0, 9, 9]], tokens=2), dict(ids=[[0]], tokens=4)]
        peer = self.session(0, jobs)
        self.assertFalse(self.path.exists() or peer.recorded)
        self.session(1, jobs)
        # Each prediction adds 1. The final prediction, including EOS=1, is never an input.
        expected = routes(prompt + [256, 257] + [0, 9, 9, 10] + [0])
        counts, saved = load_calibration(self.path)
        self.assertEqual(saved.dtype, np.uint16)
        np.testing.assert_array_equal(saved, expected)
        np.testing.assert_array_equal(counts, [np.bincount(expected[:, layer].ravel(), minlength=384) for layer in range(40)])

    def test_session_bound_uses_prior_actual_rows_and_next_request_maximum_on_both_ranks(self):
        jobs = [dict(ids=[[0]], tokens=5), dict(ids=[[0, 7, 9]], tokens=2), dict(ids=[[0]], tokens=1)]
        for rank in (0, 1):
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, 'exceeds 5 input rows'):
                self.session(rank, jobs, limit=5)
            self.assertEqual(self.plans.positions, [[0], [0, 1, 2], [3]])
            self.assertFalse(self.path.exists())

    def test_reject_multiple_sequences_empty_session_and_overwrite(self):
        with self.assertRaisesRegex(ValueError, 'one sequence'):
            self.session(1, [dict(ids=[[0], [2]])])
        with self.assertRaisesRegex(ValueError, 'recorded 0 rows of 0'):
            self.session(1, [])
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b'prior')
        with self.assertRaises(FileExistsError):
            self.session(1, [dict(ids=[[0]])])
        self.assertEqual(self.path.read_bytes(), b'prior')

    def test_a_step_with_a_failure_records_nothing(self):
        dev, bad = resident(1), group(routes([5]), 1)
        bad.routes[-1].data[0, 12] = 1
        with self.assertRaises(FloatingPointError):
            bad.inspect(dev, True)
        self.assertFalse(dev.recorded)
        group(routes([5]), 1).inspect(dev, False)
        self.assertFalse(dev.recorded)

    def test_invalid_or_incomplete_rows_cannot_be_exported(self):
        dev, bad = resident(1), routes([5])
        bad[0, -1, 1] = bad[0, -1, 0]
        group(bad, 1).inspect(dev, True)
        for expected, text in ((1, 'distinct expert IDs'), (2, 'recorded 1 rows of 2')):
            with self.assertRaisesRegex(ValueError, text):
                dev.save_routes(self.path, expected)
        self.assertFalse(self.path.exists())

    def test_incompatible_options_are_rejected_before_startup(self):
        options = [[], ['--graph', '--lookahead', '1'], ['--graph', '--hint', '7'], ['--graph', '--dspark']]
        for extra, name in [(opts, 'out.npz') for opts in options]+[(['--graph'], 'out.npy')]:
            argv = ['rapidtt', '--rank=1', '--save-routes', name]+extra
            with (self.subTest(argv=argv), patch('sys.argv', argv), patch('sys.stderr', io.StringIO()),
                  patch('rapidtt.v41.fabric.Fabric.stdio', side_effect=AssertionError),
                  patch('rapidtt.v41.release_weights.Store', side_effect=AssertionError), self.assertRaises(SystemExit) as exc):
                main()
            self.assertEqual(exc.exception.code, 2)
