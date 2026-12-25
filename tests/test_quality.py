import hashlib
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.quality import measure


class QualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = self.root / 'strata.ids'
        self.ids.write_text('0,129279\n')
        self.raw = self.root / 'strata.f32'
        self.ref = np.zeros((2, 129280), '<f4')
        self.ref[:, 0] = 1
        self.ref.tofile(self.raw)
        self.npy = self.root / 'rapid.npy'
        np.save(self.npy, self.ref)
        self.tt = self.npy, self.ids
        self.external = self.raw, self.ids

    def test_three_runs(self):
        # Move the peak outside the reference top 100, onto the next input ID.
        target = self.ref.copy()
        target[0, [0, -1]] = [0, 1]
        np.save(self.npy, target)
        base = self.root / 'base.raw'
        target.tofile(base)
        ids = self.root / 'tt.npy'
        np.save(ids, [0, 129279])
        report = measure((self.npy, ids), (base, ids), self.external)
        self.assertEqual((report['rows'], report['nll_tokens']), (2, 1))
        runs = report['runs']
        self.assertEqual(runs['target'], runs['baseline'])
        self.assertEqual(runs['external']['logits_sha256'], hashlib.sha256(self.raw.read_bytes()).hexdigest())
        self.assertAlmostEqual(runs['target']['nll'], math.log(129279 + math.e) - 1)
        self.assertAlmostEqual(runs['external']['ppl'], 129279 + math.e)
        self.assertEqual(report['target_vs']['baseline']['greedy_matches'], 2)
        diff = report['target_vs']['external']
        self.assertEqual(diff['greedy_agreement'], .5)
        self.assertAlmostEqual(diff['top5_recall'], .9)
        self.assertAlmostEqual(diff['top100_recall'], .995)
        # Row 0 is uniform for target on the reference support. Row 1 is identical.
        z = 63 + math.e
        self.assertAlmostEqual(diff['kl_ref_top64'], (math.e/z + math.log(64/z)) / 2)
        self.assertAlmostEqual(diff['min_pcc'], -1/129279)
        self.assertAlmostEqual(diff['max_relative_l2'], math.sqrt(2))

    def test_ties_stable_loss_and_last_label(self):
        self.ref[:, 1] = 1
        self.ref.tofile(self.raw)
        np.save(self.npy, np.load(self.npy) + 10000)
        report = measure(self.tt, external=self.external, last_id=0)
        self.assertEqual(report['nll_tokens'], 2)
        self.assertEqual(report['target_vs']['external']['greedy_matches'], 2)
        self.assertAlmostEqual(report['runs']['target']['nll'], math.log(129279 + math.e) - .5)
        self.assertAlmostEqual(report['runs']['external']['nll'], math.log(129278 + 2*math.e) - .5)

    def test_rapidtt_session_requires_each_forced_prefix(self):
        out = self.root / 'session'
        out.mkdir()
        requests = self.root / 'requests.jsonl'
        for i in range(2):
            np.save(out / f'{i}-0.npy', self.ref[i:i+1])
        first = '{"ids":[[0]],"tokens":1}\n'
        requests.write_text(first + '{"ids":[[0,129279]],"tokens":1}\n')
        report = measure((out, requests), external=self.external)
        self.assertEqual(report['runs']['target'], report['runs']['external'])
        np.save(out / '1-1.npy', self.ref[:1])
        with self.assertRaisesRegex(ValueError, 'single-step'):
            measure((out, requests), external=self.external)
        requests.write_text(first + '{"ids":[[5,129279]],"tokens":1}\n')
        with self.assertRaisesRegex(ValueError, 'forced prefix'):
            measure((out, requests), external=self.external)

    def test_input_ids_are_not_inferred_from_file_lengths(self):
        path = self.root / 'tt.ids'
        for text in ('129279,0', '0,42', '0', '', '0,-1', '0,129280', '0,true', '0,1.0', '[0,1]'):
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                measure(self.tt, baseline=(self.raw, path))
        with self.assertRaises(ValueError):
            measure(self.tt, external=self.external, last_id=-1)

    def test_wrong_shapes_and_formats(self):
        for bad in (self.ref.T.copy(), self.ref.ravel(), self.ref.astype('f8'), self.ref[:, :-1],
                    self.ref[:1], np.asfortranarray(self.ref)):
            np.save(self.npy, bad)
            with self.assertRaises(ValueError):
                measure(self.tt, external=self.external)
        np.save(self.npy, self.ref)
        for delta in (-1, 1, 129280*4):
            with self.raw.open('r+b') as f:
                f.truncate(self.ref.nbytes + delta)
            with self.assertRaises(ValueError):
                measure(self.tt, external=self.external)

    def test_unscored_last_row_is_validated(self):
        for invalid in (np.nan, np.inf, -np.inf):
            self.ref[-1, -1] = invalid
            self.ref.tofile(self.raw)
            with self.assertRaisesRegex(ValueError, 'nonfinite row 1'):
                measure(self.tt, external=self.external)
