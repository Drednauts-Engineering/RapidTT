"""teacher_reference.py: a reference of logits on the disk and the distance from it, through check_teacher.dump on an engine without cards. The
metrics of a row against their formulas in FP64."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from rapidtt.v41 import teacher_reference as R
from rapidtt.v41.check_teacher import dump
from rapidtt.v41.kv_plan import LONG_CONTEXT
from tests.test_lookup import engine


def metrics(t, c, nxt):
    """The metrics of one row: logits of the reference t and of a candidate c, and the next ID or None."""
    tp, cp = R.logp(t), R.logp(c)
    sup = R.top64(t)
    p64 = tp[sup] - math.log(np.exp(tp[sup]).sum())
    q64 = cp[sup] - math.log(np.exp(cp[sup]).sum())
    return dict(nll=-cp[nxt] if nxt is not None else np.nan, top1=float(np.argmax(c) == np.argmax(t)),
                kl64=max(0., float((np.exp(p64) * (p64 - q64)).sum())),
                klfull=max(0., float((np.exp(tp) * (tp - cp)).sum())))


class TeacherRefTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_metrics(self):
        rng = np.random.default_rng(3)
        rows, ids = 6, [int(i) for i in rng.integers(0, R.VOCAB, 7)][:6]
        t = (rng.standard_normal((rows, R.VOCAB)) * 3).astype(np.float32)
        t[np.arange(rows), rng.integers(0, R.VOCAB, rows)] += 25            # a confident top token
        c = (t + rng.standard_normal(t.shape).astype(np.float32) * 0.3).astype(np.float32)
        d = R.RefDump(self.root / 'ref', 0, ids)
        d.add(t[:4], 0)
        d.add(t[4:], 4)
        rec = d.close()
        s = R.RefScreen(self.root / 'ref', 0, ids)
        s.add(c[:3], 0)
        s.add(c[3:], 3)
        got = {k[7:]: R.decode(v) for k, v in s.close().items()}
        nll_ref = R.decode(rec['ref_nll'])
        for i in range(rows):
            want = metrics(t[i], c[i], ids[i + 1] if i + 1 < rows else None)
            self.assertEqual(got['top1'][i], want['top1'])
            for k in ('nll', 'kl64'):
                if np.isnan(want[k]):
                    self.assertTrue(np.isnan(got[k][i]))
                else:
                    self.assertAlmostEqual(float(got[k][i]), want[k], delta=2e-5 * max(1, abs(want[k])))
            # float16 reference log-softmax: absolute KL error stays far below the screen's resolution
            self.assertLess(abs(float(got['klfull'][i]) - want['klfull']), 2e-3)
            if i + 1 < rows:
                self.assertAlmostEqual(float(nll_ref[i]), -R.logp(t[i])[ids[i + 1]], delta=1e-5)

    def test_rejects_other_rows(self):
        d = R.RefDump(self.root / 'ref', 0, [1, 2])
        d.add(np.zeros((2, R.VOCAB), np.float32), 0)
        d.close()
        with self.assertRaises(ValueError):
            R.RefScreen(self.root / 'ref', 0, [1, 3])

    def test_dump_then_screen_through_check_teacher(self):
        ids = [0, 23, 1, 19, 12, 5, 33, 10, 8, 4, 9]
        ref = self.root / 'ref'
        a = dump(engine(micro=8, positions=LONG_CONTEXT), 0, ids, 8, self.root / 'a', ('dump', ref))
        b = dump(engine(micro=8, positions=LONG_CONTEXT), 0, ids, 8, self.root / 'b', ('screen', ref))
        self.assertEqual(a['count'], len(ids))
        self.assertTrue((ref / '0.lsm16').exists() and not list(ref.glob('*.pending')))
        nll_a, nll_b = R.decode(a['ref_nll']), R.decode(b['screen_nll'])
        np.testing.assert_allclose(nll_b[:-1], nll_a[:-1], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(R.decode(b['screen_top1']), 1)
        self.assertLess(float(R.decode(b['screen_kl64']).max()), 1e-5)
        self.assertLess(float(R.decode(b['screen_klfull']).max()), 2e-3)
