import csv
import io
import unittest

import numpy as np

from margin_rank import scores as reference
from shrink_rank import RHOS, calibrate, context, estimates, report, scores, selectors


class ShrinkTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(50500)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((6, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.other = self.x.copy()
        self.other[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.other], strict=True)}

    def test_counts_and_empty_fallback(self):
        code = np.zeros((1, 28), dtype=int)
        idx = context(code)[0, 1]
        for pooled, bands in self.training.values():
            pooled[1][idx] = [30, 60, 0]
            for i, n in enumerate([0, 4, 8, 16]):
                bands[i, idx] = [n, -n, n]
        both, costs = estimates(code, self.training)
        pos = [1, 5, 9, 13]
        np.testing.assert_array_equal(both[0, pos], [False, False, True, True])
        np.testing.assert_allclose(costs['shrink8'][0, pos], [2, 1, .5, 0])
        np.testing.assert_allclose(costs['supported'][0, pos], [2, 2, .5, 0])
        np.testing.assert_allclose(costs['current'][0, pos], [2, 2, -1, -1])

    def test_budget_and_eligibility(self):
        code = self.x[..., 0].astype(int)
        pool = code == 1
        rules, k = selectors(code, pool, self.training)
        for w in rules.values():
            np.testing.assert_allclose(w.sum(-1), k)
            self.assertTrue(((w >= 0) & (w <= pool)).all())

    def test_previous_methods_and_retention(self):
        a = scores(self.x, self.levels, self.training)
        b = reference(self.x, self.levels, self.training)
        for key, old in [('current', 'mean'), ('local', 'local'), ('random', 'random')]:
            cols = [0, 1, 2, 4, 6, -1]
            np.testing.assert_allclose(a[key][..., cols], b[old][..., cols], atol=1e-14)
        for key in a:
            np.testing.assert_allclose(a[key][..., 5], a[key][..., 4]-a['current'][..., 4],
                                       atol=1e-14)

    def test_no_proposals(self):
        y = scores(self.x, np.ones(4), self.training)
        for values in y.values():
            np.testing.assert_array_equal(values, 0.)

    def test_paired_standard_error(self):
        out = io.StringIO()
        report(out, [self.x, self.other, self.x], self.levels, self.training)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['rho']=='endpoints' and r['before']=='all' and r['method']=='shrink8')
        a, b = [scores(x, self.levels, self.training)['shrink8'] for x in (self.x, self.other)]
        np.testing.assert_array_equal(a[..., :4], b[..., :4])
        expected = ((a+b)/2)[:, -1, 5]
        self.assertAlmostEqual(float(row['vs_current_se']), expected.std(ddof=1)/np.sqrt(len(a)))

    def test_hypothetical_endpoints_and_baseline(self):
        a, b, y = [scores(x, self.levels, self.training, hypothetical=True)
                   for x in (self.x, self.other, (self.x+self.other)/2)]
        from margin_rank import changes
        _, delta, _ = changes(self.x, self.levels, all_records=True)
        expected = -delta.sum(-1).reshape(len(delta), -1, 2, 8).mean((2, 3))
        for key in y:
            np.testing.assert_allclose(y[key], (a[key]+b[key])/2, atol=1e-14)
            np.testing.assert_allclose(a[key][:, :-1, -1]-a[key][:, :-1, 4],
                                       .1*expected, atol=1e-14)
