import csv
import io
import unittest

import numpy as np

import position_veto as previous
from correlation_veto import RHOS, blend, calibrate, decisions, report, scores, tables_for


class CorrelationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(49500)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((6, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        other = self.x.copy()
        other[..., 1:3] = rng.random(other[..., 1:3].shape)
        self.training = {r: calibrate(x, self.levels) for r, x in zip(RHOS, [self.x, other])}

    def test_blend_preserves_counts_and_endpoints(self):
        code = self.x[..., 0].astype(int)
        for r in RHOS:
            tables = tables_for(r, self.training)
            np.testing.assert_array_equal(decisions(code, tables['matched']),
                                          decisions(code, self.training[r]))
        low, high = self.training[.93], self.training[.98]
        mid = tables_for(.95, self.training)['matched']
        np.testing.assert_array_equal(mid[1][..., 0], low[1][..., 0])
        np.testing.assert_allclose(mid[1][..., 1], .6*low[1][..., 1]+.4*high[1][..., 1],
                                   atol=1e-14)
        with self.assertRaises(ValueError):
            blend(low, high, 1.1)

    def test_paired_interaction(self):
        tables = tables_for(.98, self.training)
        for expanded in [False, True]:
            y = scores(self.x, self.levels, tables, expanded)
            ref = previous.estimates(*previous.statistics(
                self.x, self.levels, tables['matched'], expanded))[0]
            z = y['matched', 'band']
            np.testing.assert_allclose(z[..., 2].mean(0), ref[:, 5], atol=1e-14)
            np.testing.assert_allclose(z[..., 7], z[..., 5]-y['matched', 'local'][..., 5],
                                       atol=1e-14)
            np.testing.assert_allclose(z[..., 5], z[..., 8], atol=1e-14)

    def test_equal_evaluation_samples_cancel_matching_effect(self):
        out = io.StringIO()
        report(out, [self.x]*3, self.levels, self.training)
        rows = [r for r in csv.DictReader(io.StringIO(out.getvalue()))
                if r['rho']=='endpoints' and r['training']=='matched']
        self.assertTrue(rows)
        for row in rows:
            self.assertAlmostEqual(float(row['vs_opposite_se']), 0.)
            self.assertAlmostEqual(float(row['interaction']), 0.)

    def test_value_of_separate_decisions(self):
        from correlation_limits import limits
        a = np.array([-2., 3., -1., -4., 0., 1.])
        b = np.array([4., -1., 5., -1., 2., -3.])
        y = limits(a, b, np.arange(6) < 5, np.array([1, 1, 0, 0, 1, 1], bool),
                   np.array([0, 0, 0, 1, 0, 0], bool))
        np.testing.assert_allclose(y[:, 6], y[:, 4]-y[:, 5])
        np.testing.assert_array_equal(y[:, 6], [1., .5, .5, 0., 0., 0.])
        np.testing.assert_array_equal(y[:, 7], y[:, 8]+y[:, 9])
        self.assertEqual(y[:, 8].sum(), 1.)
        self.assertEqual(y[:, 9].sum(), .5)
