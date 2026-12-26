import csv
import io
import unittest

import numpy as np

from confirm_rank import CONTROLS, RHOS, calibrate, compare, intervals, report
from shrink_rank import FIELDS, scores


class ConfirmTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(50900)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((8, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.y = self.x.copy()
        self.y[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.y], strict=True)}

    def test_reference_contrasts_and_decomposition(self):
        old = scores(self.x, self.levels, self.training)['shrink32']
        trial = compare(self.x, self.levels, self.training)
        for key, row in trial.items():
            np.testing.assert_allclose(row[..., :3], old[..., :3])
            np.testing.assert_allclose(row[..., -1], old[..., FIELDS.index('vs_'+key)],
                                       atol=1e-14)
            np.testing.assert_allclose(row[..., -1], row[..., -3]+row[..., -2], atol=1e-14)
        np.testing.assert_allclose(trial['current'][..., 4], old[..., 3])

    def test_zero_power_removes_quadratic_term(self):
        self.x[..., 2] = 0.
        self.y[..., 1] = 0.
        for key, row in compare(self.y, self.levels, self.training).items():
            np.testing.assert_array_equal(row[..., -2], 0.)
            np.testing.assert_array_equal(row[..., -1], row[..., -3])
            other = compare(self.x, self.levels, self.training)[key]
            np.testing.assert_array_equal(row[..., :5], other[..., :5])

    def test_intervals_keep_seed_pairing(self):
        loss = np.array([1., 0., -3., -2.])
        a, b = intervals(np.column_stack([loss, -loss]), draws=500)
        np.testing.assert_allclose(a[:4], -b[[1, 0, 3, 2]])
        deleted = [np.delete(loss, i).mean() for i in range(len(loss))]
        np.testing.assert_allclose(a[2:], [min(deleted), max(deleted), 2, 1])

    def test_endpoint_average_before_uncertainty(self):
        out = io.StringIO()
        report(out, self.x, self.y, self.levels, self.training)
        rows = {r['control']: r for r in csv.DictReader(io.StringIO(out.getvalue()))
                if r['rho']=='endpoints' and r['before']=='all'}
        a, b = [compare(x, self.levels, self.training) for x in (self.x, self.y)]
        for key in CONTROLS:
            loss = (a[key]+b[key])[:, -1, -1]/2
            self.assertAlmostEqual(float(rows[key]['loss_se']), loss.std(ddof=1)/np.sqrt(len(loss)))
        self.y[0, 0, 0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            report(out, self.x, self.y, self.levels, self.training)
