import csv
import io
import unittest

import numpy as np

from gain_fraction import compare
from switch_fraction import RHOS, calibrate, evaluate, intervals, profile, report, route


class SwitchTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51700)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((8, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.y = self.x.copy()
        self.y[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.y], strict=True)}

    def test_route_scale_and_empty(self):
        energy = np.array([profile(r)**2 for r in RHOS])
        for scale in (1e-8, 1., 100.):
            np.testing.assert_array_equal(route(scale*energy), [True, False])
        self.assertFalse(route(np.zeros(28)))

    def test_reference_and_equal_mean_control(self):
        ref = compare(self.x, self.levels, self.training)['shrink32']
        for high in (True, False):
            y = evaluate(self.x, self.levels, self.training, high)['known']
            loss = ref[..., 7 if high else 5]
            np.testing.assert_allclose(y[..., 9], loss, atol=1e-14)
            np.testing.assert_allclose(y[..., 5], loss-ref[..., 7], atol=1e-14)
            np.testing.assert_allclose(y[..., 6], loss-ref[..., 5], atol=1e-14)
            np.testing.assert_allclose(y[..., 7], y[..., 8]/2+ref[..., 4]/16, atol=1e-14)

    def test_no_label_or_outcome_in_energy_route(self):
        self.x[..., 3] = profile(.93)**2
        a, b = [evaluate(self.x, self.levels, self.training, h)['energy'] for h in (True, False)]
        np.testing.assert_array_equal(a[..., 9], b[..., 9])
        np.testing.assert_array_equal(a[..., 4], a[..., 1])
        np.testing.assert_array_equal(a[..., 6], 0.)
        self.x[..., 1:3] *= 20
        c = evaluate(self.x, self.levels, self.training, True)['energy']
        np.testing.assert_array_equal(a[..., :5], c[..., :5])

    def test_paired_intervals(self):
        out = io.StringIO()
        report(out, self.x, self.y, self.levels, self.training)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['rho']=='endpoints' and r['before']=='all' and r['method']=='known')
        a, b = [compare(x, self.levels, self.training)['shrink32'] for x in (self.x, self.y)]
        contrasts = np.column_stack([b[:, -1, 6], -a[:, -1, 6]])/2
        bounds = intervals(contrasts)
        for i, key in enumerate(('vs_full', 'vs_half')):
            self.assertAlmostEqual(float(row[key]), contrasts[:, i].mean())
            self.assertAlmostEqual(float(row[key+'_lower']), bounds[i, 0])
            self.assertAlmostEqual(float(row[key+'_upper']), bounds[i, 1])
