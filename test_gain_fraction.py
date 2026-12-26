import csv
import io
import itertools
import unittest

import numpy as np

from gain_fraction import RHOS, calibrate, compare, fractions, intervals, report
from shrink_rank import scores


class FractionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51300)
        self.levels = np.array([.76, .92, 1.15, 1.46])
        self.x = rng.random((8, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])
        self.y = self.x.copy()
        self.y[..., 1:] = rng.random(self.x[..., 1:].shape)
        self.training = {r: calibrate(x, self.levels)
                         for r, x in zip(RHOS, [self.x, self.y], strict=True)}

    def test_fractional_inclusion_by_enumeration(self):
        m = np.array([1., .8, 1.1, .9])
        d = np.array([.1, -.1, .2, -.2])
        a = np.array([1., 2., 3., 4.])
        b = np.array([.7, .5, .3, .1])
        def loss(u):
            return (a*u**2-2*b*u).sum()
        _, _, half, full = fractions(np.full(4, .5), m, d, a, b)
        for scale, value in [(.5, half), (1., full)]:
            losses = [loss(m+scale*d*np.isin(np.arange(4), pair))-loss(m)
                      for pair in itertools.combinations(range(4), 2)]
            self.assertAlmostEqual(value, np.mean(losses))
        self.assertNotAlmostEqual(full, loss(m+.5*d)-loss(m))

    def test_reference_and_curvature(self):
        rows = compare(self.x, self.levels, self.training)
        old = scores(self.x, self.levels, self.training)
        for name, y in rows.items():
            np.testing.assert_allclose(y[..., 7], old[name][..., 4], atol=1e-14)
            np.testing.assert_allclose(y[..., 8], -.25*y[..., 4], atol=1e-14)
            np.testing.assert_allclose(y[..., 6], y[..., 5]-y[..., 7], atol=1e-14)
            np.testing.assert_allclose(y[..., 11], y[..., 6]-rows['random'][..., 6], atol=1e-14)

    def test_null_gate(self):
        for y in compare(self.x, np.ones(4), self.training).values():
            np.testing.assert_array_equal(y, 0.)

    def test_paired_intervals(self):
        out = io.StringIO()
        report(out, self.x, self.y, self.levels, self.training)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['rho']=='endpoints' and r['before']=='all' and r['method']=='shrink32')
        a, b = [compare(x, self.levels, self.training)['shrink32'] for x in (self.x, self.y)]
        np.testing.assert_array_equal(a[..., :3], b[..., :3])
        y = (a+b)[:, -1, 5:7]/2
        expected = intervals(y)
        for i, key in enumerate(('half_vs_none', 'half_vs_full')):
            self.assertAlmostEqual(float(row[key]), y[:, i].mean())
            self.assertAlmostEqual(float(row[key+'_lower']), expected[i, 0])
            self.assertAlmostEqual(float(row[key+'_upper']), expected[i, 1])

    def test_sensitivity_preserves_constant_contrasts(self):
        from gain_fraction import sensitivity
        paired = np.zeros((8, 2, 12))
        paired[:, -1, 5:7] = [-1., 3.]
        np.testing.assert_array_equal(sensitivity(paired, draws=2001), [[-1., -1.], [3., 3.]])
