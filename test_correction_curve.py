import csv
import io
import unittest

import numpy as np

from correction_curve import (AGES, COUNT, SCALES, aggregate, check_levels,
                              curve, intervals, optimum, report)
from gain_fraction import fractions


class CurveTest(unittest.TestCase):
    def test_direct_losses_with_partial_inclusion(self):
        rng = np.random.default_rng(54700)
        w, local, d, a, b = rng.random((5, 50, 28))
        d = (d-.5)/4
        linear, q, half, full = fractions(w, local, d, a, b)
        y = curve(half, full)
        np.testing.assert_allclose(y[:, 1], linear, atol=1e-14)
        np.testing.assert_allclose(y[:, 2], q, atol=1e-14)
        for i, t in enumerate(SCALES):
            u = local+t*d
            v = local+d
            direct = (w*(a*(u**2-v**2)-2*b*(u-v))).sum(-1)
            np.testing.assert_allclose(y[:, 6+i], direct, atol=1e-14)

    def test_validity_and_minimum(self):
        check_levels(np.array([.76, .92, 1.15, 1.47]))
        with self.assertRaises(ValueError):
            check_levels(np.array([.5, 1.9]))
        with self.assertRaises(ValueError):
            curve(np.array([2.]), np.array([1.]))
        self.assertEqual(optimum(-3, 1), 1.5)
        self.assertEqual(optimum(-5, 1), 2.)
        self.assertEqual(optimum(1, 1), 0.)
        self.assertEqual(optimum(-1, 0), 2.)

    def test_sparse_denominator(self):
        dest = np.tile([1, 0, 1, 3], (2, 1))
        y = aggregate(3, (dest, None, np.array([1., 2.]), np.array([3., 5.])))
        np.testing.assert_allclose(y[1, 0, 1, 3, [0, 5]], np.array([2., 8.])/COUNT)
        np.testing.assert_array_equal(y[[0, 2]], aggregate(2, None))

    def test_seed_pairing(self):
        rng = np.random.default_rng(54701)
        linear, q = rng.random((2, 12, 2, 2, len(AGES)))
        out = io.StringIO()
        report(out, curve(.5*linear+.25*q, linear+q))
        r = next(x for x in csv.DictReader(io.StringIO(out.getvalue()))
                 if x['before']=='both' and x['pattern']=='pulse' and x['age']=='all')
        expected = (.5*linear+1.25*q)[:, :, 1].mean((1, 2))
        bounds = intervals(expected[:, None])[0]
        self.assertAlmostEqual(float(r['t150_vs_full']), expected.mean())
        self.assertAlmostEqual(float(r['t150_vs_full_lower']), bounds[0])
        self.assertAlmostEqual(float(r['t150_vs_full_upper']), bounds[1])
        self.assertEqual(float(r['t100_vs_full']), 0.)
