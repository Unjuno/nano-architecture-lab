import unittest

import numpy as np

from age_gate import prefixes
from key_chain import overlap, retention, streams, tangent


class ChainTests(unittest.TestCase):
    def test_geometry_and_lag_prediction(self):
        for dim in (5, 15):
            for rho, keys in streams(dim, 28700, batch=512):
                k = keys[:, 1:]
                np.testing.assert_allclose(np.linalg.norm(k, axis=2), 1.)
                np.testing.assert_allclose((k*keys[:, :1]).sum(-1), 0., atol=1e-13)
                if rho is not None:
                    np.testing.assert_allclose((k[:, 1:]*k[:, :-1]).sum(-1), rho)
                for lag in (1, 2, 4, 8):
                    dots = (k[:, lag:]*k[:, :-lag]).sum(-1)
                    self.assertAlmostEqual((dots**2).mean(), overlap(dim, rho, lag),
                                           delta=.009)

    def test_tangent_invariant_to_constant_overlap(self):
        # For a single triple, the same perpendicular directions give the same
        # statistic after removing the component along the middle key.
        middle = np.array([1., 0., 0.])
        left, right = np.array([0., 1., 0.]), np.array([0., .6, .8])
        for rho in (0., .5, .8, .95):
            triple = np.stack([rho*middle + np.sqrt(1-rho**2)*x
                               for x in (left, right)])
            keys = np.array([[triple[0], middle, triple[1]]])
            self.assertAlmostEqual(tangent(keys)[0], 1 + 5/(4/14 + .36))
        with self.assertRaises(ValueError):
            tangent(np.ones((1, 3, 1)))

    def test_signal_against_recurrence(self):
        for dim in (5, 15):
            for rho, keys in streams(dim, 28701, batch=2048):
                short = keys[:, :17]
                _, _, observed = next(prefixes(short, (16,)))
                squared = 1/dim if rho is None else rho**2
                expected = retention(np.arange(16)[::-1], dim, squared)
                np.testing.assert_allclose(observed[:, 1:].mean(0), expected, atol=.022)
                np.testing.assert_allclose(observed[:, [0, -1]], 1., atol=1e-13)

    def test_independent_limit(self):
        for dim in (5, 15):
            a = np.arange(64)
            np.testing.assert_allclose(retention(a, dim, 1/dim), (1-1/dim)**a)
