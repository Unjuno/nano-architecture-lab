import csv
from itertools import permutations
import unittest
from pathlib import Path

import numpy as np

from blend_control import control
from blend_power import METHODS, TEST, TRAIN, coefficients, optimum, weights
from switch_power import calibrate


class BlendTests(unittest.TestCase):
    def test_polynomial_after_clipping(self):
        rng = np.random.default_rng(29900)
        g = rng.uniform(size=(16, 8))
        g[:, -1] = 1.
        adjusted = calibrate(g, rng.uniform(.2, 1., size=g.shape))
        p = rng.uniform(.1, 1., size=g.shape)
        signal = rng.uniform(size=g.shape) * np.sqrt(p)
        c, b, a = coefficients(g, adjusted, p, signal).T
        for w in weights(np.arange(16), (.6, .1, .95)).values():
            mixed = g + np.asarray(w).reshape(-1, 1)*(adjusted-g)
            actual = (1 + p*mixed**2 - 2*signal*mixed).mean(1)
            np.testing.assert_allclose(c + b*w + a*w*w, actual)
            np.testing.assert_array_equal(mixed[:, -1], 1.)

    def test_bounded_minimum(self):
        for b, a, expected in [(-1, 1, .5), (0, 0, 0), (-3, 1, 1), (1, 1, 0)]:
            self.assertEqual(optimum((1., b, a)), expected)

    def test_dimension_rule(self):
        d = np.array([2., 5., 9., 10., 15.])
        w = weights(d, (.5, .2, .8))
        np.testing.assert_allclose(w['smooth'], [.2, .2, .44, .5, .8])
        np.testing.assert_allclose(w['split'], [.2, .2, .2, .8, .8])

    def test_permutation_control(self):
        terms = np.array([[1., .3, .1], [1., -.2, .3], [1., -.1, .4]])
        w = np.array([.2, .7, 1.])
        _, b, a = terms.T
        def loss(x):
            return np.mean(b*x + a*x*x)
        _, assigned, shuffled, constant, selection, dispersion = control(terms, w)
        self.assertAlmostEqual(shuffled, np.mean([loss(np.array(v)) for v in permutations(w)]))
        self.assertAlmostEqual(assigned, loss(w))
        self.assertAlmostEqual(constant, loss(w.mean()))
        self.assertAlmostEqual(selection + dispersion, assigned - constant)
        self.assertAlmostEqual(dispersion, a.mean()*w.var())

    def test_frozen_validation(self):
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        with Path(__file__).with_name('blend_holdout.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3*13*len(METHODS)*5)
        for dim in ('5', '10', '15'):
            for method in METHODS:
                for policy in ('none', 'unmixed', 'pooled', 'split', 'smooth'):
                    group = [r for r in rows if (r['dim'], r['method'], r['policy'])
                             == (dim, method, policy)]
                    raw = [float(r['risk']) for r in group if r['offset'] != 'all']
                    summary, = [r for r in group if r['offset'] == 'all']
                    self.assertEqual(len(raw), 12)
                    self.assertAlmostEqual(float(summary['risk']), np.mean(raw), places=8)
                    if policy in ('none', 'unmixed', 'pooled'):
                        self.assertEqual(float(summary['vs_'+policy]), 0.)
