import unittest

import numpy as np

import combined_gain as model
import individual_gain
import midpoint_control
from test_rescore_gain import example


class CombinedGainTest(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(set(model.TEST).isdisjoint(midpoint_control.TEST))
        pred = np.array([-2.25, -2.26, -5., -5.01, -9., -10., -11., -1., 0.])
        c = np.ones_like(pred)
        c[-2:] = 0.
        with np.errstate(divide='raise', invalid='raise'):
            gains = model.fixed_gain(pred, c, 5.)
        np.testing.assert_array_equal(gains, [0., 1.8125, 1.8125, 4.375, 4.375, 5., 5., 5., 0.])
        for invalid in (2.25, np.inf, np.nan):
            with self.assertRaises(ValueError):
                model.fixed_gain(pred, c, invalid)

    def test_direct_four_arms(self):
        args = example()
        args[0][0, 3] = -11.
        m = dict(zip(model.METRICS, model.compare(*args, scale=5.).T, strict=True))
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        for first, (a, b, c) in [('individual', (2.5, 1.5, 2.)), ('fixed', (1.8125,)*3)]:
            for second, (d, e) in [('individual', (4., 4.5)), ('fixed', (4.375,)*2)]:
                gains = np.array([[d, a, 0., 5.], [b, e, c, 0.]])
                for key, cut in [('114', -2.25), ('115', -5.)]:
                    delta = loss(gains)-loss(5.*(args[0] < cut))
                    np.testing.assert_allclose(m[f'{first}_{second}_vs_{key}'], delta.mean(0),
                                               atol=1e-14)
        np.testing.assert_allclose(m['fixed_fixed_vs_swap'], (loss(gains)-loss(gains[::-1])).mean(0),
                                   atol=1e-14)
        for k, change in [('114', 'disputed_vs_full'), ('115', 'disputed_vs_stop')]:
            np.testing.assert_allclose(m[f'fixed_fixed_vs_{k}'], m[change]+m['reduced_vs_full'])
        np.testing.assert_allclose(m['fixed_fixed_vs_individual_individual'],
                                   m['fix_disputed']+m['fix_reduced'], atol=1e-14)
        np.testing.assert_array_equal(m['off']+m['disputed']+m['reduced']+m['full'], 1.)

    def test_reproduce_prior_components(self):
        args = example()
        groups = np.zeros(4, dtype=int)
        m = dict(zip(model.METRICS, model.compare(*args, scale=5.).T))
        for prior, field, sign, key in [(individual_gain, 'vs_constant', -1, 'fix_disputed'),
                                        (midpoint_control, 'vs_fixed', -1, 'fix_reduced'),
                                        (midpoint_control, 'fixed_vs_full', 1, 'reduced_vs_full')]:
            y = prior.compare(groups, *args, scale=5.)
            np.testing.assert_allclose(m[key], sign*y[:, prior.METRICS.index(field)], atol=1e-14)
        with self.assertRaises(ValueError):
            model.compare(*args, scale=12.)
        np.testing.assert_array_equal(model.aggregate(2, None, 5.), 0.)
