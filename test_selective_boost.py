import itertools
import unittest

import numpy as np

import selective_boost as model
import three_levels
from test_rescore_gain import example


class SelectiveBoostTest(unittest.TestCase):
    def test_frozen_routing_and_losses(self):
        self.assertTrue(set(model.TEST).isdisjoint(three_levels.TEST))
        args = example()
        args[0][:] = [[-2.25, -5., -6., -11.], [-7., -8., -10., 0.]]
        m = dict(zip(model.METRICS, model.compare(np.zeros(4, int), *args, scale=5.).T, strict=True))
        low, high = 4.375, 5.625
        four = np.array([[0., 1.8125, low, 5.], [low, low, 5., 0.]])
        chosen = np.where(four == 5., high, four)
        eligible = four >= low
        swap = chosen.copy()
        swap[:, 2] = swap[::-1, 2].copy()
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        for k, ref in [('four', four), ('three', np.where(eligible, 5., four)),
                       ('uniform', np.where(eligible, high, four)), ('swap', swap)]:
            np.testing.assert_allclose(m['vs_'+k], (loss(chosen)-loss(ref)).mean(0), atol=1e-14)
        risks = []
        for idx in itertools.combinations(np.flatnonzero(eligible), 2):
            shuffled = np.where(eligible, low, four)
            shuffled.flat[list(idx)] = high
            risks.append(loss(shuffled))
        np.testing.assert_allclose(m['vs_shuffle'], (loss(chosen)-np.mean(risks, 0)).mean(0),
                                   atol=1e-14)
        np.testing.assert_allclose(m['vs_four'], m['cost']-m['benefit'])
        np.testing.assert_allclose(m['vs_four']-m['vs_uniform'], m['uniform_vs_four'])

    def test_both_limits_after_boost(self):
        args = example()
        args[0].fill(-11.)
        args[4][:, 0] = [-.19, .19, -.19, .19]
        m = dict(zip(model.METRICS, model.compare(np.arange(4), *args, scale=5.).T))
        def loss(t):
            return (np.clip(1+t*args[4][:, 0], 0., 2.)-args[-1][..., 0])**2
        np.testing.assert_allclose(m['vs_four'], (loss(5.625)-loss(5.)).mean(0), atol=1e-14)
        np.testing.assert_array_equal(m['lower'], [1., 0., 1., 0.])
        np.testing.assert_array_equal(m['upper'], [0., 1., 0., 1.])
        np.testing.assert_array_equal(m['top_slope_after'], 0.)
        np.testing.assert_array_equal(m['vs_uniform'], 0.)

    def test_separate_randomization_cells(self):
        dest = np.array([[0, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]])
        args = example()
        args[0][0, 0] = -11.
        data = model.aggregate(2, (dest, args), 5.)
        np.testing.assert_array_equal(data[..., model.METRICS.index('vs_shuffle')], 0.)
        np.testing.assert_array_equal(model.aggregate(1, None, 5.), 0.)
