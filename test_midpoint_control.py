import itertools
import unittest

import numpy as np

import half_reduction as prior
import midpoint_control as model
from test_rescore_gain import example


class MidpointControlTest(unittest.TestCase):
    def test_independent_replication(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        self.assertEqual(len(model.TEST), 4*model.BLOCK)
        args = example()
        args[0][0, 3] = -7.5
        groups = np.zeros(4, dtype=int)
        m = dict(zip(model.METRICS, model.compare(groups, *args, scale=5.).T, strict=True))
        old = dict(zip(prior.METRICS, prior.compare(*args, scale=5.).T, strict=True))
        for k in ('vs_full', 'retained', 'reduced'):
            np.testing.assert_allclose(m[k], old[k], atol=1e-14)
        np.testing.assert_array_equal(m['below'], [.5, 0., 0., 0.])
        np.testing.assert_array_equal(m['above'], [0., .5, 0., 0.])
        np.testing.assert_array_equal(m['reduced'], [.5, .5, 0., .5])
        np.testing.assert_allclose(m['vs_fixed'], m['below_vs_fixed']+m['above_vs_fixed'])
        np.testing.assert_allclose(m['vs_fixed'], m['cost']-m['benefit'])
        np.testing.assert_allclose(m['vs_full'], m['vs_fixed']+m['fixed_vs_full'])
        with self.assertRaises(ValueError):
            model.compare(groups, *args, scale=12.)

    def test_direct_losses_and_permutations(self):
        args = example()
        args[0][0, 3] = -9.
        mid = np.array([[4., 2.5, 0., 4.75], [1.5, 4.5, 2., 0.]])
        selected = mid > 3.
        fixed = np.where(selected, 4.375, mid)
        mean = np.where(selected, mid[selected].mean(), mid)
        m = dict(zip(model.METRICS, model.compare(np.zeros(4, int), *args, scale=5.).T))
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        def prediction(t):
            return t*(args[0]+t*args[1])
        for key, ref in [('fixed', fixed), ('mean', mean)]:
            np.testing.assert_allclose(m['vs_'+key], (loss(mid)-loss(ref)).mean(0), atol=1e-14)
        np.testing.assert_allclose(m['predicted_vs_fixed'], (prediction(mid)-prediction(fixed)).mean(0))
        risks = []
        for gains in itertools.permutations(mid[selected]):
            alt = mid.copy()
            alt[selected] = gains
            risks.append(loss(alt))
        expected = np.mean(risks, axis=0)
        np.testing.assert_allclose(m['vs_shuffle'], (loss(mid)-expected).mean(0), atol=1e-14)
        np.testing.assert_allclose(m['shuffle_vs_mean'], (expected-loss(mean)).mean(0), atol=1e-14)

    def test_no_cross_group_exchange(self):
        dest = np.array([[0, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]])
        args = example()
        args[0][0, 2:] = -9.
        result = model.aggregate(2, (dest, args), 5.)
        for k in ('vs_mean', 'vs_shuffle', 'shuffle_vs_mean'):
            np.testing.assert_allclose(result[..., model.METRICS.index(k)], 0., atol=1e-14)
        np.testing.assert_array_equal(model.aggregate(2, None, 5.), 0.)
