import itertools
import unittest

import numpy as np

import fixed_reduction as model
import retained_gain as prior
from test_rescore_gain import example


class FixedReductionTest(unittest.TestCase):
    def test_thresholds_and_swap(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        args = example()
        pred = args[0]
        pred[:] = [[-5., -6., -8.75, -9.], [-6., -10., -12., 0.]]
        groups = np.zeros(4, dtype=int)
        m = dict(zip(model.METRICS, model.compare(groups, *args, scale=5.).T, strict=True))
        np.testing.assert_array_equal(m['reduced'], [.5, .5, .5, .5])
        np.testing.assert_array_equal(m['preferred'], [.5, .5, 0., 0.])
        np.testing.assert_array_equal(m['swap_changed'], [0., 1., 1., 0.])
        base = (pred < -5)*5.
        fixed = np.where((pred < -5) & (pred > -10), 3.75, base)
        individual = np.minimum(base, -pred/2)
        swap = np.array([[0., 5., 5., 3.75], [3.75, 3.75, 3.75, 0.]])
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        for k, ref in [('117', base), ('118', individual), ('swap', swap)]:
            np.testing.assert_allclose(m['vs_'+k], (loss(fixed)-loss(ref)).mean(0), atol=1e-14)
        before = prior.compare(groups, *args, scale=5.)
        np.testing.assert_allclose(m['individual_vs_117'], before[:, prior.METRICS.index('vs_117')])
        def predicted(t):
            return t*(pred+t*args[1])
        for k, ref in [('117', base), ('118', individual)]:
            np.testing.assert_allclose(m['predicted_vs_'+k],
                                       (predicted(fixed)-predicted(ref)).mean(0), atol=1e-14)

    def test_uniform_subsets(self):
        args = example()
        args[0][:] = [[-6., -7., -11., -5.], [-10., -9., 0., -8.]]
        groups = np.array([0, 0, 1, 2])
        m = dict(zip(model.METRICS, model.compare(groups, *args, scale=5.).T))
        target = args[-1][..., :2, 0].ravel()
        changes = (1.375-target)**2-(1.5-target)**2
        for count, chosen, key in [(3, [0, 1, 3], 'vs_random'), (2, [0, 1], 'preferred_vs_random')]:
            random = np.mean([sum(c) for c in itertools.combinations(changes, count)])
            self.assertAlmostEqual(m[key][:2].sum()*2, changes[chosen].sum()-random)
            np.testing.assert_allclose(m[key][2:], 0.)
        np.testing.assert_allclose(m['vs_117'], m['cost']-m['benefit'])
        np.testing.assert_array_equal(model.aggregate(3, None, 5.), 0.)

    def test_observed_signal_cannot_change_predictions(self):
        args = example()
        groups = np.arange(4)
        a = model.compare(groups, *args, scale=5.)
        args[-1].fill(-3.)
        b = model.compare(groups, *args, scale=5.)
        for key in ('preferred', 'reduced', 'predicted_vs_117', 'predicted_vs_118'):
            i = model.METRICS.index(key)
            np.testing.assert_array_equal(a[:, i], b[:, i])
