import itertools
import unittest

import numpy as np

import individual_gain as prior
import retained_gain as model
from test_rescore_gain import example


class RetainedGainTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
        pred = np.array([-1., -11., -10., -9., -5., -4., 0.])
        c = np.ones_like(pred)
        c[0] = 0.
        retained = pred+5*c < 0.
        x, reduced = model.choose(pred, c, retained, 5.)
        np.testing.assert_array_equal(x, [5., 5., 5., 4.5, 5., 5., 5.])
        np.testing.assert_array_equal(reduced, [0, 0, 0, 1, 0, 0, 0])

    def test_paired_controls(self):
        args = example()
        args[0][0, 3] = -11.
        groups = np.zeros(4, dtype=int)
        m = dict(zip(model.METRICS, model.compare(groups, *args, scale=5.).T, strict=True))
        full = (args[0] < -2.25)*5.
        stop = (args[0] < -5.)*5.
        old = np.array([[5., 2.5, 0., 5.], [1.5, 5., 2., 0.]])
        x = np.array([[3., 2.5, 0., 5.], [1.5, 4., 2., 0.]])
        reduced = x != old
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        for k, ref in [('114', full), ('115', stop), ('117', old),
                       ('mean', np.where(reduced, 3.5, x))]:
            np.testing.assert_allclose(m['vs_'+k], (loss(x)-loss(ref)).mean(0), atol=1e-14)
        for k, mask in [('reduced', reduced), ('retained', stop > 0)]:
            risks = []
            for perm in itertools.permutations(x[mask]):
                y = x.copy()
                y[mask] = perm
                risks.append(loss(y))
            expected = (loss(x)-np.mean(risks, axis=0)).mean(0)
            np.testing.assert_allclose(m['vs_shuffle_'+k], expected, atol=1e-14)
        before = prior.compare(groups, *args, scale=5.)
        np.testing.assert_allclose(m['prior_vs_114'], before[:, prior.METRICS.index('vs_full')])
        np.testing.assert_allclose(m['vs_117'], m['cost']-m['benefit'])
        def predicted(t):
            return t*(args[0]+t*args[1])
        np.testing.assert_allclose(m['predicted_vs_117'], (predicted(x)-predicted(old)).mean(0))

    def test_predictions_unchanged_by_actual_signal(self):
        args = example()
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 0] = [0, 0, 1, 1]
        dest[:, 2] = [0, 1, 0, 1]
        first = model.aggregate(2, (dest, args), 5.)
        args[-1].fill(0.)
        second = model.aggregate(2, (dest, args), 5.)
        for key in ('reduced', 'gain_sum', 'predicted_vs_117'):
            i = model.METRICS.index(key)
            np.testing.assert_array_equal(first[..., i], second[..., i])
        np.testing.assert_allclose(first[..., model.METRICS.index('vs_shuffle_retained')], 0.,
                                   atol=1e-14)
        np.testing.assert_array_equal(model.aggregate(2, None, 5.), 0.)
