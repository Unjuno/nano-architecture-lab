import itertools
import unittest

import numpy as np

import fitted_gain
import gain_midpoint as model
import rescore_gain as prior
from test_rescore_gain import example


class GainMidpointTest(unittest.TestCase):
    def test_direct_loss_and_endpoints(self):
        for ids in (prior.TEST, fitted_gain.TEST, fitted_gain.TRAIN):
            self.assertTrue(set(model.TEST).isdisjoint(ids))
        args = example()
        pred = args[0]
        fixed, retained = pred < -2.25, pred < -5.
        chosen = np.where(retained, 5., 2.5*fixed)
        swapped = np.array([[2.5, 5., 0., 0.], [5., 2.5, 2.5, 0.]])
        def loss(t):
            return (1+.1*t-args[-1][..., 0])**2
        m = dict(zip(model.FIELDS, model.compare(*args, scale=5.).T, strict=True))
        for key, t in [('fixed', 5*fixed), ('updated', 5*retained), ('swap', swapped),
                       ('four', 4*fixed), ('none', 0.)]:
            np.testing.assert_allclose(m['vs_'+key], (loss(chosen)-loss(t)).mean(0), atol=1e-14)
        best = np.minimum(loss(5*fixed), loss(5*retained))
        np.testing.assert_allclose(m['vs_best_endpoint'], (loss(chosen)-best).mean(0))
        np.testing.assert_allclose(m['vs_fixed'], -m['curvature_gain']-m['half_gap'])
        np.testing.assert_allclose(m['vs_updated'], -m['curvature_gain']+m['half_gap'])
        old = prior.compare(*args, scale=5.)
        np.testing.assert_allclose(m['updated_vs_fixed'], old[:, prior.FIELDS.index('vs_fixed')])
        with self.assertRaises(ValueError):
            model.compare(*args, scale=12.)

    def test_same_count(self):
        args = example()
        dest = np.zeros((4, 4), dtype=int)
        dest[-1, 2] = 1
        data = model.aggregate(2, (dest, args), 5.)
        target = args[-1][..., 0]
        diff = (1.25-target)**2-(1.5-target)**2
        fixed = args[0] < -2.25
        expected = np.mean([sum(x) for x in itertools.combinations(diff[fixed], 3)])
        actual = diff[fixed & (args[0] >= -5.)].sum()
        norm = 2*model.COUNT*len(model.RHOS)*len(model.AGES)
        np.testing.assert_allclose(data[..., model.METRICS.index('vs_random')]*norm,
                                   [[actual-expected, 0.], [0., 0.]])
        np.testing.assert_array_equal(model.aggregate(2, None, 5.), 0.)

    def test_strict_midpoint_win(self):
        args = example()
        args[-1].fill(1.25)
        m = dict(zip(model.FIELDS, model.compare(*args, scale=5.).T))
        np.testing.assert_array_equal(m['beats_both'], m['changed'])
        np.testing.assert_allclose(m['vs_coin'], -m['curvature_gain'])
