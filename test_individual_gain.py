import itertools
import unittest

import numpy as np

import gain_midpoint
import individual_gain as model
from test_rescore_gain import example


class IndividualGainTest(unittest.TestCase):
    def test_vertex_and_ties(self):
        self.assertTrue(set(model.TEST).isdisjoint(gain_midpoint.TEST))
        args = example()
        changed = (args[0] < -2.25) & (args[0] >= -5.)
        x = model.select(*args[:2], changed, 5.)
        np.testing.assert_array_equal(x, [[0., 2.5, 0., 0.], [1.5, 0., 2., 0.]])
        with self.assertRaises(ValueError):
            model.select(args[0], args[1]*0, changed, 5.)
        with self.assertRaises(ValueError):
            model.compare(np.arange(4), *args, scale=12.)

    def test_direct_loss_and_permutations(self):
        args = example()
        groups = np.zeros(4, dtype=int)
        m = dict(zip(model.METRICS, model.compare(groups, *args, scale=5.).T, strict=True))
        target = args[-1][..., 0]
        x = np.array([[0., 2.5, 0., 0.], [1.5, 0., 2., 0.]])
        mask = x > 0
        def loss(t):
            return (1+.1*t*mask-target)**2
        for key, t in [('stop', 0.), ('half', 2.5), ('full', 5.), ('constant', 1.8125),
                       ('mean', 2.)]:
            np.testing.assert_allclose(m['vs_'+key], (loss(x)-loss(t)).mean(0), atol=1e-14)
        outcomes = []
        for perm in itertools.permutations(x[mask]):
            y = x.copy()
            y[mask] = perm
            outcomes.append(loss(y))
        expected = (loss(x)-np.mean(outcomes, axis=0)).mean(0)
        np.testing.assert_allclose(m['vs_permutation'], expected, atol=1e-14)
        np.testing.assert_allclose(m['vs_mean'], m['vs_permutation']+m['permutation_vs_mean'])
        np.testing.assert_allclose(m['vs_stop'], m['cost']-m['benefit'])
        for key, t in [('stop', 0.), ('half', 2.5)]:
            def pred(v):
                return mask*v*(args[0]+v*args[1])
            np.testing.assert_allclose(m['predicted_vs_'+key], (pred(x)-pred(t)).mean(0))

    def test_separate_cells_and_no_target_leakage(self):
        args = example()
        dest = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 1, 0]])
        result = model.aggregate(2, (dest, args), 5.)
        for key in ('vs_mean', 'vs_permutation'):
            np.testing.assert_allclose(result[..., model.METRICS.index(key)], 0., atol=1e-14)
        args[-1].fill(-1.)
        altered = model.aggregate(2, (dest, args), 5.)
        for key in ('gain_sum', 'gain_square_sum', 'changed', 'predicted_vs_half'):
            i = model.METRICS.index(key)
            np.testing.assert_array_equal(result[..., i], altered[..., i])
        np.testing.assert_array_equal(model.aggregate(2, None, 5.), 0.)
