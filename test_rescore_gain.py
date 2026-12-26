import io
import itertools
import unittest

import numpy as np

import fitted_gain as prior
import rescore_gain as model


def example():
    pred = np.array([[-6., -5., -2.25, 1.], [-3., -8., -4., 0.]])
    w = np.ones((4, 1))
    signal = np.arange(8.).reshape(2, 4, 1)
    return pred, np.ones_like(pred), w, w, w*.1, np.ones_like(signal), signal


class RescoreTest(unittest.TestCase):
    def test_frozen(self):
        for ids in (prior.TRAIN, prior.TEST):
            self.assertTrue(set(model.TEST).isdisjoint(ids))
        with open('gain_fit.csv') as stream:
            self.assertEqual(model.read_gain(stream), 7.456789151954861)
        for value in ('nan', 'inf', '2.25', '5\nall,7'):
            with self.assertRaises(ValueError):
                model.read_gain(io.StringIO('sample,scale\nall,'+value))

    def test_direct_and_swap(self):
        args = example()
        m = dict(zip(model.FIELDS, model.compare(*args, scale=5.).T, strict=True))
        pred, _, _, _, _, _, signal = args
        target = signal[..., 0]
        fixed, updated = pred < -2.25, pred < -5
        def loss(t):
            return (1+.1*t-target)**2
        swap = np.array([[False, True, False, False], [True, False, False, False]])
        for key, t in [('fixed', 5*fixed), ('four', 4*fixed), ('swap', 5*swap), ('none', 0.)]:
            np.testing.assert_allclose(m['vs_'+key], (loss(5*updated)-loss(t)).mean(0), atol=1e-14)
        old = prior.compare(*args, scale=5.)
        np.testing.assert_allclose(m['fixed_vs_four'], old[:, prior.METRICS.index('vs_four')])
        np.testing.assert_array_equal(m['removed'], [.5, .5, .5, 0.])
        np.testing.assert_allclose(m['vs_fixed'], m['cost']-m['benefit'])
        self.assertTrue((m['predicted_vs_fixed'] <= 0.).all())
        with self.assertRaises(ValueError):
            model.compare(*args, scale=12.)

    def test_random_thinning(self):
        dest = np.zeros((4, 4), dtype=int)
        dest[-1, 2] = 1
        args = example()
        result = model.aggregate(2, (dest, args), 5.)
        pred = args[0]
        losses = 1.25-args[-1][..., 0]
        random = np.mean([sum(x) for x in itertools.combinations(losses[pred < -2.25], 2)])
        norm = 2*model.COUNT*len(model.RHOS)*len(model.AGES)
        actual = result[..., model.METRICS.index('vs_random')]*norm
        np.testing.assert_allclose(actual, [[losses[pred < -5].sum()-random, 0.], [0., 0.]])
        np.testing.assert_array_equal(model.aggregate(1, None, 5.), 0.)
