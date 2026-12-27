import unittest

import numpy as np

import high_gradient_replication
import normalized_gradient_rank as model


class NormalizedGradientTest(unittest.TestCase):
    def test_clipping_boundaries_and_draws(self):
        w = np.array([[1., 3., 100.], [2., 2., 2.]])
        record = None, (np.array([[-12., -9.], [-6., -7.]]), np.ones((2, 2)),
                        w, np.ones_like(w), np.array([[.5, -.5, .6], [0., 0., 0.]]),
                        np.array([[1., 2.]]), None)
        indices = np.nonzero([[1, 1], [1, 0]])
        result = model.scores(record, indices, high=2.)
        np.testing.assert_allclose(result, [[1, 2, 1], [2, 5/6, .5], [8, 5, 2]])
        w[0, :2] = 0
        with self.assertRaisesRegex(ValueError, 'positive'):
            model.scores(record, indices, high=2.)

    def test_primary_and_ties(self):
        values = np.array([[1., 2.], [1., 1.], [2., 1.]])
        args = (1., np.array([2., 0.]), np.array([0., 4.]))
        np.testing.assert_allclose(model.policies(values, *args), [-.5, 1.5, 1.5, 2., 0., 1])
        values[1] = values[2]/2
        np.testing.assert_allclose(model.policies(values, *args), [0., 2., 1.5, 2., .5, 0])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(high_gradient_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
