import unittest

import numpy as np

import free_gradient_replication
import predicted_assignment as model
from gain_fraction import fractions


class PredictedAssignmentTest(unittest.TestCase):
    def test_curvature_can_reverse_slope(self):
        values = np.array([[1., 2.], [-2., -1.], [-2., -1.], [4., 0.]])
        # The predictor prefers row two even when the actual optimum is row one.
        result = model.policies(values, 1., np.array([-3., 1.]), np.zeros(2))
        np.testing.assert_allclose(result, [2., .5, -1.5, -.5, -1.5, 1., 2., 1])
        values[3] = 0
        self.assertEqual(model.policies(values, 1., np.ones(2), np.ones(2))[-1], 0)

    def test_prediction_ignores_target_and_clipped_block(self):
        w = np.array([[1., 3., 10.]])
        u = np.ones_like(w)
        d = np.array([[.25, 0., 1.]])
        a = np.ones((1, 1, 3))
        b = np.full_like(a, np.nan)
        estimate = np.array([[[2., 0., 7.]]])
        p, c, _, _ = fractions(w, u, d, a, estimate)
        record = None, (p, c, w, u, d, a, b, np.array([[1.]]), estimate)
        result = model.scores(record, np.nonzero([[1]]), scale=1/model.BOOST, high=2., step=.5)
        np.testing.assert_allclose(result[:, 0], [1., .25/4, .125/4, .125**2/4])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(free_gradient_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
