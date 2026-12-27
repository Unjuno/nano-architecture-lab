import unittest

import numpy as np

import assignment_replication as model
import predicted_assignment as prior


class AssignmentReplicationTest(unittest.TestCase):
    def test_frozen_assignment_and_primary(self):
        values = np.array([[1., 2.], [-2., -1.], [-2., -1.], [4., 0.]])
        args = (values, 1., np.array([-3., 1.]), np.zeros(2))
        result = dict(zip(model.METRICS, model.policies(*args), strict=True))
        self.assertEqual(model.METRICS[0], 'predicted_minus_shuffle')
        self.assertAlmostEqual(result[model.PRIMARY], 1.)
        self.assertAlmostEqual(result['predicted_minus_slope'], 2.)
        self.assertEqual(result, dict(zip(prior.METRICS, prior.policies(*args), strict=True)))
        self.assertIs(model.scores, prior.scores)
        self.assertIs(model.simulate, prior.simulate)

    def test_independent_sample(self):
        self.assertGreater(min(model.TEST), max(prior.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
