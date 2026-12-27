import unittest

import numpy as np

import free_gradient_rank as prior
import free_gradient_replication as model


class FreeGradientReplicationTest(unittest.TestCase):
    def test_primary_and_frozen_estimates(self):
        args = (np.array([[1., 2., 3.], [3., 3., 1.], [1., 2., 3.]]),
                1., np.arange(3.), np.arange(3.)**2)
        result = dict(zip(model.METRICS, model.policies(*args), strict=True))
        self.assertEqual(result, dict(zip(prior.METRICS, prior.policies(*args), strict=True)))
        self.assertEqual(model.METRICS[0], 'free_minus_shuffle')
        self.assertAlmostEqual(result['free_minus_shuffle'], result['free']-result['shuffle'])
        self.assertNotEqual(result['free_minus_shuffle'], result['free_minus_normalized'])
        self.assertIs(model.scores, prior.scores)
        self.assertIs(model.simulate, prior.simulate)

    def test_independent_sample(self):
        self.assertGreater(min(model.TEST), max(prior.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
