import unittest

import numpy as np

import assignment_replication
import skip_assignment as model


class SkipAssignmentTest(unittest.TestCase):
    def test_zero_cost_and_zero_width(self):
        values = np.array([[1., 2.], [1., 2.], [-1., 3.], [1., 0.]])
        # The assigned positive width has zero predicted cost but helps in reality.
        result = model.policies(values, 1., np.array([-4., 2.]), np.zeros(2))
        np.testing.assert_allclose(result, [2., 0., -2., 1, 1, 1., 1.])

    def test_no_reallocation(self):
        values = np.array([[1., 2., 3.], [0., 1., 2.], [-1., 1., 2.], [0., 0., 0.]])
        args = (values, 1., np.array([3., 6., 9.]), np.zeros(3))
        gap, skip, fixed, n, removed, width, total = model.policies(*args)
        self.assertAlmostEqual(fixed, assignment_replication.policies(*args)[assignment_replication.METRICS.index('predicted')])
        self.assertAlmostEqual(skip, 1.)
        self.assertAlmostEqual(gap, skip-fixed)
        np.testing.assert_allclose([n, removed, width, total], [3, 2, 1, 2])
        values[2] = -1
        self.assertEqual(model.policies(*args)[4], 0)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(assignment_replication.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
