import unittest

import numpy as np

import marked_gate
import read_direction
import trace_compare as model


class TraceCompareTest(unittest.TestCase):
    def test_same_raw_endpoint(self):
        ids = [5, 3, 2, 7, 15, 90]
        data = model.trial(ids)
        original = marked_gate.trial(ids)
        np.testing.assert_array_equal(data[:, :, 0], original[:, :, 3])
        np.testing.assert_array_equal(data[:, :, 7:], 0.)
        self.assertTrue(np.all(data[:, :, 4:7] >= 0))
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(min(model.TEST), max(read_direction.TEST))

    def test_preregistered_ratio_uses_the_average_contrast(self):
        data = np.zeros((2, 4, len(model.FIELDS)))
        data[0, :, :4] = [1., .8, .6, .5]
        data[1, :, :4] = [.7, .8, .9, .6]
        terms, description = model.metrics(data)
        np.testing.assert_allclose(np.stack(list(terms.values())),
                                   [[.2, -.1], [.2, -.1], [.5, .1], [0., -.28]], atol=1e-14)
        self.assertEqual(len(description), len(model.FIELDS)*5)

    def test_small_example_matches_vector_columns_without_moment_matrix(self):
        from examples.marked_recall import run
        seeds = [17, 24, 63]
        np.testing.assert_allclose(run(seeds), model.trial(seeds)[:, :, :3], atol=1e-14, rtol=0)
