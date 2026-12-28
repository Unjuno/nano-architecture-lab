import unittest

import numpy as np

import innovation_trace as model
from marked_gate import sample, schedules
import split_trace
import trace_compare


class InnovationTraceTest(unittest.TestCase):
    def test_zero_and_signed_proxies(self):
        values = np.array([[1., 0.]]*4)
        predictions = np.array([[0., 0.], [-3., 4.], [0., 1.], [2., 0.]])
        np.testing.assert_allclose(model.proxy(values, predictions), [0., -.6, 0., 1.])

    def test_pre_write_prediction_is_exact_for_repeated_key_and_full_writes(self):
        key, corr, alpha, beta = schedules()
        k, v, noise = sample([12, 32, 16], key, corr, dim=4, value_dim=6)
        # Use a unit axis so the full overwrite is exact even after 128 transitions.
        k.fill(0.)
        k[..., 0] = 1.
        beta[:] = 1.
        data, stats = model.replay(k, v, noise, corr, alpha, beta)
        np.testing.assert_allclose(stats, 0., atol=1e-14)
        np.testing.assert_allclose(data[:, :, 1:3], data[:, :, 2:4], atol=1e-13)

    def test_only_the_given_control_depends_on_true_cosines(self):
        key, corr, alpha, beta = schedules()
        k, v, noise = sample([3, 182, 8], key, corr)
        data, stats = model.replay(k, v, noise, corr, alpha, beta)
        other, _ = model.replay(k, v, noise, -corr, alpha, beta)
        np.testing.assert_array_equal(data[..., [0, 2, 3]], other[..., [0, 2, 3]])
        self.assertGreater(abs(data[..., 1]-other[..., 1]).max(), .001)
        flipped, diag = model.replay(k, v[::-1], noise[::-1], corr, alpha, beta)
        np.testing.assert_array_equal(flipped, data)
        np.testing.assert_array_equal(stats, diag)

    def test_endpoints_and_registered_contrasts(self):
        seeds = [78, 4, 53, 19]
        data, stats = model.trial(seeds)
        original = trace_compare.trial(seeds)
        np.testing.assert_array_equal(data[:, :, :2], original[:, :, 1:3])
        primary, descriptive = model.metrics(data, stats)
        self.assertEqual((len(primary), len(descriptive)), (4, 26))
        self.assertTrue((stats >= 0).all())
        self.assertTrue((stats[..., 1] <= 1).all())
        self.assertEqual(len(model.TEST), 8192)
        self.assertGreater(min(model.TEST), max(split_trace.TEST))
