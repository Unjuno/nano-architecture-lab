import unittest

import numpy as np

from lab import step
import overwrite_stability as model
from single_trace import SingleTrace


class OverwriteTest(unittest.TestCase):
    def test_analytic_state_projection_and_trace(self):
        k, u, values, _ = model.inputs([12, 122, 732], dim=7)
        for _, rho in model.CASES[:-1]:
            new, d = model.geometry(k, u, rho)
            np.testing.assert_allclose(new*rho+d, k, atol=1e-15)
            np.testing.assert_allclose(model.dot(new, d), 0., atol=2e-16)
            if rho == 1:
                np.testing.assert_array_equal(d, 0.)
                np.testing.assert_array_equal(k, new)
            tracker = SingleTrace(3, 7)
            trace = model.traces(k, new, np.float64)
            state = np.zeros((3, 7, 7))
            for n in range(max(model.LAGS)+1):
                write = new if n else k
                state, _ = step(state, write, values[:, n], write, alpha=model.ALPHA)
                tracker.push(write, corr=model.R, beta=1., alpha=model.ALPHA, mark=n == 0)
                if n in model.LAGS:
                    expected = (model.ALPHA**n*d[:, :, None]*values[:, None, 0]
                                +new[..., None]*values[:, None, n])
                    np.testing.assert_allclose(state, expected, rtol=0., atol=5e-15)
                    np.testing.assert_array_equal(next(trace), tracker.direction)

    def test_axis_has_no_rotation_but_single_precision_squaring_can_underflow(self):
        k = np.array([[1., 0.]])
        q = list(model.traces(k, k, np.float32))[-1]
        self.assertEqual(q.dtype, np.float32)
        self.assertGreater(q[0, 0], 0.)
        self.assertEqual(np.linalg.norm(q, axis=1)[0], 0.)
        self.assertGreater(np.linalg.norm(q.astype(float)), 0.)
        row = model.trial([98, 1, 11, 17])
        np.testing.assert_allclose(row[:, 4, :, :, 0], 0., atol=1e-14)
        np.testing.assert_allclose(row[:, 0, :, :, 5], 0., atol=1e-14)
        np.testing.assert_allclose(row[:, 0, :, -2, 4], 2., atol=1e-14)
        np.testing.assert_array_equal(row[:, 1:4, ..., 0], row[:, 1:4, ..., 5])
        self.assertTrue((row[..., 0] <= 2+1e-14).all())
        primary, descriptive = model.metrics(row)
        self.assertEqual((len(primary), len(descriptive)), (6, 650))
        with self.assertRaises(ValueError):
            model.metrics(row[:, :-1])
        with self.assertRaises(ValueError):
            model.geometry(k, k, 1.01)

    def test_reference_replication_and_figure_data(self):
        from tools import plot_overwrite, verify_overwrite

        seeds = [133, 762, 943]
        np.testing.assert_allclose(model.trial(seeds), verify_overwrite.trial(seeds),
                                   atol=2e-9, rtol=0.)
        error, guard = plot_overwrite.values()
        self.assertEqual((error.shape, guard.shape), ((2, 5), (3, 3)))
