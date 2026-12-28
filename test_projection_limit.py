import unittest

import numpy as np

import energy_gate
import projection_limit as model
import width_selection


class ProjectionLimitTest(unittest.TestCase):
    def test_zero_signal_isotropic_and_nonisotropic_cases(self):
        h = np.array([[0., 0.], [.3, .4], [.3, .4]])
        cov = np.array([np.eye(2), np.eye(2)*.5, np.diag([.5, 1.])])
        q, v, jl, jc, gap, discrepancy = model.predictors(h, cov)
        np.testing.assert_allclose(q[:2], [[0., 0.], [.6, .8]], atol=1e-14)
        np.testing.assert_allclose(q[:2], v[:2], atol=1e-14)
        np.testing.assert_allclose(jl[:2], [1., .5], atol=1e-14)
        np.testing.assert_allclose(gap[:2], 0., atol=1e-14)
        self.assertGreater(gap[2], 0.)
        np.testing.assert_allclose(gap, jl-jc, atol=1e-14)
        self.assertLess(discrepancy.max(), 1e-14)
        with self.assertRaises(ValueError):
            model.predictors(h, -cov)

    def test_exact_risk_agrees_with_finite_distribution(self):
        rng = np.random.default_rng(300)
        # Each outcome gives one observed matrix and a unit target vector.
        y = rng.normal(size=(40, 5, 3))
        v = rng.normal(size=(40, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        h = np.einsum('ijk,ik->ij', y, v).mean(0, keepdims=True)
        cov = (y @ y.swapaxes(1, 2)).mean(0, keepdims=True)
        scalar, full, limited, minimum, gap, _ = model.predictors(h, cov)

        def risk(q):
            return np.square(np.linalg.norm(np.einsum('ijk,j->ik', y, q[0])-v, axis=1)).mean()

        np.testing.assert_allclose([risk(scalar), risk(full)], [limited[0], minimum[0]], atol=1e-14)
        self.assertLess(risk(scalar), risk(scalar+.1*h))
        self.assertLess(risk(scalar), risk(scalar-.1*h))
        self.assertGreater(gap[0], 0.)

    def test_primary_layout_and_same_conditions_as_207(self):
        seeds = [12, 89, 106]
        data = model.trial(seeds)
        reference = energy_gate.trial(seeds)
        for i, j in ((0, 2), (1, 5), (2, 4), (3, 9), (6, 1)):
            np.testing.assert_allclose(data[:, :, 0, :, i], reference[..., j], atol=2e-14, rtol=0.)
        self.assertTrue((data[..., 7] <= data[..., 5]+1e-14).all())
        primary, description = model.metrics(data)
        self.assertEqual((len(primary), len(description)), (80, 520))
        self.assertGreater(model.TEST[0], width_selection.TEST[-1])
        self.assertEqual(len(model.TEST), 16384)
        with self.assertRaises(ValueError):
            model.metrics(data[:, :, :1])

    def test_whitened_reference(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for independent verification')
        from tools import verify_projection_limit

        seeds = [55, 117, 30]
        data = model.trial(seeds)
        expected = verify_projection_limit.trial(seeds)
        np.testing.assert_allclose(data, expected, atol=1e-12, rtol=0.)
        primary, _ = model.metrics(data)
        np.testing.assert_allclose(np.column_stack(list(primary.values())),
                                   verify_projection_limit.contrasts(expected),
                                   atol=1e-12, rtol=0.)

    def test_chart_recombines_the_two_error_differences(self):
        from tools import plot_projection_limit

        data = plot_projection_limit.values()
        self.assertEqual(data.shape, (8, 4))
        self.assertTrue((data[:, :2] > 0).all())
        self.assertEqual(data[:, 3].sum(), 7.)
