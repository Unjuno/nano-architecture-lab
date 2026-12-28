import unittest

import numpy as np

import energy_gate as model
from energy_read import estimate, unit_and_norm
import innovation_trace
import marked_gate
import trace_gates
import transition_trace


class EnergyGateTest(unittest.TestCase):
    def test_tiny_signal_does_not_force_a_full_magnitude(self):
        axis = np.array([[1., 0.]])
        y = np.array([np.eye(2)])
        for r in (1e-230, -.6**127, .6**128, 1e-29):
            q = r*axis
            unit, norm = unit_and_norm(q)
            np.testing.assert_array_equal(unit, np.sign(r)*axis)
            np.testing.assert_array_equal(norm, [abs(r)])
            result = estimate(y, q, axis)
            np.testing.assert_array_equal(result.matched, unit)
            np.testing.assert_array_equal(result.gated, q)
            np.testing.assert_array_equal(result.gate, norm)

    def test_caps_and_degenerate_proposals(self):
        q = np.array([[1., 0.], [3., 0.], [1., 0.], [0., 0.], [1., 0.]])
        y = np.zeros((5, 2, 2))
        y[:, 0, 1] = [2., 2., 1., 1., 0.]
        raw = np.array([[1., 0.], [.4, 0.], [0., 0.], [1., 0.], [.3, 0.]])
        out = estimate(y, q, raw)
        np.testing.assert_array_equal(out.absent, [False, False, False, True, True])
        np.testing.assert_array_equal(out.unit_limit, [False, True, False, False, False])
        np.testing.assert_array_equal(out.raw_limit, [False, True, True, False, False])
        np.testing.assert_array_equal(out.gate, [.5, 1., 0., 0., 0.])
        np.testing.assert_array_equal(out.gated[:, 1], [.5, .4, 0., 0., 0.])
        np.testing.assert_array_equal(out.matched[3:], raw[3:])
        np.testing.assert_array_equal(out.capped[:, 1], [.5, 1., 1., 0., 0.])
        np.testing.assert_array_equal(out.unscaled[:, 1], [2., 6., 1., 0., 0.])

    def test_replicates_controls_from_other_experiments(self):
        seeds = [123, 1, 75, 301]
        data = model.trial(seeds)
        reference = marked_gate.trial(seeds)
        np.testing.assert_allclose(data[:, 0, :, 0], reference[..., 0], rtol=0., atol=1e-14)
        np.testing.assert_allclose(data[:, 0, :, 1], reference[..., 4], rtol=0., atol=1e-14)
        np.testing.assert_allclose(data[:, 0, :, 2], innovation_trace.trial(seeds)[0][..., 2],
                                   rtol=0., atol=1e-14)
        np.testing.assert_allclose(data[..., 7], trace_gates.trial(seeds)[..., 2], rtol=0., atol=1e-14)
        self.assertTrue(((data[..., 12:] >= 0.) & (data[..., 12:] <= 1.)).all())
        primary, descriptive = model.metrics(data)
        self.assertEqual((len(primary), len(descriptive)), (40, 400))
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(model.TEST[0], transition_trace.TEST[-1])
        with self.assertRaises(ValueError):
            model.metrics(data[:, :3])

    def test_estimation_does_not_see_ground_truth_correlation(self):
        keys, corr, alpha, beta = marked_gate.schedules()
        inputs = marked_gate.sample([291, 18, 4], keys, corr)
        a, b = [model.replay(*inputs, sign*corr, alpha, beta) for sign in (1, -1)]
        np.testing.assert_array_equal(a[..., 2:7], b[..., 2:7])
        np.testing.assert_array_equal(a[..., 12:16], b[..., 12:16])
        self.assertGreater(abs(a[..., 7:12]-b[..., 7:12]).max(), 1e-3)

    def test_independent_gates_and_contrasts(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for independent verification')
        from tools import verify_energy

        seeds = [31, 802, 911, 42]
        data = model.trial(seeds)
        dense = verify_energy.trial(seeds)
        np.testing.assert_allclose(data, dense, atol=1e-12, rtol=0.)
        expected = np.column_stack(list(model.metrics(data)[0].values()))
        np.testing.assert_allclose(verify_energy.contrasts(dense), expected, atol=1e-12, rtol=0.)

    def test_plot_contrasts(self):
        from tools import plot_energy

        self.assertEqual(plot_energy.values().shape, (4, 4))
