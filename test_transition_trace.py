import unittest

import numpy as np

import innovation_trace
import overwrite_stability
import transition_trace as model


class TransitionTraceTest(unittest.TestCase):
    def test_replication_and_seed_independence(self):
        seeds = [65, 192]
        losses, mae = model.condition(seeds, .93, -.60)
        observed, stats = innovation_trace.trial(seeds)
        np.testing.assert_array_equal(losses, observed)
        np.testing.assert_array_equal(mae, stats[:, 1, 0])
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(model.TEST[0], overwrite_stability.TEST[-1])

    def test_contrast_signs_and_layout(self):
        losses = np.zeros((3, 12, 4, 4))
        losses[..., 0] = np.arange(12)[:, None]
        losses[:, 0, :, 0] = 9
        losses[:, 0, :, 1] = 4
        losses[:, 0, :, 2] = 1
        losses[:, 0, :, 3] = 2
        mae = np.zeros((3, 12))
        primary, description = model.metrics(losses, mae)
        self.assertEqual((len(primary), len(description)), (40, 252))
        result = np.column_stack(list(primary.values()))
        np.testing.assert_array_equal(result[0, :3], [5, 8, 1])
        np.testing.assert_allclose(result[0, -4:], [4, 0, 6, 5])
        with self.assertRaises(ValueError):
            model.metrics(losses[:, :-1], mae)

    def test_full_history_control(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for full-history checking')
        from tools import verify_transition

        seeds = [19, 55, 608]
        reference, mae = verify_transition.collect(seeds)
        direct, errors = model.trial(seeds)
        np.testing.assert_allclose(direct, reference.reshape(direct.shape), rtol=0., atol=1e-12)
        np.testing.assert_allclose(errors, mae.reshape(errors.shape), rtol=0., atol=1e-12)
        primary, _ = model.metrics(direct, errors)
        np.testing.assert_allclose(np.column_stack(list(primary.values())),
                                   verify_transition.comparisons(reference),
                                   rtol=0., atol=1e-12)

    def test_orthogonality_preserves_the_written_value_at_first_delay(self):
        from marked_gate import MARK, SIGMA

        seeds = [101, 211, 617]
        key, value, alpha, _ = model.schedules()
        key[MARK+1] = 0.
        for c in model.VALUES:
            value[MARK+1] = c
            keys, v, noise = model.sample(seeds, key, value)
            error = (alpha[MARK+1]-1)*v[:, :, MARK]
            error += SIGMA*np.einsum('bi,dbij->dbj', keys[:, MARK], noise[:, :, 0])
            actual, _ = model.condition(seeds, 0., c)
            np.testing.assert_allclose(actual[:, 0, 0], (error**2).sum(-1).mean(0),
                                       atol=1e-14, rtol=0.)

    def test_plot_uses_both_correlation_comparisons(self):
        from tools import plot_transition
        self.assertEqual(plot_transition.gains().shape, (2, 3, 4, 3))
