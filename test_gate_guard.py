import unittest

import numpy as np

import gate_guard as model
import marked_gate


class GateGuardTest(unittest.TestCase):
    def test_exact_upper_boundary(self):
        state = np.array([.1, .5, 0., 1., .3])
        path = np.array([1., 0., np.nextafter(1., 0.), 1., .999])
        np.testing.assert_array_equal(model.guard(state, path), [1., .5, 0., 1., .3])

    def test_same_controls_as_original_and_fixed_gain_when_saturated(self):
        seeds = range(5)
        original = marked_gate.trial(seeds)
        data = model.trial(seeds)
        np.testing.assert_array_equal(data[:, :, :3], original[:, :, :3])
        self.assertTrue(np.all(data[..., 5] <= data[..., 4]))
        np.testing.assert_array_equal(data[..., 3][data[..., 4] == 1],
                                      original[..., 3][data[..., 4] == 1])
        np.testing.assert_array_equal(data[..., 3][data[..., 4] == 0],
                                      data[..., 0][data[..., 4] == 0])

    def test_prespecified_differences(self):
        data = model.trial([2, 8, 15])
        primary, descriptive = model.metrics(data)
        self.assertEqual(len(primary), 4)
        np.testing.assert_allclose(primary['lag1_state_minus_path'],
                                   descriptive[1, 'state']-descriptive[1, 'path'])
        np.testing.assert_allclose(primary['state_minus_path'],
                                   descriptive['all', 'state']-descriptive['all', 'path'], atol=1e-15)
        np.testing.assert_allclose(primary['state_minus_swap'],
                                   descriptive['all', 'state']-descriptive['all', 'swap'], atol=1e-15)
        np.testing.assert_allclose(primary['guard_minus_state'], data[:, :, -1].mean(1), atol=1e-15)
        self.assertEqual(len(model.TEST), 8192)
        self.assertGreater(min(model.TEST), max(marked_gate.TEST))
