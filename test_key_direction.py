import unittest

import numpy as np

import direction_control as prior
import key_direction as model
from route_window import trajectories
from test_slope_mixture import examples, policy


class KeyDirectionTest(unittest.TestCase):
    def test_shift_and_pulse_formula(self):
        ages = np.array([72, 78, 84, 90])
        for start, end in [(.98, .93), (.93, .98)]:
            keys = trajectories(17, start, end, 3, ages, durations=(768, 60))
            observed = model.key_change(keys.reshape(-1, 768, 16)).reshape(2, 4, 3)
            expected = np.stack([ages, np.full(4, 60)])*(end-start)/384
            np.testing.assert_allclose(observed, np.repeat(expected[..., None], 3, axis=2),
                                       rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            model.key_change(keys.reshape(-1, 768, 16)[:, :2])

    def test_label_independence_and_zero_tie(self):
        args = examples()
        args[0][0, :] = -12.
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 1, 0, 1]
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        change = np.array([-.1, .1, -.1, 0.])
        params = 5., 9., policy()[:3], np.ones(3)

        def scores():
            values = model.compare(dest, (*args, gates, change), *params)
            return dict(zip(model.METRICS, values.T, strict=True))

        m = scores()
        old = prior.compare(dest, (*args, gates), *params)
        np.testing.assert_allclose(m['vs_140'], -old[:, 0])
        np.testing.assert_array_equal(m['changed_direction'], np.zeros(4))
        np.testing.assert_array_equal(m['ties'], [0., 0., 0., 1.])
        dest[:, 1] = 1-dest[:, 1]
        other = scores()
        for k in ('vs_129', 'vs_140', 'vs_reverse', 'changed_gate'):
            np.testing.assert_array_equal(m[k], other[k])
        np.testing.assert_array_equal(other['changed_direction'], m['steep'])
        self.assertTrue(set(model.TEST).isdisjoint(prior.TEST))
