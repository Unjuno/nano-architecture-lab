import unittest

import numpy as np

import key_direction as prior
import rounded_keys as model
from route_window import trajectories
from test_slope_mixture import examples, policy


class RoundedKeysTest(unittest.TestCase):
    def test_resolution_and_order(self):
        self.assertTrue(set(prior.TEST).isdisjoint(model.TEST))
        for before, after in [(.98, .93), (.93, .98)]:
            keys = trajectories(17, before, after, 2, np.array([72, 90]), durations=(768, 60))
            keys = keys.reshape(-1, 768, 16)
            scores = model.changes(keys)
            np.testing.assert_array_equal(scores[0], prior.key_change(keys))
            np.testing.assert_array_equal(scores[1:3], np.zeros_like(scores[1:3]))
            self.assertTrue(np.all(np.sign(scores[3::2]) == np.sign(after-before)))
            self.assertTrue(np.all(np.sign(scores[-1]) == np.sign(after-before)))
            if before > after:
                np.testing.assert_array_equal(scores[4], np.zeros(8))
                np.testing.assert_array_equal(scores[6] < 0, [0, 0, 1, 1, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            model.changes(keys[:, :2])

    def test_ties_and_loss(self):
        args = examples()
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 1, 0, 1]
        scores = np.zeros((1+2*len(model.BITS), 4))
        scores[0] = [-1, 1, -1, 1]
        scores[3] = scores[0]
        params = 5., 9., policy()[:3], np.ones(3)
        result = model.compare(dest, (*args, gates, scores), *params)
        m = dict(zip(model.METRICS, result.T, strict=True))
        old = prior.compare(dest, (*args, gates, scores[0]), *params)
        np.testing.assert_array_equal(m['b3_after_mismatch'], [1, 0, 1, 0])
        np.testing.assert_allclose(m['b3_after_fallback_vs_143'], -old[:, 0])
        np.testing.assert_allclose(m['b3_before_vs_after'], -m['b3_after_vs_143'])
        np.testing.assert_allclose(m['b3_after_flip_vs_143']+m['b3_after_vs_143'], -old[:, 3])
