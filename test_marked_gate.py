import unittest

import numpy as np

import marked_gate as model
from marked_read import ReadPlan
import paired_width


class MarkedGateTest(unittest.TestCase):
    def test_locked_design_and_split(self):
        self.assertGreater(min(model.TEST), max(paired_width.TEST))
        self.assertEqual(len(model.TEST), 8192)
        self.assertEqual(model.LENGTH, 192)
        self.assertEqual(model.LAGS, (1, 8, 32, 128))
        key, value, alpha, beta = model.schedules()
        np.testing.assert_array_equal(np.flatnonzero(key == .93), np.arange(64, 124))
        np.testing.assert_array_equal(np.flatnonzero(value < 0), np.arange(64, 124))
        np.testing.assert_array_equal(np.flatnonzero(beta == 1.), [63])
        self.assertTrue((alpha == .995).all())

    def test_matched_draws_and_chunk_invariance(self):
        key, value, alpha, beta = model.schedules()
        seeds = [4, 9, 31]
        keys, values, noise = model.sample(seeds, key, value, dim=7, value_dim=5)
        for x, corr in ((keys, key), (values[0], value), (values[1], value)):
            np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1., atol=1e-13, rtol=0)
            dots = (x[:, 1:]*x[:, :-1]).sum(2)
            np.testing.assert_allclose(dots, np.broadcast_to(corr[1:], dots.shape), atol=1e-13)
        self.assertFalse(np.array_equal(values[0], values[1]))
        kwargs = dict(corr=value, alpha=alpha, beta=beta)
        full = model.replay(keys, values, noise, **kwargs)
        other = model.replay(keys, values[::-1], noise[::-1], **kwargs)
        np.testing.assert_allclose(full, other, atol=1e-15)
        small = model.replay(*model.sample(seeds[1:], key, value, dim=7, value_dim=5), **kwargs)
        np.testing.assert_allclose(full[1:], small, atol=1e-14)
        self.assertTrue(np.all(full[:, :, 5:6] <= full[:, :, :4]+1e-14))
        self.assertTrue(np.all((full[:, :, 6:] >= 0) & (full[:, :, 6:] <= 1)))

    def test_two_draw_example(self):
        plan = ReadPlan(np.array([[1., 0.]]), np.array([[0., 1.]]), np.array([.4]))
        observed = np.array([[[[1., 0.], [1., 0.]]], [[[0., 1.], [1., 0.]]]])
        truth = np.array([[[1., 0.]], [[1., 0.]]])
        scores = model.score(plan, observed, truth)
        np.testing.assert_allclose(scores[:, 0], [[0., .36, 1., 0., 0., 0., 1., .4, 1.],
                                                  [1., 1.16, 2., 2., 0., 1., 0., .4, 1.]])
        flipped = model.score(plan, observed, -truth)
        np.testing.assert_array_equal(flipped[..., 6:], scores[..., 6:])
        with self.assertRaises(ValueError):
            model.score(plan, observed[:1], truth[:1])

    def test_observation_noise_never_enters_next_state(self):
        key, value, alpha, beta = model.schedules()
        keys, values, noise = model.sample([1, 2], key, value, dim=4, value_dim=3)
        result = model.replay(keys, values, noise, value, alpha, beta)
        noise[:, :, 0] *= 100
        other = model.replay(keys, values, noise, value, alpha, beta)
        np.testing.assert_array_equal(other[:, 1:], result[:, 1:])
        self.assertGreater(abs(other[:, 0]-result[:, 0]).max(), .05)
