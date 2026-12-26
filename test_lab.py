import unittest

import numpy as np

from lab import sample, step, trial


class DeltaTests(unittest.TestCase):
    def test_partial_update(self):
        a, b, u, v, *_ = sample(1, .5, batch=4)
        state = a[:, :, None] * u[:, None, :]
        updated, out = step(state, b, v, b, alpha=.4, beta=.3, gate=.6)
        for i in range(len(a)):
            prior = .4 * state[i]
            expected = prior + .3 * np.outer(b[i], v[i] - b[i] @ prior)
            np.testing.assert_allclose(updated[i], expected, atol=1e-14)
            np.testing.assert_allclose(out[i], .6 * b[i] @ expected, atol=1e-14)

    def test_gate_isolation(self):
        data = sample(2, .9)
        open_read = trial(data, 1, 1, 0, 0)
        closed = trial(data, 1, 1, 1, 0)
        np.testing.assert_array_equal(open_read[:, :2], closed[:, :2])
        np.testing.assert_allclose(open_read[:, 2], 1.)
        self.assertEqual(closed[:, 2].max(), 0.)
        self.assertGreater(trial(data, 1, 0, 1, 0)[:, 1].mean(), 1.)
        self.assertLess(closed[:, 1].max(), 1e-25)

    def test_retention(self):
        data = sample(3, 0.)
        self.assertLess(trial(data, 1, 1, 1, 0).max(), 1e-25)
        np.testing.assert_allclose(trial(data, 0, 1, 1, 0)[:, 0], 1.)

    def test_readout_and_noise(self):
        for rho in (0., .9, .99, .9999):
            data = sample(4, rho)
            self.assertLess(trial(data, 1, 1, 1, 1).max(), 1e-20)
            noisy = trial(data, 1, 1, 1, 1, .03)
            np.testing.assert_allclose(noisy[:, 0], .03**2 / (1 - rho**2))
            regularized = trial(data, 1, 1, 1, 1, .03, .03)
            self.assertLess(regularized[:, 0].mean(), noisy[:, 0].mean())


if __name__ == '__main__':
    unittest.main()
