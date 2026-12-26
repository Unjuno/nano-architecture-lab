import unittest

import numpy as np

from lab import step
from power_precision import trial
from streaming_power import MeanPower, QueryPower, means
from value_power import evaluate


class StreamingPowerTest(unittest.TestCase):
    def test_general_gates_and_nonorthogonal_keys(self):
        rng = np.random.default_rng(39)
        keys = rng.normal(size=(3, 51, 5))
        keys /= np.linalg.norm(keys, axis=2, keepdims=True)
        state = np.zeros((3, 5, 51))
        tracker = MeanPower(keys[:, 0])
        for n in range(51):
            a, b = (1., 1.) if n == 0 else (rng.uniform(.7, 1.), rng.random())
            k = keys[:, n]
            state, _ = step(state, k, np.eye(51)[n], k, alpha=a, beta=b)
            if n:
                result = tracker.push(k, alpha=a, beta=b)
                if n == 1:
                    self.assertIsNone(result)
                else:
                    direct = ((keys[:, 1:n] @ state)**2).sum(2).mean(1)
                    np.testing.assert_allclose(result, direct, atol=1e-14)
            np.testing.assert_allclose(tracker.c, state @ state.transpose(0, 2, 1), atol=1e-14)
        self.assertEqual(tracker.queries.shape, (3, 5, 5))

    def test_query_order_and_nonorthogonal_values(self):
        tracker = QueryPower(1, 2)
        state = np.array([[[1., 2.], [3., 4.]]])
        with self.assertRaises(ValueError):
            tracker.read(state)
        tracker.add(np.array([[1., 0.]]))
        self.assertEqual(tracker.read(state)[0], 5.)
        tracker.add(np.array([[0., 1.]]))
        self.assertEqual(tracker.read(state)[0], 15.)

    def test_short_stream(self):
        with self.assertRaises(ValueError):
            list(means(np.ones((2, 2, 1)), (1,)))

    def test_replay(self):
        y = trial(5, 10, .91, .1, 39200, 7)
        self.assertEqual(y[0, 0], 24*7)
        self.assertGreater(y[0, 1], 0)
        self.assertLess(y[0, 2], 1e-13)
        np.testing.assert_array_equal(y[0, 3:7], 0.)

    def test_actual_vs_proxy_loss(self):
        g = np.array([[.5, 1.]])
        read = np.array([[[.8, 0.], [1., 0.]]])
        target = np.array([[[.6, .8], [1., 0.]]])
        p = (read**2).sum(2)
        s = (read*target).sum(2)
        y = evaluate(g, np.array([False]), np.array([True]), np.ones(1), p, s,
                     np.array([.64]), np.array([.8]))

        def loss(scale):
            gate = np.minimum(1., scale*g)
            return (((read*gate[:, :, None]-target)**2).sum(2)+.03**2*gate**2).mean()

        self.assertAlmostEqual(y[4], loss(1.19)-loss(1.))
        self.assertEqual(y[3], 1.)
