from importlib.util import find_spec
import unittest

import numpy as np

from lab import unit, write_with_prediction
import length_exchange
import route_timing as timing
import route_trace


class RouteTimingTest(unittest.TestCase):
    def test_direct_first_write_term_disappears_only_when_full(self):
        rng = np.random.default_rng(23)
        d, p = 9, 11
        marked, key = (unit(rng.normal(size=(11, d))) for _ in range(2))
        state = rng.normal(size=(11, d, p))
        v1, v2 = (unit(rng.normal(size=(11, p))) for _ in range(2))
        for rate in (.5, 1.):
            direction = timing.first_direction(marked, key, .995, rate)
            y = [write_with_prediction(state, key, v, alpha=.995, beta=rate)[0] for v in (v1, v2)]
            actual = (direction[:, None, :] @ (y[0]-y[1]))[:, 0]
            expected = (.995*rate*(1-rate)*(marked*key).sum(1))[:, None]*(v1-v2)
            np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)
            if rate == .5:
                self.assertGreater(np.max(abs(actual)), .01)

    def test_diagonal_conditions_repeat_the_210_program(self):
        self.assertGreater(timing.TEST[0], length_exchange.TEST[-1])
        self.assertEqual(len(timing.TEST), 32768)
        seeds = [13, 63, 144]
        original, _ = route_trace.trial(seeds)
        data = timing.trial(seeds)
        np.testing.assert_array_equal(data[:, [0, 3], :, :3], original[..., [0, 1, 3]])
        np.testing.assert_array_equal(data[:, [0, 2], 0], data[:, [1, 3], 0])
        np.testing.assert_array_equal(data[:, :2, :, 3], data[:, :2, :, 2])
        np.testing.assert_array_equal(data[:, 2:, 0, 3], data[:, 2:, 0, 0])
        np.testing.assert_array_equal(data[:, 2:, 1:, 3], data[:, 2:, 1:, 2])
        self.assertEqual(tuple(map(len, timing.metrics(data))), (23, 96))

    def test_interaction_signs(self):
        data = np.zeros((2, 4, 4, 4))
        data[:, :, 1:, 0] = np.array([3., 2., 5., 8.])[:, None]
        results, _ = timing.metrics(data)
        np.testing.assert_array_equal(results['late_first_write_effect'], [4., 4.])
        np.testing.assert_array_equal(results['late_later_write_effect'], [1., 1.])
        np.testing.assert_array_equal(results['late_interaction'], [4., 4.])

    @unittest.skipUnless(find_spec('scipy'), 'independent verification uses SciPy')
    def test_independent_full_history(self):
        from tools import verify_route_timing

        seeds = [3, 11, 56, 71]
        data = timing.trial(seeds)
        dense = verify_route_timing.trial(seeds)
        np.testing.assert_allclose(data, dense, rtol=0., atol=1e-12)
        for result, reference in zip(timing.metrics(data), verify_route_timing.summaries(dense),
                                     strict=True):
            self.assertEqual(list(result), list(reference))
            np.testing.assert_allclose(list(result.values()), list(reference.values()),
                                       rtol=0., atol=1e-12)
