from importlib.util import find_spec
import unittest

import numpy as np

from lab import step, unit


@unittest.skipUnless(find_spec('scipy'), 'SciPy is optional for independent verification')
class VerifyInnovationTest(unittest.TestCase):
    def test_residual_predictions_include_resets_and_zero_writes(self):
        from tools.verify_innovation import forecasts
        rng = np.random.default_rng(154)
        alpha = np.array([1., .9, 0., .5, 1., .7])
        beta = np.array([.2, 1., .3, 0., 1., .7])
        keys = unit(rng.normal(size=(3*len(alpha), 4))).reshape(3, -1, 4)
        values = rng.normal(size=(2, 3, len(alpha), 7))
        result = forecasts(keys, values, alpha, beta)
        for draw in range(2):
            state = np.zeros((3, 4, 7))
            for j, (a, b) in enumerate(zip(alpha, beta, strict=True)):
                k = keys[:, j]
                x = np.einsum('bi,bij->bj', k, a*state)
                np.testing.assert_allclose(result[draw, :, j], x, atol=2e-14, rtol=0)
                state, _ = step(state, k, values[draw, :, j], k, alpha=a, beta=b)

    def test_independent_proxy_and_control(self):
        import innovation_trace
        from tools import verify_innovation

        seeds = [121, 25, 98, 78]
        direct = innovation_trace.trial(seeds)
        reference = verify_innovation.trial(seeds)
        for a, b in zip(direct, reference, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1e-12)

    def test_products_use_the_incoming_edge_at_the_mark(self):
        from tools.verify_innovation import correlation_column
        x = np.array([[0., .5, -.1, 0., .6]])
        expected = [[-.05, -.1, 1., 0., 0.]]
        np.testing.assert_allclose(correlation_column(x, 2)[..., 0], expected, atol=1e-14)
