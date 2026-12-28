from importlib.util import find_spec
import unittest

import numpy as np

import conditional_write as study
from lab import unit
from trace_read import dot


class ConditionalWriteTest(unittest.TestCase):
    def test_reflecting_the_innovation_interchanges_the_gate(self):
        rng = np.random.default_rng(229)
        previous = unit(rng.normal(size=(100, 16)))
        forecast, z = rng.normal(size=(2, 100, 16))
        tangent = unit(z-dot(previous, z)[:, None]*previous)
        sign = rng.random(100) < .5
        for r in (-.8, -.6, 0., .1, .8):
            xi = np.sqrt(1.-r*r)*tangent
            a, b = r*previous+xi, r*previous-xi
            low = study.signs(previous, a, forecast, sign)
            high = study.signs(previous, b, forecast, sign)
            np.testing.assert_array_equal(low, ~high)
            np.testing.assert_array_equal(low, dot(a, forecast) < r*dot(previous, forecast))
            # Changing the predictable component cannot affect the selected rate.
            np.testing.assert_array_equal(low, study.signs(previous, a, forecast+3.*previous, sign))

    def test_tie_uses_a_fair_external_bit(self):
        prev = np.array([[1., 0.]]*4)
        value = np.array([[.6, .8]]*4)
        bits = np.array([True, False, False, True])
        np.testing.assert_array_equal(study.signs(prev, value, prev, bits), bits)

    def test_no_prior_difference_then_exact_two_part_difference(self):
        x, stats = study.trial(range(460, 469))
        np.testing.assert_array_equal(stats[:, 0, 2], stats[:, 1, 2])
        np.testing.assert_array_equal(x[:, :, 0, :, 0, 7]+x[:, :, 1, :, 0, 7], 1.)
        for j in (0, 1):
            for k in (0, 1):
                data = x[:, j, :, k]
                for lag in range(data.shape[2]):
                    block = data[:, :, lag]
                    total, current, past, _, _ = study.decompose(block)
                    np.testing.assert_allclose(total, current+past, atol=1e-14, rtol=0.)
                    if lag == 0:
                        np.testing.assert_allclose(past, 0., atol=1e-14, rtol=0.)
                    np.testing.assert_allclose(block[:, 0, 0], block[:, 0, 5]+.5*block[:, 0, 6],
                                               atol=1e-14, rtol=0.)
                    np.testing.assert_allclose(block[:, 1, 0], block[:, 1, 5]-.5*block[:, 1, 6],
                                               atol=1e-14, rtol=0.)
        np.testing.assert_allclose(x[:, 0, :, :, 0, 0], x[:, 1, :, :, 0, 0], atol=1e-14, rtol=0.)
        self.assertGreater(abs(x[:, 0, :, :, 1:, 0]-x[:, 1, :, :, 1:, 0]).max(), 1e-3)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent history solution')
    def test_all_contrasts_against_residual_kernel(self):
        from tools import verify_conditional_write as verify
        seeds = range(470, 477)
        original, other = study.trial(seeds), verify.trial(seeds)
        for x, y in zip(original, other, strict=True):
            np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0.)
        estimates = study.metrics(*original)
        self.assertEqual(tuple(map(len, estimates)), (160, 592))
        for first, second in zip(estimates, verify.summaries(*other), strict=True):
            self.assertEqual(list(first), list(second))
            np.testing.assert_allclose(list(first.values()), list(second.values()), atol=1e-12, rtol=0.)
