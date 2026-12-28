from importlib.util import find_spec
import unittest

import numpy as np

from lab import unit
from projected_energy import ProjectedEnergyMemory
import projection_energy as study
from tools.verify_projected_energy import streamed


class ProjectionEnergyTest(unittest.TestCase):
    def test_stream_matches_both_noise_levels(self):
        seeds = [45, 55, 65, 75, 85, 95]
        x, interventions = study.trial(seeds)
        np.testing.assert_allclose(streamed(seeds), x[..., [4, 5, 8]], rtol=0., atol=1e-13)
        # Weak writes never project. Full writes always project.
        np.testing.assert_array_equal(x[:, 3, ..., 4], x[:, 3, ..., 0])
        np.testing.assert_array_equal(x[:, 4, ..., 4], x[:, 4, ..., 1])
        for field in (1, 5, 7):
            self.assertLess(abs(np.ptp(interventions[..., field], axis=-1)).max(), 1e-12)
        np.testing.assert_allclose(interventions[..., 0]-interventions[..., 1],
                                   interventions[..., 2]+interventions[..., 3], rtol=0., atol=1e-14)

    def test_discard_key_after_first_decision_even_without_query(self):
        rng = np.random.default_rng(226)
        left, right = [ProjectedEnergyMemory(7, 4, 5) for _ in range(2)]
        for t in range(8):
            k, v = unit(rng.normal(size=(7, 4))), unit(rng.normal(size=(7, 5)))
            gate = 1. if t == 2 else rng.uniform(.1, 1., size=7)
            x = left.step(k, v, alpha=.99, beta=gate, mark=t == 2, query=t >= 3,
                          noise=rng.normal(size=(7, 4, 5)) if t == 3 else None)
            y = right.step(k, v, alpha=.99, beta=gate, mark=t == 2, query=t >= 4)
            if t == 2:
                self.assertFalse(np.shares_memory(left._pending_key, k))
                k.fill(0.)
            else:
                self.assertIsNone(left._pending_key)
                self.assertIsNone(right._pending_key)
            if t >= 4:
                np.testing.assert_array_equal(x.output, y.output)
                np.testing.assert_array_equal(x.length, y.length)
            np.testing.assert_array_equal(left.state, right.state)

    def test_projected_output_is_constant_at_fixed_history(self):
        memory = ProjectedEnergyMemory(4, 2, 3)
        memory.step([[1., 0.]]*4, [[1., 0., 0.]]*4, alpha=.995, beta=1., mark=True)
        y = memory.step([[.8, .6]]*4, [[-.6, .8, 0.]]*4, alpha=.995, beta=[.5, .75, .90, 1.],
                        query=True)
        self.assertGreater(abs(y.output[0, 1]), .01)
        np.testing.assert_allclose(y.output[1:], [[1., 0., 0.]]*3, atol=1e-14, rtol=0.)

    def test_input_guards_and_zero_projection(self):
        m = ProjectedEnergyMemory(1, 2, 2)
        v = [[1., 0.]]
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.9, beta=1., query=True)
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.9, beta=.75, mark=True)
        m.step(v, v, alpha=.9, beta=1., mark=True)
        unchanged = m.state.copy()
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.9, beta=1., query=True, noise=np.nan)
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.9, beta=1., mark=True)
        np.testing.assert_array_equal(m.state, unchanged)
        out = m.step(v, v, alpha=.9, beta=1., query=True)
        self.assertTrue(out.absent[0])
        np.testing.assert_array_equal(out.output, 0.)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent full-history check')
    def test_all_crossed_losses_and_summaries(self):
        from tools import verify_projection_energy as check
        seeds = range(302, 308)
        x = study.trial(seeds)
        y = check.trial(seeds)
        for actual, expected in zip(x, y, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
        observed = study.metrics(*x)
        self.assertEqual(tuple(map(len, observed)), (166, 1440))
        for actual, expected in zip(observed, check.summaries(*y), strict=True):
            self.assertEqual(list(actual), list(expected))
            np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=0., atol=1e-12)
