from importlib.util import find_spec
import unittest

import numpy as np

from lab import unit, write_with_prediction
from routed_memory import ProjectedMemory, RoutedMemory, orthogonal
from tools.verify_projected_memory import trial as streamed
from trace_read import read
import variable_write as study


class VariableWriteTest(unittest.TestCase):
    def test_orthogonal_projected_read_does_not_see_last_update(self):
        rng = np.random.default_rng(224)
        state = rng.normal(size=(12, 4, 6))
        k = unit(rng.normal(size=(12, 4)))
        v = unit(rng.normal(size=(12, 6)))
        noise = .02*rng.normal(size=state.shape)
        q = rng.normal(size=k.shape)
        alpha = rng.random(size=(len(k), 1))
        beta = rng.random(size=(len(k), 1))
        product = rng.normal(size=(len(k), 1))
        new = write_with_prediction(state, k, v, alpha=alpha[..., None], beta=beta[..., None])[0]
        updated = study.propagate(q, k, alpha, beta)+beta*product*k
        p = orthogonal(updated, k)
        np.testing.assert_allclose(p, alpha*orthogonal(q, k), atol=2e-15, rtol=0.)
        np.testing.assert_allclose(read(new+noise, p), read(alpha[..., None]*state+noise, p),
                                   atol=5e-15, rtol=0.)

    def test_all_streams_and_gate_substitutions(self):
        seeds = [46, 278, 13, 64, 929]
        x, interventions = study.trial(seeds)
        np.testing.assert_allclose(streamed(seeds), x[..., [5, 10]], atol=1e-13, rtol=0.)
        np.testing.assert_allclose(x[:, :, 0, 5], x[:, :, 0, 9], atol=1e-14, rtol=0.)
        np.testing.assert_allclose(x[:, 3, :, 5], x[:, 3, :, 2], atol=1e-14, rtol=0.)
        np.testing.assert_allclose(x[:, 4, :, 5], x[:, 4, :, 4], atol=1e-14, rtol=0.)
        # P removes the incoming term after the write. At beta=1 it equals O
        # in exact arithmetic. Normalizing a nearly zero read magnifies roundoff.
        np.testing.assert_allclose(interventions[..., -1, 1], interventions[..., -1, 2],
                                   atol=1e-13, rtol=0.)
        gates = study.schedule(seeds, 'five')
        for j, lag in enumerate(study.LAGS):
            for i, rate in enumerate(gates[:, lag-1]):
                ref = interventions[i, j, study.RATES.index(rate)]
                np.testing.assert_allclose(x[i, 1, j, [2, 3, 4]], ref, atol=1e-14, rtol=0.)

    def test_projection_is_transient_and_includes_the_boundary(self):
        memories = [ProjectedMemory(3, 2, 2), ProjectedMemory(3, 2, 2), RoutedMemory(3, 2, 2)]
        k = np.tile([1., 0.], (3, 1))
        ell = np.tile([.8, .6], (3, 1))
        w = np.tile([.6, -.8], (3, 1))
        for memory in memories:
            memory.step(k, k, alpha=1., beta=1., mark=True)
        rates = np.array([.5, np.nextafter(.75, 0.), .75])
        c, _, j = [m.step(ell, w, alpha=.9, beta=rates, query=i != 1)
                   for i, m in enumerate(memories)]
        np.testing.assert_allclose(c.output[:2], j.output[:2], atol=1e-14, rtol=0.)
        self.assertGreater(abs(j.output[2, 1]), .01)
        self.assertLess(abs(c.output[2, 1]), 1e-14)
        later = [m.step(w, ell, alpha=.9, beta=.5, query=True).output for m in memories]
        for ref in later[1:]:
            np.testing.assert_array_equal(later[0], ref)

    def test_zero_direction_uses_ordinary_output(self):
        k = np.array([[1., 0., 0.]])
        memory = ProjectedMemory(1, 3, 3)
        memory.step(k, k, alpha=.995, beta=1., mark=True)
        result = memory.step(k, k, alpha=.995, beta=.75, query=True)
        self.assertTrue(result.fallback[0])
        np.testing.assert_array_equal(result.output, result.ordinary)

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for triangular solves')
    def test_full_history_matches_all_cells(self):
        from tools import verify_variable_write as check
        seeds = range(341, 347)
        x = study.trial(seeds)
        y = check.trial(seeds)
        for actual, ref in zip(x, y, strict=True):
            np.testing.assert_allclose(actual, ref, rtol=0., atol=1e-12)
        panel = study.metrics(*x)
        self.assertEqual(tuple(map(len, panel)), (105, 815))
        for observed, expected in zip(panel, check.summaries(*y), strict=True):
            self.assertEqual(list(observed), list(expected))
            np.testing.assert_allclose(list(observed.values()), list(expected.values()),
                                       rtol=0., atol=1e-12)
