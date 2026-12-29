"""Endpoint cosines, exact safe subspace, spectral bounds, and independent data checks."""
import unittest

import numpy as np

from conditional_mark import ConditionalMark
from conditional_sketch import MomentSketch
from examples.sketch_read import run
from lab import unit
from measured_moments import FIELDS as PRIOR_FIELDS, trial as original
from residual_rank import FIELDS, metrics, trial
from tools import verify_residual_rank as reference


class ResidualRankTest(unittest.TestCase):
    def test_both_cross_moments_and_running_bounds(self):
        rng = np.random.default_rng(828)
        for d, p in ((5, 2), (4, 7)):
            s = rng.normal(size=(3, d, p))
            v = unit(rng.normal(size=(3, p)))
            full = ConditionalMark.mark(s, v)
            sketches = [MomentSketch.mark(s, v, r) for r in (0, 1, 2, d)]
            for i in range(21):
                if i:
                    key = unit(rng.normal(size=(3, d)))
                    r = [1., -1., 1., .75, 0., -.6, 1.][(i-1) % 7]
                    args = dict(alpha=[.995, 1., 0. if i == 12 else .94],
                                beta=[.6, 1., i % 2], corr=[r, -r, .33])
                    full = full.advance(key, **args)
                    sketches = [item.advance(key, **args) for item in sketches]
                for item in sketches:
                    np.testing.assert_allclose(item.cross, full.cross, rtol=0., atol=1.e-12)
                    np.testing.assert_allclose(item.current(), full.moments.recent, rtol=0., atol=1.e-12)
                    f = item.columns()
                    estimate = f @ f.swapaxes(-1, -2)
                    eig = np.linalg.eigvalsh(full.moments.gram-estimate)
                    self.assertGreater(eig.min(), -1.e-11)
                    self.assertLess((eig[:, -1]-item.ceiling).max(), 1.e-11)
                    self.assertLess((eig.sum(-1)-item.mass).max(), 1.e-11)
                    if item is sketches[-1]:
                        np.testing.assert_allclose(estimate, full.moments.gram, atol=1.e-11, rtol=0.)
                        np.testing.assert_allclose(item.coefficient(.3), full.coefficient(.3),
                                                   atol=1.e-10, rtol=0.)

    def test_smaller_solve_and_memory(self):
        rng = np.random.default_rng(829)
        state = rng.normal(size=(1, 5, 16))
        value = unit(rng.normal(size=(1, 16)))
        sketch = MomentSketch.mark(state, value, 2)
        before = sketch.cross.copy()
        state[:] = 0.
        value[:] = 0.
        np.testing.assert_array_equal(sketch.cross, before)
        for _ in range(7):
            sketch = sketch.advance(unit(rng.normal(size=(1, 5))), alpha=.995, beta=.5, corr=.7)
        self.assertEqual(sum(a.size for a in sketch), 5*(2+2)+3)
        observed = rng.normal(size=(1, 5, 16))
        for mode, amount in [('none', 0.), ('trace', sketch.mass[0]/5.), ('upper', sketch.ceiling[0])]:
            f = sketch.columns()[0]
            reference_x = np.linalg.solve(f @ f.T+(.03**2+amount)*np.eye(5), sketch.cross[0])
            estimated = sketch.coefficient(.03, load=mode)
            np.testing.assert_allclose(estimated[0], reference_x, atol=1.e-10, rtol=0.)
            result = sketch.read(observed, .03, load=mode)
            raw = observed[0].T @ reference_x
            np.testing.assert_allclose(result[0], raw/max(1., np.linalg.norm(raw)), atol=1.e-10)

    def test_lower_trace_does_not_guarantee_lower_risk(self):
        a, b, c = run()
        self.assertLess(b[1], a[1])
        self.assertGreater(b[2], a[2])
        self.assertLess(c[2], a[2])

    def test_invalid_arguments(self):
        s = np.zeros((1, 4, 2))
        value = np.array([[1., 0.]])
        for rank in (-1, 5, 1.5, True):
            with self.assertRaises(ValueError):
                MomentSketch.mark(s, value, rank)
        for v in (value*0., value*np.nan, value[0]):
            with self.assertRaises(ValueError):
                MomentSketch.mark(s, v, 2)
        sketch = MomentSketch.mark(s, value, 1)
        k = np.eye(4)[:1]
        for key, a, b, r in ((k*3., 1., 1., .5), (k, .5, 1., 1.1),
                             (k, np.nan, .5, .5), (k, 1., -.1, .5)):
            with self.assertRaises(ValueError):
                sketch.advance(key, alpha=a, beta=b, corr=r)
        with self.assertRaises(ValueError):
            sketch.coefficient(-.01)
        with self.assertRaises(ValueError):
            sketch.coefficient(.1, load='random')
        with self.assertRaises(ValueError):
            sketch.read(s[0], .1)

    def test_summary_and_repeated_arms(self):
        seeds = range(833, 836)
        x = trial(seeds)
        y = reference.trial(seeds)
        np.testing.assert_allclose(x, y, atol=1.e-8, rtol=0.)
        a, b = metrics(x)
        self.assertEqual((len(a), len(b)), (212, 1480))
        for measured, check in zip((a, b), reference.summaries(y), strict=True):
            self.assertEqual(list(measured), list(check))
            np.testing.assert_allclose(np.array(list(measured.values())),
                                       np.array(list(check.values())), atol=1.e-8, rtol=0.)
        first = original(seeds, widths=(16, 256))
        for left, right in [('loss_O', 'OO'), ('loss_X', 'XX'), ('risk_X', 'risk_XX')]:
            np.testing.assert_allclose(x[..., FIELDS.index(left)], first[..., PRIOR_FIELDS.index(right)],
                                       atol=1.e-11, rtol=0.)
        # When all writes are full, the earlier estimated and true-cosine Z are the same.
        np.testing.assert_allclose(x[:, :, 1, ..., FIELDS.index('loss_Z')],
                                   first[:, :, 1, ..., PRIOR_FIELDS.index('Z')], atol=1.e-11, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(x[..., :-1])
