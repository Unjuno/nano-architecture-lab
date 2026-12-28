from importlib.util import find_spec
import io
from pathlib import Path
import unittest

import numpy as np

import alignment_gain
from lab import unit
import length_exchange
from marked_gate import LAGS
import tilt_compare
import timed_compare as model
from timed_read import rotate_at, timed_read

ROOT = Path(__file__).resolve().parent


def calibration():
    with (ROOT / 'length_reference.csv').open() as source:
        b = model.load_reference(source)
    with (ROOT / 'length_exchange.csv').open() as source:
        k = model.load_lengths(source)
    return b, k


class TimedCompareTest(unittest.TestCase):
    def test_schedule_and_seeds(self):
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(model.TEST[0], alignment_gain.TEST[-1])
        for beta in (.5, 1.):
            for sigma in (.03, .30):
                expected = [True, False, False, False] if (beta, sigma) == (.5, .30) else [True]*3+[False]
                self.assertEqual([rotate_at(t, beta, sigma) for t in LAGS], expected)
        for unknown in ((3, .5, .03), (1, .4, .03), (128, 1., .12)):
            with self.assertRaises(ValueError):
                rotate_at(*unknown)

    def test_reproduces_margin_methods(self):
        seeds = [103, 19, 716]
        b, k = calibration()
        scores = model.trial(seeds, b, k)
        tilt = tilt_compare.trial(seeds, .25)
        exchange = length_exchange.trial(seeds, b)
        np.testing.assert_allclose(scores[..., :2], tilt[..., :2], rtol=0., atol=1e-13)
        np.testing.assert_allclose(scores[..., [0, 2]], exchange[..., [0, 4]], rtol=0., atol=1e-13)
        self.assertLess(scores[..., -1].max(), 1e-13)
        np.testing.assert_array_equal(scores[..., 0, 5], scores[..., 0, 3])
        np.testing.assert_array_equal(scores[..., -1, 5], scores[..., -1, 2])
        np.testing.assert_array_equal(scores[:, :2, 1, 1:, 5], scores[:, :2, 1, 1:, 2])

    def test_direct_read_matches_scoring_and_never_needs_target(self):
        rng = np.random.default_rng(79)
        y = rng.normal(size=(2, 7, 4, 6))
        trace = rng.normal(size=(2, 7, 4))
        target = unit(rng.normal(size=(2, 7, 6)))
        for lag in (1, 8):
            actual = timed_read(y, trace, 5., lag=lag, beta=.5, sigma=.30)
            panel = model.score(y, trace, target, 5., .4, lag == 1)
            loss = np.sum((actual.output-target)**2, axis=-1).mean(0)
            np.testing.assert_allclose(loss, panel[:, 5], rtol=0., atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(actual.output, axis=-1), actual.length)
            np.testing.assert_allclose(actual.length, np.minimum(1., np.linalg.norm(trace, axis=-1)/np.sqrt(5.)))
            self.assertFalse(actual.absent.any())

    def test_zero_signal_invalid_energy_and_malformed_table(self):
        y = np.eye(3)[None, ...]
        trace = y[:, 1]
        for obs, q in ((y*0., trace), (y, trace*0.)):
            out = timed_read(obs, q, 1., lag=1, beta=.5, sigma=.03)
            self.assertTrue(out.absent.all())
            np.testing.assert_array_equal(out.output, 0.)
            np.testing.assert_array_equal(out.length, 0.)
            scores = model.score(obs[None], q[None], trace[None], 1., .6, True)
            np.testing.assert_array_equal(scores[0, :8], 1.)
        for b in (0., np.nan, np.inf, -1.):
            with self.assertRaises(ValueError):
                timed_read(y, trace, b, lag=1, beta=.5, sigma=.03)
        with self.assertRaises(ValueError):
            model.load_lengths(io.StringIO('metric,scope,mean,seeds\n'))
        data = (ROOT / 'length_exchange.csv').read_text()
        for corrupted in (data.replace('lag=1,F_length', 'lag=0,F_length', 1),
                          data.replace('lag=8,F_length,16384,', 'lag=8,F_length,2,', 1)):
            with self.assertRaises(ValueError):
                model.load_lengths(io.StringIO(corrupted))

    @unittest.skipUnless(find_spec('scipy'), 'requires SciPy for the independent history solve')
    def test_independent_matrices_and_scalar_losses(self):
        from tools import verify_timed_compare as verify
        seeds = [31, 177, 96, 612, 89]
        data = model.trial(seeds, *calibration())
        expected = verify.summaries(verify.features(seeds))
        groups = model.metrics(data)
        self.assertEqual(tuple(map(len, groups)), (88, 600))
        for actual, check in zip(groups, expected, strict=True):
            self.assertEqual(list(actual), list(check))
            np.testing.assert_allclose(np.array(list(actual.values())), np.array(list(check.values())),
                                       rtol=0., atol=1e-13)
