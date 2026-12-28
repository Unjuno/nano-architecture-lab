import csv
from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import length_exchange as study
import projection_limit
import tilt_compare


class LengthExchangeTest(unittest.TestCase):
    def test_swapping_each_component_and_target_projection_identity(self):
        # s1=.4, s2=.6 while p1=1 and p2=-1. Switching the lengths helps by .4.
        parts = study.Components(np.array([[[1., 0.]], [[0., 1.]]]), np.array([[.2], [.6]]),
                                 np.array([[.5], [1.]]), np.zeros((2, 1), dtype=bool))
        target = np.array([[[1., 0.]], [[0., -1.]]])
        lengths, clipped = study.amplitudes(parts, .25)
        np.testing.assert_allclose(lengths[:, 0], [[.4, 1., .2, .6, .4, .4],
                                                  [.6, .2, 1., .4, 1., 1.]])
        np.testing.assert_array_equal(clipped[:, 0], [[0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 1, 1]])
        scores = study.score(parts, target, .25)
        self.assertAlmostEqual(scores[0, 3]-scores[0, 0], -.4)
        self.assertLess(scores[0, -1], 1e-14)

    def test_missing_projection_or_trace_remains_zero(self):
        y = np.stack([np.eye(3)]*6).reshape(2, 3, 3, 3)
        y[1, 1] = 0.
        q = np.stack([np.eye(3)]*2)
        q[0, 0] = 0.
        parts = study.components(y, q)
        amplitudes, _ = study.amplitudes(parts, .7)
        np.testing.assert_array_equal(amplitudes[parts.missing], 0.)
        np.testing.assert_array_equal(amplitudes[0, 1, [2, 3]], 0.)
        np.testing.assert_array_equal(study.score(parts, np.stack([np.eye(3)]*2), .7)[:, -2],
                                      [.5, .5, 0.])
        for value in (0., np.inf, np.nan, -.5):
            with self.assertRaises(ValueError):
                study.amplitudes(parts, value)

    def test_frozen_reference_grid_and_input_checks(self):
        self.assertEqual((len(study.REFERENCE), len(study.TEST)), (4096, 16384))
        self.assertGreater(study.REFERENCE[0], tilt_compare.TEST[-1])
        self.assertGreater(study.TEST[0], study.REFERENCE[-1])
        data = np.random.default_rng(9).random((4096, 4, 2, 4))
        out = io.StringIO()
        study.calibrate(out, data)
        np.testing.assert_allclose(study.load_reference(io.StringIO(out.getvalue())), data.mean(0))
        rows = list(csv.reader(io.StringIO(out.getvalue())))
        rows[1], rows[2] = rows[2], rows[1]
        invalid = io.StringIO()
        csv.writer(invalid).writerows(rows)
        invalid.seek(0)
        with self.assertRaises(ValueError):
            study.load_reference(invalid)

    def test_reproduces_209_and_enforces_additive_decomposition(self):
        seeds = [117, 811, 92]
        actual = study.trial(seeds, np.ones((4, 2, 4)))
        expected = projection_limit.trial(seeds)
        np.testing.assert_allclose(actual[..., 0], expected[..., 2], rtol=0., atol=1e-13)
        np.testing.assert_allclose(actual[..., 3], expected[..., 4], rtol=0., atol=1e-13)
        primary, more = study.metrics(actual)
        self.assertEqual((len(primary), len(more)), (56, 920))
        for name in study.CELLS:
            np.testing.assert_allclose(primary[name+' numerator']+primary[name+' denominator'],
                                       primary[name+' X_minus_E'], rtol=0., atol=1e-14)

    @unittest.skipUnless(find_spec('scipy'), 'independent verification uses SciPy')
    def test_history_reference_with_scalar_loss(self):
        from tools import verify_length_exchange as verifier

        seeds = [39, 48, 12, 53]
        raw = study.trial(seeds)
        dense = verifier.trial(seeds)
        np.testing.assert_allclose(raw, (dense[..., 1]**2).mean(-1), rtol=0., atol=1e-13)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'calibration.csv'
            with path.open('w') as f:
                study.calibrate(f, np.tile(raw, (1024, 1, 1, 1)))
            b = verifier.verify_reference(path, np.tile(dense, (1024, 1, 1, 1, 1, 1)))
        actual = study.trial(seeds, b)
        check = verifier.scores(dense, b)
        np.testing.assert_allclose(actual, check, rtol=0., atol=1e-13)
        for left, right in zip(study.metrics(actual), verifier.summaries(check), strict=True):
            self.assertEqual(list(left), list(right))
            np.testing.assert_allclose(list(left.values()), list(right.values()), atol=1e-13, rtol=0.)
