import csv
from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from energy_read import compact_read
from lab import unit
import projection_limit
import route_trace
import tilt_compare as model
from tilt_read import basis, moment_step, observation_step, tilt_read


class TiltTest(unittest.TestCase):
    def test_perpendicular_correction_and_first_variation(self):
        rng = np.random.default_rng(33)
        y = rng.normal(size=(6, 5, 9))
        q = unit(rng.normal(size=y.shape[:2]))
        matrix = y @ y.transpose(0, 2, 1)
        delta = observation_step(y, q)
        np.testing.assert_allclose(delta, moment_step(matrix, q), atol=1e-14, rtol=0.)
        np.testing.assert_allclose((delta*q).sum(1), 0., atol=1e-14)
        parts = (matrix @ q[..., None])[..., 0]
        residual = parts-q*(q*parts).sum(1)[:, None]
        expected = -2*(residual*delta).sum(1)

        def power(x):
            v = unit(q-x*delta)
            return np.sum((v[:, None, :] @ y)**2, axis=(1, 2))

        self.assertTrue((expected < 0).all())
        np.testing.assert_allclose((power(1e-5)-power(-1e-5))/2e-5, expected,
                                   atol=2e-9, rtol=1e-8)

    def test_isotropic_zero_and_missing_cases(self):
        y = np.array([np.eye(2), np.eye(2), np.zeros((2, 2)), np.diag([1., 0.])])
        q = np.array([[.4, -.3], [0., 0.], [1., 0.], [0., 1.]])
        expected = compact_read(y, q)
        actual = tilt_read(y, q, 1.5)
        np.testing.assert_allclose(actual.adjusted, expected.output, atol=1e-14)
        np.testing.assert_allclose(actual.fixed, expected.output, atol=1e-14)
        np.testing.assert_array_equal(actual.absent, [False, True, True, True])
        with self.assertRaises(ValueError):
            tilt_read(y, q, np.nan)

    def test_length_and_orthogonal_coordinate_changes(self):
        rng = np.random.default_rng(97)
        y = rng.normal(size=(12, 7, 3))
        q = rng.normal(size=(12, 7))
        result = tilt_read(y, q, .25)
        initial = basis(y, q)
        np.testing.assert_array_equal(initial.output, compact_read(y, q).output)
        np.testing.assert_allclose(np.linalg.norm(result.fixed, axis=1), initial.length, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(result.adjusted, axis=1), result.adjusted_length)
        self.assertTrue((result.adjusted_length <= 1.).all())
        a, b = (np.linalg.qr(rng.normal(size=(k, k)))[0] for k in (7, 3))
        other = tilt_read(a @ y @ b, q @ a.T, .25)
        np.testing.assert_allclose(other.fixed, result.fixed @ b, atol=1e-14)
        np.testing.assert_allclose(other.adjusted, result.adjusted @ b, atol=1e-14)

    def test_grid_ties_and_bad_tuning_table(self):
        self.assertGreater(model.TUNE[0], route_trace.TEST[-1])
        self.assertGreater(model.TEST[0], model.TUNE[-1])
        self.assertEqual((len(model.TUNE), len(model.TEST)), (4096, 16384))
        # A zero coefficient is a reported baseline, not a candidate. Use the smaller tied step.
        data = np.zeros((len(model.TUNE), 4, 2, 4, len(model.GRID)))
        data[..., 1:] = 1.
        out = io.StringIO()
        self.assertEqual(model.tune(out, data), 1/32)
        self.assertEqual(model.selected(io.StringIO(out.getvalue())), 1/32)
        rows = list(csv.reader(io.StringIO(out.getvalue())))
        rows[2][-1], rows[3][-1] = '0', '1'
        bad = io.StringIO()
        csv.writer(bad).writerows(rows)
        bad.seek(0)
        with self.assertRaises(ValueError):
            model.selected(bad)

    def test_replicates_209_and_separates_tuning(self):
        seeds = [15, 91, 803]
        trial = model.trial(seeds, .5)
        search = model.trial(seeds)
        reference = projection_limit.trial(seeds)
        for i, j in ((0, 2), (6, 6)):
            np.testing.assert_allclose(trial[..., i], reference[..., j], atol=2e-14, rtol=0.)
        np.testing.assert_array_equal(trial[..., 0], search[..., 0])
        np.testing.assert_array_equal(trial[..., 1], search[..., model.GRID.index(.5)])
        primary, more = model.metrics(trial)
        self.assertEqual((len(primary), len(more)), (56, 720))
        with self.assertRaises(ValueError):
            model.metrics(search)

    @unittest.skipUnless(find_spec('scipy'), 'independent verification uses SciPy')
    def test_explicit_second_moment_and_history_reference(self):
        from tools import verify_tilt

        seeds = [31, 50, 617, 52]
        tune = model.trial(seeds)
        dense = verify_tilt.trial(seeds)
        np.testing.assert_allclose(tune, dense, rtol=0., atol=1e-12)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.csv'
            with path.open('w') as out:
                x = model.tune(out, tune)
            self.assertEqual(x, verify_tilt.verify_tuning(path, dense))
        actual = model.trial(seeds, x)
        other = verify_tilt.trial(seeds, x)
        np.testing.assert_allclose(actual, other, rtol=0., atol=1e-12)
        for saved, check in zip(model.metrics(actual), verify_tilt.summaries(other), strict=True):
            self.assertEqual(list(saved), list(check))
            np.testing.assert_allclose(list(saved.values()), list(check.values()),
                                       rtol=0., atol=1e-12)
