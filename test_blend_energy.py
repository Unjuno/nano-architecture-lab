from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import blend_energy as study
from blended_read import BlendedMemory, coefficients, convex, fit, load, lookup, mix
from lab import unit
from trace_read import dot


class BlendTest(unittest.TestCase):
    def test_weight_and_loss(self):
        rng = np.random.default_rng(230)
        u, z, target = unit(rng.normal(size=(3, 100, 16)))
        r, d = coefficients(u, z, target)
        w = fit(r.mean(), d.mean())
        self.assertTrue(0. < w < 1.)

        def losses(weight):
            e = convex(u, z, weight)-target
            return dot(e, e)

        for b in [0., 1., .5, w, rng.uniform(size=100)]:
            np.testing.assert_allclose(losses(b), losses(0.)-2*b*r+b**2*d, atol=1e-14, rtol=0.)
        for b in [0., 1., w-.001, w+.001]:
            self.assertLess(losses(w).mean(), losses(b).mean())
        self.assertEqual([fit(x, .1) for x in (-.01, .025, .2)], [0., .25, 1.])
        self.assertEqual(fit(1e-9, 1e-12), .5)
        self.assertEqual(fit(0., 0.), .5)
        for args in [(0., -.1), (np.nan, 1.), (1., np.inf)]:
            with self.assertRaises(ValueError):
                fit(*args)
        for x in [np.nan, -.01, 1.01]:
            with self.assertRaises(ValueError):
                convex(u, z, x)

    def test_empty_one_or_both_inputs(self):
        q = np.array([[1., 0.], [0., 0.]])
        k = np.array([[1., 0.], [0., 1.]])
        result = mix(np.array([np.eye(2)]*2), q, k, .3)
        np.testing.assert_allclose(result.output, .7*q, rtol=0., atol=1e-15)
        np.testing.assert_array_equal(result.absent_original, [False, True])
        np.testing.assert_array_equal(result.absent_projected, True)

    def test_table_round_trip(self):
        data = study.calibration(range(500, 580))
        with TemporaryDirectory() as folder:
            f = Path(folder)/'table.csv'
            with f.open('w', newline='') as stream:
                table = study.reference(data, stream)
            self.assertEqual(len(table), 110)
            self.assertEqual(table, load(f))
            data = f.read_text()
            f.write_text(data+data.splitlines()[1]+'\n')
            with self.assertRaises(ValueError):
                load(f)
        for dtype in [float, np.float32]:
            got = lookup(table, dtype(.03), np.array([.9, .99], dtype=dtype), 1)
            np.testing.assert_array_equal(got, [table[.03, b, '1'] for b in (.9, .99)])

    def test_out_of_table_failure_leaves_memory_intact(self):
        v = [[1., 0.]]
        table = {(.3, 1., '1'): .2, (.3, .5, '1'): np.nan}
        m = BlendedMemory(1, 2, 2, table=table, sigma=.3)
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.99, beta=1., query=True)
        m.step(v, v, alpha=.99, beta=1., mark=True)
        old = m.state.copy()
        for gate in [.75, .5]:
            with self.assertRaises(ValueError):
                m.step(v, v, alpha=.99, beta=gate, query=True)
        with self.assertRaises(ValueError):
            m.step(v, v, alpha=.99, beta=1., query=True, noise=np.nan)
        self.assertEqual(m.lag, 0)
        np.testing.assert_array_equal(m.state, old)
        x = m.step(v, v, alpha=.99, beta=1., query=True)
        np.testing.assert_array_equal(x.weight, [.2])
        y = m.step(v, v, alpha=.99, beta=.8, query=False)
        self.assertIsNone(y)
        self.assertEqual(m.lag, 2)

    def test_single_trace_matches_both_weight_tables_on_skipped_steps(self):
        table = study.reference(study.calibration(range(500, 580)))
        seeds = range(590, 595)
        n = len(seeds)
        data = study.inputs(seeds)
        k, v, noise = data
        rates = study.schedule(seeds, 'five')
        rows = list(study.stream(data, rates, study.coins(seeds), 'five'))
        for timed in [False, True]:
            m = BlendedMemory(n*2, 16, 16, table=table, sigma=.03, timed=timed)
            for i in range(k.shape[1]):
                lag = i-study.MARK
                query = lag in (1, 4, 32, 128)
                jitter = .03*noise[:, :, study.LAGS.index(lag)].reshape(n*2, 16, 16) if query else None
                b = np.tile(rates[:, lag-1], 2) if lag > 0 else 1. if lag == 0 else .5
                z = m.step(np.tile(k[:, i], (2, 1)), v[:, :, i].reshape(n*2, 16),
                           alpha=.995, beta=b, mark=lag == 0, noise=jitter, query=query)
                if query:
                    row = next(row for row in rows if row[:2] == (lag, .03))
                    actual = ((z.output-row[-1])**2).sum(1)
                    expected = study.evaluate(row, table)[:, 5 if timed else 4]
                    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0.)
                    self.assertTrue((np.linalg.norm(z.output, axis=1) <= 1.+1e-14).all())

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for independent full-history calculation')
    def test_complete_grid_against_history(self):
        from tools import verify_blend_energy as other
        fit_seeds, seeds = range(500, 580), range(590, 596)
        a = study.calibration(fit_seeds)
        b = other.trial(fit_seeds)
        np.testing.assert_allclose(a, b, rtol=0., atol=1e-12)
        left, right = study.reference(a), other.fit_table(b)[0]
        self.assertEqual(list(left), list(right))
        np.testing.assert_allclose(list(left.values()), list(right.values()), atol=1e-9, rtol=0.)
        first, second = study.trial(seeds, left), other.trial(seeds, right)
        np.testing.assert_allclose(first, second, rtol=0., atol=1e-9)
        metrics = study.metrics(first)
        self.assertEqual(tuple(map(len, metrics)), (196, 420))
        for x, y in zip(metrics, other.summaries(second), strict=True):
            self.assertEqual(list(x), list(y))
            np.testing.assert_allclose(list(x.values()), list(y.values()), atol=1e-9, rtol=0.)
