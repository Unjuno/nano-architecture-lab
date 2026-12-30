"""Check the marginal-preserving swap, local predictions and independent KKT calculation."""
from itertools import product
import unittest

import numpy as np

from crossed_estimates import MIX, MODES, TEST, controls, draw, metrics, trial
from examples.crossed_prediction import history, predict
from loss_curvature import Curvature, curvature, prediction
from noise_location import Location
from probe_layouts import estimator_covariance
from terminal_cost import quadratic
from tools import verify_crossed_estimates as reference


class TestCrossedEstimates(unittest.TestCase):
    def test_duplicate_and_crossed_marginals(self):
        estimates = draw(range(1700, 1709))
        ratios = controls(estimates)
        np.testing.assert_array_equal(ratios[:, :, :3], estimates)
        np.testing.assert_array_equal(ratios[:, :, 3:5, 0], estimates[:, :, 1:, 0])
        np.testing.assert_array_equal(ratios[:, :, 3:5, 1], estimates[:, ::-1, 1:, 1])
        np.testing.assert_array_equal(ratios[:, :, 5:, 0], estimates[:, :, 1:, 0])
        np.testing.assert_array_equal(ratios[:, :, 5:, 1], .55)
        np.testing.assert_array_equal(controls(estimates[:, ::-1]), ratios[:, ::-1])
        self.assertGreater(abs(ratios[:, :, 1:3, 1]-ratios[:, :, 3:5, 1]).max(), .01)
        self.assertTrue((estimates[:, 0] != estimates[:, 1]).all())

    def test_population_mean_for_raw_quadratic(self):
        for mix in (MIX, (.1, .1, .0, .8), (.17, .18, .23, .42), (.45, 0., 0., .55)):
            for rows, dimension in ((1, 1), (8, 16), (3, 11)):
                delta = (estimator_covariance('D', mix, rows, dimension)
                         -estimator_covariance('F', mix, rows, dimension))
                for wo in (-.8, 0., 1.2):
                    g = Curvature(2., wo, 1.)
                    c, x, k, change = prediction(g, mix[1], mix[3], rows, dimension)
                    overall = np.array([[g.ww, g.wo], [g.wo, g.oo]])
                    self.assertAlmostEqual(c, .5*np.trace(overall @ delta), places=13)
                    self.assertAlmostEqual(x, .5*np.diag(overall) @ np.diag(delta), places=13)
                    self.assertAlmostEqual(k, .5*g.ww*delta[0, 0], places=13)
                    self.assertAlmostEqual(change, wo*delta[1, 0], places=13)

    def test_curvature_by_differencing_exposures(self):
        p = history([1701, 1703], .93)
        for sigma in (.5, 1.):
            v = sigma**2
            w, o = .45*v, .55*v
            model = Location.create(p, v)
            action = model.optima(w)
            g = curvature(model, w, action)

            def exposure(dw, do):
                choice = model.calibrated(w+dw, o+do)
                z = model.direction(choice)
                a = quadratic(z, p.cost.gram)+(choice.gate*choice.response)**2
                return np.stack([a, 1.+choice.gate**2])

            step = 1.e-5
            for first, second, expected in ((step, 0., (g.ww, g.wo)), (0., step, (g.wo, g.oo))):
                diff = (exposure(-first, -second)-exposure(first, second))/(2.*step)
                np.testing.assert_allclose(diff, np.stack(expected), rtol=2.e-7, atol=1.e-8)
            for dw, do in product((.0001, -.0001), repeat=2):
                plus = model.value(model.calibrated(w+dw, o+do), w)
                minus = model.value(model.calibrated(w-dw, o-do), w)
                remainder = .5*(plus+minus)-model.value(action, w)
                np.testing.assert_allclose(remainder, g.quadratic(dw, do), atol=1.e-13, rtol=1.e-5)
            np.testing.assert_allclose(predict(p, sigma), prediction(g, .45*v, .10*v, 8, 16))

    def test_rectangular_difference(self):
        x = draw([1700, 1701, 1702])
        g = Curvature(.2, .15, .6)
        for i in range(3):
            w, o = (x[:, :, i]-[.45, .55]).transpose(2, 0, 1)
            matched = g.quadratic(w, o).mean(1)
            crossed = g.quadratic(w, o[:, ::-1]).mean(1)
            np.testing.assert_allclose(matched-crossed,
                                       .5*g.wo*(w[:, 0]-w[:, 1])*(o[:, 0]-o[:, 1]), atol=1.e-15)

    def test_independent_actions_and_full_hessian(self):
        self.assertEqual(TEST, range(1298400, 1306592))
        self.assertEqual(TEST, reference.SEEDS)
        self.assertEqual(MODES, ('J', 'CU', 'CF', 'CD', 'XF', 'XD', 'KF', 'KD'))
        seeds = range(1700, 1704)
        result = trial(seeds)
        direct = reference.trial(seeds)
        for x, y in zip(result, direct, strict=True):
            np.testing.assert_allclose(x, y, atol=1.e-9, rtol=0.)
        primary, desc = metrics(*result)
        self.assertEqual((len(primary), len(desc)), (128, 311))
        for table, expected in zip((primary, desc), reference.summaries(*direct), strict=True):
            self.assertEqual(list(table), list(expected))
            np.testing.assert_allclose(np.stack(list(table.values())), np.stack(list(expected.values())),
                                       atol=1.e-9, rtol=0.)
        for tag in {key.split(' C')[0] for key in primary if key.endswith(' C')}:
            for suffix in ('', '_adjusted', '_remainder'):
                np.testing.assert_allclose(primary[tag+' I'+suffix],
                                           primary[tag+' C'+suffix]-primary[tag+' X'+suffix],
                                           rtol=0., atol=1.e-15)
        with self.assertRaises(ValueError):
            metrics(result[0][:, :, :, :7], *result[1:])
        result[-1][0, 0, 1, 1] += .1
        with self.assertRaises(ArithmeticError):
            metrics(*result)

    def test_invalid_input(self):
        for x in (np.ones((1, 1, 3, 2)), np.full((2, 2, 3, 2), np.inf)):
            with self.assertRaises(ValueError):
                controls(x)
        for args in ((1., .5, 0, 1), (1., -1., 1, 1), (1., np.nan, 1, 1)):
            with self.assertRaises(ValueError):
                prediction(Curvature(1., 0., 1.), *args)


if __name__ == '__main__':
    unittest.main()
