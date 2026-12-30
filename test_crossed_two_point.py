"""A certified sign change, independent numerical optima and stable gate endpoints."""
from fractions import Fraction
import math
from pathlib import Path
import unittest

import numpy as np

from examples.crossed_two_point import (O, W, bounds, control, direct, local_threshold, root_bounds,
                                       support)
from loss_curvature import curvature, prediction
from noise_location import Location


class TwoPointTest(unittest.TestCase):
    def test_marginals_and_exact_covariance_contrast(self):
        def moments(layout, mode):
            errors = [(w-W, o-O) for w, o in support(layout, mode)]
            self.assertEqual(sum(x for x, _ in errors), 0)
            self.assertEqual(sum(y for _, y in errors), 0)
            terms = [(x*x, x*y, y*y) for x, y in errors]
            return [sum(c)/len(terms) for c in zip(*terms, strict=True)]

        shift = Fraction(9, 20)*Fraction(1, 10)/256
        for mode in 'CXK':
            d, f = moments('D', mode), moments('F', mode)
            self.assertEqual([a-b for a, b in zip(d, f, strict=True)],
                             [shift, -shift if mode == 'C' else 0, 0])
        for layout in 'FD':
            coupled = support(layout, 'C')
            crossed = support(layout, 'X')
            for k in (0, 1):
                self.assertEqual(sorted(row[k] for row in crossed),
                                 sorted(row[k] for row in coupled*2))

    def test_rational_sign_certificates(self):
        lo, hi = root_bounds('C')
        self.assertTrue(Fraction('0.2929555354') < lo < hi < Fraction('0.2929555355'))
        self.assertLess(hi-lo, Fraction(1, 10**18))
        self.assertLess(hi, Fraction('0.293'))
        self.assertLess(Fraction('0.293'), local_threshold())
        for mode in 'XK':
            a, b, c = bounds(mode)
            self.assertTrue(b < c < 0 and a+b > 0)
            self.assertGreater(root_bounds(mode)[0], 1)
        self.assertLess(direct(.293, 'C'), -4.e-9)
        matrix = control(.293)
        g = curvature(matrix, .45, matrix.optima(.45))
        self.assertGreater(prediction(g, .45, .1, 8, 16)[0], 0.)

    def test_original_solver_and_closed_form(self):
        for weight in (.001, 1./16., .25, .293, .50, .70, .999):
            for mode in 'CXK':
                a, lo, hi = bounds(mode)
                expected = float(a)+float((lo+hi)/2)*math.sqrt(weight)
                self.assertAlmostEqual(direct(weight, mode), expected, places=13)
            model = control(weight)
            mass = 1.+float(W)
            r = math.sqrt(weight*mass*float(O))
            g = curvature(model, .45, model.optima(.45))
            expected = ((2.-1.5*r)/mass**3, r/(2.*mass*mass*.55), r/(2.*mass*.55**2))
            np.testing.assert_allclose(g, expected, rtol=0., atol=1.e-12)

    def test_displayed_exact_gaps_and_bounds(self):
        note = (Path(__file__).resolve().parent/'docs'/'two_point.md').read_text()
        for weight in (1./16., .25, .293, .50):
            cells = [f'{direct(weight, mode)*1.e6:+.6f}' for mode in 'CXK']
            row = '|'+f'{weight:.4f}'+'|'+'|'.join(cells)+'|'
            self.assertIn(row.replace('-', '−'), note)
        for mode in 'CXK':
            a, b, _ = bounds(mode)
            root, _ = root_bounds(mode)
            row = f'|{mode}|{float(a)*1.e6:+.6f}|{float(b)*1.e6:+.6f}|{float(root):.10f}'
            self.assertIn(row.replace('-', '−'), note)

    def test_active_endpoints_have_no_local_output_sensitivity(self):
        # The strict endpoints are outside the interior law used for the reversal.
        for output, endpoint in ((.001, 1.), (5., 0.)):
            model = Location.create(control(.50).model, .45+output)
            optimum = model.optima(.45)
            self.assertEqual(optimum.gate, endpoint)
            g = curvature(model, .45, optimum)
            self.assertEqual(g.wo, 0.)
            self.assertEqual(g.oo, 0.)
            for d in (-.0001, .0001):
                changed = model.calibrated(.45+d, output+d)
                self.assertEqual(changed.gate, endpoint)
                exact = model.value(changed, .45)-model.value(optimum, .45)
                self.assertAlmostEqual(exact, g.quadratic(d, d), places=12)

    def test_invalid_layouts_and_weights(self):
        for weight in (0., 1., -.5, np.nan):
            with self.assertRaises(ValueError):
                control(weight)
        with self.assertRaises(ValueError):
            support('U', 'C')
        with self.assertRaises(ValueError):
            bounds('unknown')


if __name__ == '__main__':
    unittest.main()
