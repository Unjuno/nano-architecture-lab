import unittest

import numpy as np

import pulse_curvature as model
import pulse_groups
from test_slope_mixture import examples


class PulseCurvatureTest(unittest.TestCase):
    def test_direct_loss_and_filter(self):
        p, c, w, u, d, a, b = examples()
        p[0, :] = -12.
        gates = np.array([[2., 1., 2., .5], [1., 1., 2., 2.], [3., 1., 2., 0.]])
        dest = np.zeros((4, 4), int)
        dest[:, 1] = [0, 0, 1, 0]
        dest[:, 2] = [1, 1, 1, 0]
        terms = (p, c, w, u, d, a, b, gates, np.array([-.1, -.1, .1, -.1]))
        params = (5., 9., (1., .7, np.array([.2, .8])), np.ones(3))
        data = model.totals([(1, None), (2, (dest, terms))], *params, with_curve=True)
        x, y = [np.clip(u+t*d, 0., 2.) for t in (5.625, 9.)]

        def loss(r):
            return (w*(a*(x+r*(y-x))-b)**2).sum(-1)

        # Independent finite differences at the endpoints and midpoint.
        total = loss(.75)-loss(1.)
        quadratic = 2*(loss(.75)+loss(1.)-2*loss(.875))
        parts = model.components(data)
        for name, term in [('total', total), ('quadratic', quadratic),
                           ('linear', total-quadratic)]:
            expected = ((p < -11)*term).sum(0)
            np.testing.assert_allclose(parts[name][1, :, 0], expected[:2], atol=1e-13)
            np.testing.assert_equal(parts[name][1, :, 1], [2, 1])
            np.testing.assert_equal(parts[name][[0, 2]], 0)

    def test_seeds(self):
        self.assertGreater(min(model.TEST), max(pulse_groups.TEST))
        self.assertEqual(len(model.TEST), 4096)
