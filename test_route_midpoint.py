import io
import unittest

import numpy as np

import clipped_threshold
import direction_threshold as prior
import route_midpoint as model
from test_route_threshold import example


class RouteMidpointTest(unittest.TestCase):
    def test_frozen(self):
        self.assertTrue(set(model.TEST).isdisjoint(clipped_threshold.TEST))
        with open('direction_cuts.csv') as f:
            self.assertEqual(model.read_cuts(f), (.024417222203828276, .11193687772237351))
        for row in ('', 'all,down,nan', 'all,up,1\nall,down,1'):
            with self.assertRaises(ValueError):
                model.read_cuts(io.StringIO('sample,direction,threshold\nall,up,0\n'+row))

    def test_vector_loss(self):
        dest, (scores, _) = example()
        a, b = model.paths(scores)
        a[:, :4] = [0., -1., 0., 1.]
        b[:, :4] = [-1., 0., 0., -1.]
        rng = np.random.default_rng(88824)
        residual, correction = rng.normal(size=(2, *a.shape, 5))
        linear = 2*(residual*correction).sum(-1)
        q = (correction**2).sum(-1)
        def output(t):
            return residual+np.asarray(t)[..., None]*correction
        def loss(z):
            return (z*z).sum(-1)
        x, y = (output(np.where(s < 0, 1.5, .75)) for s in (a, b))
        middle = loss((x+y)/2)
        target = loss(output(1.5))-loss(output(.75))
        for cuts in ((.25, .8), (-1., -1.), (1., 1.)):
            m = dict(zip(model.METRICS, model.compare(scores, linear, q, cuts).T))
            route = prior.compare(scores, target, .1, *cuts)[:, prior.METRICS.index('vs_base')]
            base = (middle-loss(x)).mean(0)
            for key, ref in [('vs_base', base), ('vs_direction', base-route),
                             ('vs_matched', (middle-loss(y)).mean(0)),
                             ('vs_random', (middle-(loss(x)+loss(y))/2).mean(0)),
                             ('vs_base', m['up_vs_base']+m['down_vs_base'])]:
                np.testing.assert_allclose(m[key], ref, atol=1e-13)
            np.testing.assert_array_equal(m['disagree'], m['up_split']+m['down_split'])
            np.testing.assert_array_equal(model.aggregate(4, None, cuts), 0.)
