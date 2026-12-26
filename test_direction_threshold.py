import csv
import io
import unittest

import numpy as np

import route_threshold as prior
from direction_threshold import METRICS, TEST, TRAIN, compare, events, paths, train
from test_route_threshold import example


class DirectionTest(unittest.TestCase):
    def test_fit(self):
        self.assertTrue(set(TEST).isdisjoint(set(TRAIN) | set(prior.TEST)))
        records = [(3, None), (16, example()), (16, example())]
        *old, up = events(records, with_direction=True)
        for x, y in zip(old, events(records)):
            np.testing.assert_array_equal(x, y)
        _, _, cuts, delta, _ = old
        out = io.StringIO()
        common, increase, decrease = train(out, records)
        self.assertEqual(common, prior.train(io.StringIO(), records))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        for mask, t, row in zip((up, ~up), (increase, decrease), rows[1:3]):
            def risk(x):
                return delta[mask & (cuts <= x)].sum()
            self.assertAlmostEqual(risk(t), min(risk(x) for x in [-1., *cuts[mask]]))
            self.assertEqual(int(row['switched']), (mask & (cuts <= t)).sum())
            self.assertAlmostEqual(float(row['vs_base']),
                                   compare(*example()[1], common, increase, decrease)
                                   [:, METRICS.index(row['direction']+'_vs_base')].sum()
                                   * 2 / (35*prior.COUNT*len(prior.RHOS)*len(prior.AGES)*2))

    def test_direct_loss(self):
        _, (scores, target) = example()
        a, b = paths(scores)
        a[:, :4] = [0., -1., 0., 1.]
        b[:, :4] = [-1., 0., 0., -1.]
        for u, d in ((0., 1.), (-1., .5), (.3, .3), (.7, .12)):
            def loss(x, y):
                use_b = (a < 0) != (b < 0)
                use_b &= abs(a) <= np.where(b < 0, x, y)*(abs(a)+abs(b))
                return np.where(np.where(use_b, b, a) < 0, target, 0.)
            m = dict(zip(METRICS, compare(scores, target, .3, u, d).T))
            for k, ref in [('base', loss(-1., -1.)), ('common', loss(.3, .3)),
                           ('reversed', loss(d, u)), ('average', np.where(a+b < 0, target, 0.))]:
                np.testing.assert_allclose(m['vs_'+k], (loss(u, d)-ref).mean(0), atol=1e-14)
            for k in ('vs_base', 'vs_common', 'common_vs_base'):
                np.testing.assert_allclose(m[k], m['up_'+k]+m['down_'+k], atol=1e-14)
            for direction in ('up_', 'down_'):
                np.testing.assert_allclose(m[direction+'vs_base'],
                                           m[direction+'cost']-m[direction+'benefit'])

    def test_missing_direction(self):
        dest, (scores, target) = example()
        a, b = paths(scores)
        a.fill(1.)
        b.fill(-1.)
        self.assertEqual(train(io.StringIO(), [(16, (dest, (scores, -abs(target))))]),
                         (1., 1., -1.))
