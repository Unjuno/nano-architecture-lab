import io
import unittest

import numpy as np

import fit_top_gain as prior
import saturated_midpoint as model
from test_fit_top_gain import cases


class SaturatedMidpointTest(unittest.TestCase):
    def test_frozen(self):
        for ids in (prior.TRAIN, prior.TEST):
            self.assertTrue(set(model.TEST).isdisjoint(ids))
        with open('top_fit.csv') as stream:
            self.assertEqual(model.read_high(stream), 15.69823872124776)
        for value in ('nan', 'inf', '-1', '9\ntop,all,7'):
            with self.assertRaises(ValueError):
                model.read_high(io.StringIO('group,sample,scale\ntop,all,'+value))
        with self.assertRaises(ValueError):
            model.compare(*cases(), scale=5., high=5.)
        with self.assertRaises(ValueError):
            model.report(io.StringIO(), [], 5., 9.)

    def test_direct_outputs(self):
        args = cases()
        pred, _, w, u, d, _, b = args
        m = dict(zip(model.METRICS, model.compare(*args, scale=5., high=9.).T, strict=True))
        route = pred <= -10.
        left = np.clip(u+5.625*d, 0., 2.)
        right = np.clip(u+9.*d, 0., 2.)
        mid = np.clip(u+7.3125*d, 0., 2.)
        output = (left+right)/2

        def loss(x):
            return (route*(w*(x-b)**2).sum(-1)).mean(0)

        for key, x, y in [('mid_vs_low', mid, left), ('mid_vs_high', mid, right),
                          ('mid_vs_output', mid, output), ('output_vs_low', output, left),
                          ('output_vs_high', output, right), ('high_vs_low', right, left)]:
            np.testing.assert_allclose(m[key], loss(x)-loss(y), atol=1e-14)
        np.testing.assert_allclose(m['curvature_gain'], (loss(left)+loss(right))/2-loss(output))
        np.testing.assert_array_equal(m['changed'], [.5, 1., 0., 0.])
        for key in ('low', 'high'):
            np.testing.assert_allclose(m['changed_vs_'+key]+m['unchanged_vs_'+key],
                                       m['mid_vs_'+key])
        np.testing.assert_allclose(m['order_cost']-m['order_benefit'], m['mid_vs_output'])

    def test_zero_weight_and_common_plateau(self):
        args = cases()
        args[2][0] = 0.
        args[4][1] = .19
        m = dict(zip(model.METRICS, model.compare(*args, scale=5., high=9.).T, strict=True))
        np.testing.assert_array_equal(m['high_clipped'], [0., 1., 0., 0.])
        for key in ('changed', 'mid_vs_output'):
            np.testing.assert_array_equal(m[key], np.zeros(4))
        self.assertEqual(m['high_vs_low'][1], 0.)

    def test_paired_aggregation_matches_prior(self):
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 0] = [0, 0, 1, 1]
        dest[:, 2] = [0, 0, 1, 0]
        record = dest, cases()
        data = model.aggregate(3, record, 5., 9.)
        baseline = prior.aggregate(3, record, 5., (9., 6.))
        m = dict(zip(model.METRICS, np.moveaxis(data, -1, 0), strict=True))
        np.testing.assert_allclose(m['high_vs_low'], baseline[..., prior.METRICS.index('vs_125')])
        np.testing.assert_allclose(m['output_vs_low']+m['output_vs_high'], -2*m['curvature_gain'])
        np.testing.assert_array_equal(data[2], model.aggregate(1, None, 5., 9.)[0])
