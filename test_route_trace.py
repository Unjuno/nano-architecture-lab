import csv
import io
import unittest

import numpy as np

import innovation_trace
from marked_gate import MARK, schedules
import projection_limit
import route_trace as model
from single_trace import SingleTrace
from trace_read import dot


class RouteTraceTest(unittest.TestCase):
    def test_decision_boundaries(self):
        alignment = np.array([.199, .2, .4, .664, .665, .9])
        proxy = np.array([[-.2, -.2, .05, 0., .6, -.3], [.4, .6, -.7, -.5, .3, .1]])
        key, sign = model.decisions(alignment, proxy)
        np.testing.assert_array_equal(key, [[0, 0, 0, 0, 1, 1]]*2)
        np.testing.assert_array_equal(sign, [[0, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]])
        self.assertEqual(len(model.TEST), 32768)
        self.assertGreater(model.TEST[0], projection_limit.TEST[-1])

    def test_select_reuses_storage_and_clears_past_contributions(self):
        t = SingleTrace(2, 2)
        before = t.vector
        k = np.eye(2)
        with self.assertRaises(ValueError):
            model.select(t, k, [True, False])
        t.push(k[::-1], alpha=.7, beta=1., corr=.8)
        t.push(k, alpha=.9, beta=1., corr=-.7, mark=True)
        original = t.vector.copy()
        model.select(t, k, [True, False])
        self.assertIs(t.vector, before)
        np.testing.assert_array_equal(t.vector[0], original[0])
        np.testing.assert_array_equal(t.vector[1], k[1])
        np.testing.assert_array_equal(t.product.ravel(), [1., 0.])
        t.push(k[::-1], alpha=.5, beta=.6, corr=.9)
        np.testing.assert_array_equal(t.vector[1], .5*k[1])

    def test_original_F_and_R_and_paired_exchange(self):
        seeds = [25, 43, 23, 84, 9]
        k, v, noise = model.sample(seeds)
        parameters = np.array([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
        np.testing.assert_allclose(dot(k[:, MARK], k[:, MARK+1]), parameters[:, 0])
        np.testing.assert_allclose(dot(v[0, :, MARK], v[0, :, MARK+1]), 1.6*parameters[:, 1]-.8)
        _, corr, alpha, beta = schedules()
        direct = model.replay(k, v, noise, .5)
        # F and R are independent of the H-only correlation metadata.
        original, _ = innovation_trace.replay(k, v, noise, corr, alpha, beta)
        np.testing.assert_allclose(direct[..., :2], original[..., [0, 2]], atol=1e-13, rtol=0.)
        reversed_panel = model.replay(k, v[::-1], noise[::-1], .5)
        np.testing.assert_array_equal(direct, reversed_panel)
        self.assertLessEqual(direct[..., -1].max(), 1e-12)

    def test_ranges_and_statistics(self):
        data = np.zeros((6, 2, 4, len(model.FIELDS)))
        data[..., :5] = [2., 4., 1., 3., 5.]
        data[:2, :, :, 2] = 1.5
        out = io.StringIO()
        model.ranges(out, data, np.array([.1, .0, .2, .55, .665, .99]))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([r['seeds'] for r in rows], ['2']*6)
        self.assertEqual([r['key_rule'] for r in rows], ['1.5', '1.0', '1.0']*2)
        primary, desc = model.metrics(data)
        self.assertEqual((len(primary), len(desc)), (12, 100))
        np.testing.assert_array_equal(np.column_stack(list(primary.values()))[-1],
                                      [1., 3., -1., 1., -2., 2.]*2)
        with self.assertRaises(ValueError):
            model.ranges(out, data, np.ones(6))

    def test_routing_by_dense_columns(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for independent verification')
        from tools import verify_route_trace

        seeds = [29, 301, 896, 22, 43]
        data, a = model.trial(seeds)
        other, expected_a = verify_route_trace.trial(seeds)
        np.testing.assert_allclose(a, expected_a, rtol=0., atol=1e-13)
        np.testing.assert_allclose(data, other, rtol=0., atol=1e-12)
        np.testing.assert_allclose(np.column_stack(list(model.metrics(data)[0].values())),
                                   verify_route_trace.contrasts(other), rtol=0., atol=1e-12)

    def test_chart_uses_the_same_four_delay_comparison(self):
        from tools import plot_route_trace

        differences, lags = plot_route_trace.values()
        self.assertEqual(differences.shape, (2, 4, 3))
        np.testing.assert_allclose(differences[:, 0, 0], lags.mean(1), rtol=0., atol=2e-11)
        self.assertLess(lags[1, 0], 0.)
        self.assertTrue((lags[1, 1:] > 0.).all())
