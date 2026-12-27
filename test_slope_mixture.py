import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import output_mixture as prior
import slope_mixture as model
from test_output_mixture import blocks


def examples():
    terms = blocks()
    terms[0][:] = [[-11., -12., -13., -4.], [-12., -10., -7., 1.]]
    return terms


def policy():
    return model.Policy(1., .7, np.array([.2, .9]), np.array([.6, 1.]),
                        np.array([[.1, .4], [.8, 1.]]))


class SlopeTest(unittest.TestCase):
    def test_direct_outputs_and_exchange(self):
        terms = examples()
        p, _, w, u, d, a, b = terms
        rule = policy()
        m = dict(zip(model.METRICS, model.compare(np.zeros((4, 4), int), *terms,
                                                 scale=5., high=9., policy=rule).T, strict=True))
        top = p <= -10
        steep = (p < -11).astype(int)[..., None]
        swapped = np.array([[1, 0, 1, 0], [0, 1, 0, 0]])[..., None]
        left = np.clip(u+5.625*d, 0., 2.)
        right = np.clip(u+9*d, 0., 2.)
        clipped = (right != u+9*d).astype(int)

        def risk(r):
            x = left*(1-r)+right*r
            return (top*(w*(a*x-b)**2).sum(-1)).mean(0)

        slope = risk(rule.slope[steep])
        cross = risk(rule.cross[steep, clipped])
        # Enumerate both three-cycles for draw 0 and the single swap for draw 1.
        cycle_a = np.array([[1, 1, 0, 0], [0, 1, 0, 0]])[..., None]
        cycle_b = np.array([[1, 0, 1, 0], [0, 1, 0, 0]])[..., None]
        other = (risk(rule.slope[cycle_a])+risk(rule.slope[cycle_b]))/2
        expected = {'slope_vs_other': slope-other,
                    'slope_vs_shared': slope-risk(rule.shared),
                    'slope_vs_swap': slope-risk(rule.slope[swapped]),
                    'cross_vs_slope': cross-slope, 'cross_vs_clip': cross-risk(rule.clip[clipped]),
                    'cross_vs_swap': cross-risk(rule.cross[swapped, clipped]),
                    'slope_vs_reverse': slope-risk(rule.slope[1-steep])}
        for k, v in expected.items():
            np.testing.assert_allclose(m[k], v, atol=1e-14)
        np.testing.assert_array_equal(m['steep'], [.5, .5, .5, 0.])
        np.testing.assert_array_equal(m['changed'], [1., 1., 0., 0.])
        np.testing.assert_allclose(m['slope_vs_swap'], m['swap_cost']-m['swap_benefit'])
        np.testing.assert_allclose(m['slope_vs_shared'],
                                   m['slope_vs_shared_shallow']+m['slope_vs_shared_steep'])

    def test_fit_and_aggregation(self):
        self.assertTrue(set(model.TEST).isdisjoint(model.TRAIN))
        dest = np.zeros((4, 4), dtype=int)
        dest[:, 2] = [0, 1, 0, 1]
        records = [(1, (dest, examples())) for _ in range(4)]
        out = io.StringIO()
        with patch.object(model, 'TRAIN', range(4)), patch.object(prior, 'TRAIN', range(4)):
            rule = model.train(out, records, 5., 9.)
            data = prior.collect(records, range(4), 5., 9.)
            shared, clip = prior.train(io.StringIO(), data)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(out.getvalue())))), 5)
        self.assertEqual(rule.cutoff, 2.)
        self.assertAlmostEqual(rule.shared, shared)
        np.testing.assert_allclose(rule.clip, clip)
        values = model.aggregate(1, records[0][1], 5., 9., rule)
        m = dict(zip(model.METRICS, values.mean((0, 1)), strict=True))
        for k in ('slope_vs_shared', 'cross_vs_slope', 'cross_vs_clip'):
            self.assertLessEqual(m[k], 1e-15)
        np.testing.assert_array_equal(model.aggregate(1, None, 5., 9., rule), np.zeros_like(values))
        with self.assertRaises(ValueError):
            model.train(out, records, 5., 9.)
        with self.assertRaises(ValueError):
            model.threshold([(1, None)], 5.)

    def test_threshold_does_not_use_targets(self):
        terms = examples()
        records = [(4, (None, terms))]
        before = model.threshold(records, 5.)
        terms[-1][:] = 1e6
        self.assertEqual(model.threshold(records, 5.), before)
        terms[0][:] = 0.
        with self.assertRaises(ValueError):
            model.threshold(records, 5.)

    def test_exchange_respects_strata_and_singletons(self):
        dest = np.zeros((4, 4), int)
        dest[2, 3] = 1
        dest[3, 1] = 1
        top = np.array([[1, 1, 1, 1], [0, 1, 1, 1]], bool)
        steep = np.array([[1, 0, 0, 0], [0, 1, 1, 0]], bool)
        actual = model.other_probability(dest, top, steep)
        np.testing.assert_array_equal(actual, [[0, 1, 0, 0], [0, 1, 1, 0]])
