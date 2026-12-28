import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import paired_width as model
import readout_strength as readout
import width_direction


class PairedWidthTest(unittest.TestCase):
    def test_swaps_only_complete_retained_pairs(self):
        draw = np.array([0, 1, 0, 1, 1, 0, 0])
        column = np.array([51, 38, 38, 15, 51, 15, 27])
        retained = np.array([1, 1, 1, 0, 1, 1, 1], dtype=bool)
        order, left = model.exchange(draw, column, retained)
        np.testing.assert_array_equal(order, [4, 2, 1, 3, 0, 5, 6])
        np.testing.assert_array_equal(order[order], np.arange(len(order)))
        self.assertEqual(set(left), {0, 2})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            model.exchange(draw, column*0, retained)
        with self.assertRaisesRegex(ValueError, 'two redraws'):
            model.exchange(draw+1, column, retained)

    def test_predictions_and_realized_costs_can_disagree(self):
        values = np.array([[1., 2., 1., 2.], [0.]*4, [-4., -3., -2., -1.], [0.]*4])
        data = (values, np.array([0, 0, 1, 1]), np.array([13, 42, 13, 42]))
        a, b = np.array([3., 2., -2., -3.]), np.array([1., 1., 2., 3.])
        gap, own, other, forecast, count, changed, affected, first, second = model.policies(
            data, 1., a, b)
        self.assertAlmostEqual(own, (3+2+1+1)/4)
        self.assertAlmostEqual(other, (-2-3+2+3)/4)
        self.assertAlmostEqual(gap, own-other)
        self.assertAlmostEqual(gap, first+second)
        self.assertAlmostEqual(forecast, (-4-3+2+1)/4)
        self.assertEqual((count, changed, affected), (2, 2, 1))

    def test_no_swappable_rows(self):
        values = np.array([[1., 2., 1., 2.], [0.]*4, [-4., -3., 2., 1.], [0.]*4])
        data = (values, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        result = model.policies(data, 1., np.arange(4.), np.ones(4))
        self.assertEqual(result[0], 0.)
        self.assertNotEqual(result[1], 0.)
        self.assertEqual(result[1], result[2])
        np.testing.assert_array_equal(result[3:], np.zeros(6))

    def test_coefficients_match_recorded_draws(self):
        stream = io.StringIO()
        audit = model.inputs_writer(stream)
        values = np.array([[3., 4.], [9., 8.], [-1., 2.], [.5, .25]])
        inputs = (values, np.array([1, 0]), np.array([16, 3]))
        audit(17, inputs, 3., np.array([2., 1.]), values[3])
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        np.testing.assert_array_equal([[float(n) for n in r.values()] for r in rows],
                                      [[17, 16, 1, 3, -1, 2, .5], [17, 3, 0, 4, 2, 1, .25]])
        with self.assertRaises(AssertionError):
            audit(17, inputs, 3., np.ones(2), values[3]+.1)

    def test_randomized_intervention_and_relabeling(self):
        rng = np.random.default_rng(419)
        for size in (3, 7, 11):
            gate = np.tile(np.arange(size), 2)
            draw = np.repeat([0, 1], size)
            column = np.tile(rng.permutation(size), 2)
            q = rng.uniform(.1, .2, 2*size)
            p = rng.normal(-.3, .18, 2*size)
            a = rng.normal(size=2*size)
            vals = np.array([gate, np.zeros_like(p), p, q])
            original = model.policies((vals, draw, column), 1., a, q)
            reversed_draws = model.policies((vals, 1-draw, column+7), 1., a, q)
            np.testing.assert_allclose(original, reversed_draws, atol=1e-15)
            self.assertLessEqual(original[3], 1e-15)
            self.assertAlmostEqual(original[0], original[1]-original[2])
            self.assertAlmostEqual(original[0], sum(original[-2:]))
            other_target = model.policies((vals, draw, column), 1., -a, q)
            self.assertEqual(original[3:7], other_target[3:7])
            self.assertAlmostEqual(original[7], -other_target[7])
            self.assertEqual(original[8], other_target[8])

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(width_direction.TEST))
        self.assertEqual(len(model.TEST), 32768)
        with self.assertRaisesRegex(ValueError, '32768'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)

    def test_pulse_sampler_matches_full_input(self):
        idx = np.array([5, 1])
        corr = np.zeros((2, readout.LENGTH))
        controls = np.array([np.arange(28), np.arange(28)+1.])
        candidates = idx, corr, controls, controls, controls
        def echo(*args):
            return args
        with patch.object(readout, 'candidates', return_value=candidates):
            args = [7], None, None, None, echo
            dest, terms = readout.sample(*args, with_corr=True)
            subset, selected = readout.sample(*args, with_corr=True, falling_pulse_only=True)
        mask = (dest[:, 1] == 0) & (dest[:, 2] == 1)
        np.testing.assert_array_equal(dest[mask], subset)
        for i, (full, partial) in enumerate(zip(terms, selected, strict=True)):
            np.testing.assert_array_equal(full[:, mask] if i == 1 else full[mask], partial)

    def test_clipped_output_replay_matches_coefficient_policies(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for independent replay')
        from tools.verify_width_outputs import direct

        rng = np.random.default_rng(619)
        column = np.tile(np.arange(6), 2)
        draw = np.repeat([0, 1], 6)
        gates = np.tile([.9, .8, .7, .6, .2, .15], 2)
        upper = rng.uniform(.65, 1.8, (len(gates), 4))
        lower = upper-rng.uniform(.2, .5, upper.shape)
        step = .25
        power = rng.uniform(.1, 1., upper.shape)
        target = rng.uniform(0., 1., upper.shape)
        forecast = power*(upper-rng.uniform(.01, .15, upper.shape))
        weight = rng.random(upper.shape)
        weight[1::2, 0] = 0.
        shift = step*(lower-upper)
        q = (weight*power*shift**2).sum(1)/weight.sum(1)

        def linear(signal):
            return (2*weight*shift*(power*upper-signal)).sum(1)/weight.sum(1)

        scores = np.array([gates, np.zeros(len(gates)), linear(forecast), q])
        expected = model.policies((scores, draw, column), .5, linear(target), q)
        measured = direct(gates, gates > .5, column, lower, upper, weight,
                          power, target, forecast, step)
        np.testing.assert_allclose(measured, expected, atol=1e-14, rtol=0.)
        self.assertGreater(measured[5], 0)
