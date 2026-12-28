import csv
import io
import unittest

import numpy as np

import energy_gate
import paired_width
import width_selection as model


class SelectionPairsTest(unittest.TestCase):
    def test_choose_using_pre_optimization_widths(self):
        # Both, one, neither, unmatched. The first pair acquires a zero after optimization.
        column = np.array([5, 6, 7, 8, 5, 6, 7])
        draw = np.array([0, 0, 0, 0, 1, 1, 1])
        old = np.array([.4, .2, 0., .5, .3, 0., 0.])
        own = np.array([.6, .4, 0., .4, 0., 0., 0.])
        linear = np.arange(7)/10
        p = linear[::-1]
        q = np.linspace(.2, .6, 7)
        row = model.effects(old, own, draw, column, linear, p, q)
        a, b, c, d, e = row[:5]
        np.testing.assert_array_equal(row[5:11], [1, 1, 1, 1, 1, 1])

        def loss(x):
            return (linear*x+q*x*x).mean()

        swap = own[[4, 5, 2, 3, 0, 1, 6]]
        np.testing.assert_allclose([a+b, c, d, b-a],
                                   [c, loss(own)-loss(swap), loss(own)-loss((own+swap)/2), e])
        self.assertAlmostEqual(a, loss(own)-loss(own[[4, 1, 2, 3, 0, 5, 6]]))
        self.assertAlmostEqual(b, loss(own)-loss(own[[0, 5, 2, 3, 4, 1, 6]]))
        self.assertGreater(d-c/2, 0)

    def test_primary_agrees_with_196(self):
        rng = np.random.default_rng(711)
        for n in (3, 6, 8):
            gate = np.tile(rng.random(n), 2)
            threshold = (gate.min()+gate.max())/2
            q = rng.uniform(.01, .2, 2*n)
            p, actual = rng.normal(-.1, .16, (2, 2*n))
            inputs = (np.stack([gate, gate, p, q]), np.repeat([0, 1], n), np.tile(np.arange(n), 2))
            reference = paired_width.policies(inputs, threshold, actual, q)
            measured = model.policies(inputs, threshold, actual, q)
            np.testing.assert_allclose([measured[0], *measured[5:8], measured[11]],
                                       [reference[0], *reference[4:7], reference[3]], atol=1e-15)
        self.assertGreater(model.TEST.start, energy_gate.TEST[-1])
        self.assertEqual(len(model.TEST), 65536)

    def test_interval_families_and_counts(self):
        summary, pairs = io.StringIO(), io.StringIO()
        rows = [(737+i, 1, 2, *[float((j+i) % 4) for j in range(len(model.FIELDS))]) for i in range(6)]
        model.report(summary, pairs, rows, seeds=range(737, 857))
        entries = list(csv.DictReader(io.StringIO(summary.getvalue())))
        self.assertEqual([r['scope'] for r in entries], ['primary']+['secondary']*4
                         +['description']*len(model.DETAILS))
        self.assertEqual([i for i, r in enumerate(entries) if r['multiplier']], [1, 2, 3, 4])
        self.assertEqual([i for i, r in enumerate(entries) if r['lower']], list(range(5)))
        self.assertEqual(entries[0]['strong_rows'], '6')
        self.assertEqual(entries[0]['weak_rows'], '12')
        self.assertEqual(len(pairs.getvalue().splitlines()), 7)
        with self.assertRaises(ValueError):
            model.report(summary, pairs, rows[::-1])

    def test_independent_estimates_from_archived_parameters(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('SciPy is optional for the independent solver')
        from tools.verify_width_selection import row_effects

        rng = np.random.default_rng(841)
        gate = np.tile([.1, .2, .3, .6, .8, .9], 2)
        draw = np.repeat([0, 1], 6)
        columns = np.tile(np.arange(6), 2)
        q = rng.uniform(.01, .3, 12)
        p = rng.normal(-.2, .2, 12)
        actual = rng.normal(size=12)
        data = (np.stack([gate, gate, p, q]), draw, columns)
        row = model.policies(data, .55, actual, q)
        archived = [{'draw': i, 'column': j, 'gate': g, 'forecast_linear': f,
                     'actual_linear': a, 'quadratic': b}
                    for i, j, g, f, a, b in zip(draw, columns, gate, p, actual, q, strict=True)]
        computed = row_effects(archived, .55)
        np.testing.assert_allclose([6, 6, *row], computed, atol=1e-13, rtol=0.)

    def test_direct_mixing_checks_both_kinds_and_the_midpoint(self):
        from importlib.util import find_spec
        if not find_spec('scipy'):
            self.skipTest('requires SciPy for a separate assignment and multiplier solver')
        from tools.verify_selection_outputs import direct
        rng = np.random.default_rng(20811)
        gates = np.tile([.9, .8, .7, .6, .25, .1], 2)
        column = np.tile(np.arange(6), 2)
        draw = np.repeat([0, 1], 6)
        seen = np.zeros(2, dtype=int)
        for _ in range(12):
            upper = rng.uniform(.6, 1.8, (len(gates), 5))
            lower = upper-rng.uniform(.2, .5, upper.shape)
            power = rng.uniform(.1, 1., upper.shape)
            truth = rng.uniform(0., 1., upper.shape)
            forecast = power*(upper-rng.uniform(-.05, .15, upper.shape))
            weights = rng.uniform(0., 1., upper.shape)
            weights[::2, 1] = 0.
            shift = .25*(lower-upper)
            norm = weights.sum(-1)
            q = (weights*power*shift**2).sum(1)/norm

            def linear(signal):
                return (2*weights*shift*(power*upper-signal)).sum(1)/norm

            vals = np.stack((gates, gates, linear(forecast), q))
            reference = model.policies((vals, draw, column), .5, linear(truth), q)
            result = direct(gates, gates > .5, column, lower, upper, weights, power, truth,
                            forecast, .25)
            self.assertEqual(result[:2], (8, 4))
            np.testing.assert_allclose(result[2:], reference, rtol=0., atol=1.e-14)
            seen += [result[8], result[11]]
        self.assertTrue((seen > 0).all())
