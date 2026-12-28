"""Small full-history comparisons. The complete audits run outside the unit suite."""
from importlib.util import find_spec
import unittest

import numpy as np

import crossed_gate
import gate_guard
import marked_gate
import read_direction
import split_trace
import trace_compare
import trace_gates
from tools import plot_direction, plot_marked_gate


class ReadoutDataTest(unittest.TestCase):
    def test_figures_have_consistent_margins(self):
        self.assertEqual(plot_direction.panel().shape, (2, 2))
        self.assertEqual(plot_marked_gate.values().shape, (3, 4))

    @unittest.skipUnless(find_spec('scipy'), 'SciPy is optional for independent verification')
    def test_full_history_reconstruction(self):
        from tools import verify_marked_gate, verify_readouts

        seeds = [7, 17, 31, 437]
        np.testing.assert_allclose(marked_gate.trial(seeds), verify_marked_gate.trial(seeds),
                                   atol=1e-12, rtol=0)
        series = (gate_guard, crossed_gate, read_direction, trace_compare, trace_gates, split_trace)
        for number, method in enumerate(series, 198):
            with self.subTest(experiment=number):
                data = method.trial(seeds)
                expected = verify_readouts.trial(number, seeds)
                np.testing.assert_allclose(data, expected, atol=1e-12, rtol=0)
                primary, _ = method.metrics(data)
                np.testing.assert_allclose(np.column_stack(list(primary.values())),
                                           verify_readouts.contrasts(number, expected),
                                           atol=1e-12, rtol=0)
