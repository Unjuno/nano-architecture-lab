import unittest

import numpy as np

import split_trace
import trace_compare
import trace_gates


class SplitTraceTest(unittest.TestCase):
    def test_endpoints_and_decomposition(self):
        seeds = [7, 1, 16, 26]
        data = split_trace.trial(seeds)
        full = trace_compare.trial(seeds)
        np.testing.assert_array_equal(data[..., [0, 3]], full[..., [1, 2]])
        np.testing.assert_allclose(data[..., 0]-data[..., 3], data[..., 4]+data[..., 5], atol=1e-15)
        np.testing.assert_allclose(data[..., 1]-data[..., 2], data[..., 5]-data[..., 4], atol=1e-15)
        self.assertTrue((data[..., 7:9] <= 1e-12).all())
        self.assertEqual(len(split_trace.TEST), 8192)
        self.assertGreater(min(split_trace.TEST), max(trace_gates.TEST))
        primary, described = split_trace.metrics(data)
        self.assertEqual(len(primary), 5)
        self.assertEqual(len(described), 50)
