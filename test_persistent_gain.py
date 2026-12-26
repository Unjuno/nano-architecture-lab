import unittest

import numpy as np

from dimension_shift import BEFORE, shift_keys
from key_chain import tangent_samples
from partition_gate import estimates
from persistent_gain import RULES, evidence, permits, trial
from partial_gain import RUNS, trial as partial
from shift_union import trial as previous


class PersistenceTests(unittest.TestCase):
    def test_prefix_estimates_and_runs(self):
        for batch in (7, len(RULES)):
            k = shift_keys(5, 10, 37400, .91, batch)[:, 1:]
            gaps = []
            results = iter(permits(k))
            for n, gap in evidence(k):
                x = tangent_samples(k[:, :n])
                idx = np.arange(x.shape[1])
                full = estimates(x, [idx], 4)[:, 0]
                recent = estimates(x, [idx[-10:]], 4)[:, 0]
                np.testing.assert_allclose(gap, recent-full, atol=1e-12)
                gaps.append(gap)
                if n > BEFORE:
                    expected = [np.all(np.array(gaps[-run:]) > diff, axis=0)
                                for diff, run in RULES]
                    np.testing.assert_array_equal(next(results), expected)
            self.assertIsNone(next(results, None))

    def test_baseline_and_subset(self):
        args = 5, 10, .93, .1, 37401, 7
        rows = trial(*args)
        ref = previous(*args)
        np.testing.assert_allclose(rows[:2, 1], ref[[0, 2], 1])
        self.assertTrue(np.all(rows[2:, 0] <= rows[1, 0]))
        rates = rows[2:, 0].reshape(4, 4)
        for axis in (0, 1):
            self.assertTrue(np.all(np.diff(rates, axis=axis) <= 0))
        self.assertGreater(rates[0, 0], rates[-1, -1])
        np.testing.assert_allclose(rows[:, 4], rows[:, 2]-.8*rows[1, 2], atol=1e-15)

    def test_partial_gain_reproduces_unscaled_branch(self):
        args = 5, 10, .91, 0., 37403, 7
        ref = trial(*args)
        result = partial(*args)
        for i, count in enumerate(RUNS):
            row = ref[2+RULES.index((0, count))]
            np.testing.assert_allclose(result[i, -1, :4], row[1:], atol=1e-15)
            np.testing.assert_allclose(result[i, :, 4], result[i, :, 0]-row[1], atol=1e-15)

    def test_no_future_dependence(self):
        k = shift_keys(6, 8, 37402, .91, 5)[:, 1:]
        short = list(permits(k[:, :30]))
        np.testing.assert_array_equal(short, list(permits(k))[:len(short)])


if __name__ == '__main__':
    unittest.main()
