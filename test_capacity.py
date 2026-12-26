import unittest

import numpy as np

from capacity import policies, readers, risk, trial
from lab import unit
from sequence import draws, encode, transfer


class CapacityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(168)
        self.keys = unit(rng.normal(size=(32, 16)))
        self.rates = dict(policies(self.keys, rng))

    def test_budget_and_first_write(self):
        for name, rates in self.rates.items():
            budget = 32 if name == 'full' else int(name.split('_')[-1])
            self.assertAlmostEqual(rates.sum(), budget)
            self.assertEqual(rates[0], 1.)
            self.assertTrue(np.all((rates >= 0) & (rates <= 1)))

    def test_rank_identity(self):
        scores = trial(32, 168)
        for name, rates in self.rates.items():
            matrix = transfer(self.keys, rates)
            rank = np.linalg.matrix_rank(matrix)
            self.assertAlmostEqual(scores[name, 0., 'oracle'][2], 1 - rank / 32)

    def test_output_gates(self):
        rates = self.rates['random_16']
        matrix = transfer(self.keys, rates)
        q = dict(readers(self.keys, rates, matrix, .03))
        errors = {name: risk(query, matrix, .03) for name, query in q.items()}
        np.testing.assert_array_equal(errors['masked'][rates == 0], 1.)
        np.testing.assert_allclose(errors['masked'][rates > 0],
                                   errors['raw'][rates > 0])
        for name in ('raw', 'masked', 'scaled'):
            self.assertLessEqual(errors['both'].mean(), errors[name].mean())
        self.assertLessEqual(errors['oracle'].mean(), errors['both'].mean())

    def test_prediction_against_sampled_values(self):
        rates = self.rates['soft_16']
        matrix = transfer(self.keys, rates)
        values, noise = draws(169, 32, batch=1024)
        states = encode(self.keys, values, rates) + .03 * noise
        for query in dict(readers(self.keys, rates, matrix, .03)).values():
            observed = ((query @ states - values)**2).sum(-1).mean()
            self.assertAlmostEqual(observed, risk(query, matrix, .03).mean(),
                                   delta=.01)


if __name__ == '__main__':
    unittest.main()
