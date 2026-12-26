import unittest

import numpy as np

from sequence import draws, encode, geometry, queries, transfer


class SequenceTests(unittest.TestCase):
    def test_recurrence_matches_triangular_solution(self):
        values, _ = draws(36, 8)
        keys = geometry(8, .9)
        rates = [1., .1, .8, 0., .5, .9, 0., 1.]
        np.testing.assert_allclose(encode(keys, values, rates),
                                   transfer(keys, rates) @ values, atol=1e-14)

    def test_last_query_interference(self):
        values, _ = draws(37, 3)
        rho = .9
        keys = geometry(3, rho)
        for beta in (0., .5, 1.):
            rates = [1., beta, 1.]
            q = queries(keys, transfer(keys, rates), 0.)['last']
            residual = q @ encode(keys, values, rates) - values[:, 0]
            expected = beta * rho / (1 + rho) * (values[:, 1] - rho * values[:, 0])
            np.testing.assert_allclose(residual, expected, atol=1e-14)

    def test_full_query_recovers_first(self):
        for count in (2, 3, 8, 16):
            values, _ = draws(38, count)
            keys = geometry(count, .9999)
            rates = [1.] * count
            q = queries(keys, transfer(keys, rates), 0.)['all']
            np.testing.assert_allclose(q @ encode(keys, values, rates),
                                       values[:, 0], atol=1e-11)

    def test_regularized_optimum(self):
        keys = geometry(8, .9999)
        sigma = .03
        for beta in (0., .5, 1.):
            matrix = transfer(keys, [1.] + [beta] * 6 + [1.])
            methods = queries(keys, matrix, sigma)
            q = methods['adaptive']
            np.testing.assert_allclose((matrix @ matrix.T + sigma**2 * np.eye(16)) @ q,
                                       matrix[:, 0], atol=1e-12)
            def risk(query):
                return (np.sum((matrix.T @ query - np.eye(8)[0])**2)
                        + sigma**2 * (query @ query))
            self.assertLess(risk(q), risk(methods['shrink']))
            self.assertLess(risk(q), 1.)  # returning zero


if __name__ == '__main__':
    unittest.main()
