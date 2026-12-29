"""Check the two pair types against covariance ranks and explicit witnesses."""
from itertools import combinations, product
import unittest

import numpy as np

from examples.probe_identification import (check, enumerate_schedules, equations,
                                           layout, pair_types, rank)
from probe_design import GROUPS


class ProbeIdentificationTests(unittest.TestCase):
    def test_enumeration_and_minimality(self):
        self.assertEqual(list(enumerate_schedules(2)), [((1, 1), 0, 4)])
        self.assertEqual(list(enumerate_schedules(3)), [((1, 2), 0, 8), ((2, 1), 0, 8)])
        self.assertEqual(list(enumerate_schedules(4)),
                         [((1, 3), 12, 16), ((2, 2), 8, 16), ((3, 1), 12, 16)])
        # Revisit the claim beyond the minimal schedule with integer elimination.
        for n in (5, 6):
            for (left, right), yes, total in enumerate_schedules(n):
                # With at least one triple, equal signs must occur within a write.
                self.assertGreaterEqual(max(left, right), 3)
                self.assertEqual(yes, total-4)

    def test_l_and_h_joint_raw_distributions(self):
        signs = (1, -1, 1, -1)
        rows = np.array(equations((2, 2), signs, cancel=False))
        expected = np.array([[1., 0., .1, .1], [0., 1., .1, .1],
                             [.1, .1, 1., 0.], [.1, .1, 0., 1.]])
        for name in 'LH':
            np.testing.assert_allclose(rows @ GROUPS[name], expected[np.triu_indices(4)], atol=1.e-15)
        self.assertFalse(check((2, 2), signs))

    def test_independent_construction_and_witnesses(self):
        # Design matrix of the independent sources (two writes, one common
        # offset, two local offsets, one error per reading). Its Gram matrix
        # integrates all second moments exactly, including cross terms.
        energies = np.array([.45, .10, .35, .10])
        for counts in ((1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (3, 1), (3, 2)):
            n = sum(counts)
            for signs in product((-1, 1), repeat=n):
                groups = np.array(layout(counts, signs))
                index = np.arange(n)
                source = np.zeros((n, 5+n))
                source[index, groups] = signs
                source[:, 2] = 1.
                source[index, 3+groups] = 1.
                source[index, 5+index] = 1.
                w, c, h, r = energies
                y = source*np.sqrt([w, w, c, h, h]+[r]*n)
                aligned = np.array(signs)[:, None]*y
                for cancel, obs in [(False, y), (True, aligned[1:]-aligned[0])]:
                    rows = equations(counts, signs, cancel=cancel)
                    expected = (obs @ obs.T)[np.triu_indices(len(obs))]
                    np.testing.assert_allclose(rows @ energies, expected, rtol=0., atol=1.e-14)
                    self.assertEqual(rank(rows), np.linalg.matrix_rank(rows))

                pairs = pair_types(counts, signs)
                if pairs != {-1, 1}:
                    delta = [1, 0, 1, -2] if 1 not in pairs else [1, 0, -1, 0]
                    raw = np.array(equations(counts, signs, cancel=False))
                    np.testing.assert_array_equal(raw @ delta, 0)
                    continue
                same = [(i, j) for i, j in combinations(index, 2) if groups[i] == groups[j]]
                a, b = next((i, j) for i, j in same if signs[i] == signs[j])
                i, j = next((i, j) for i, j in same if signs[i] != signs[j])
                if signs[i] < 0:
                    i, j = j, i
                k = next(t for t in index if groups[t] != groups[i])
                s = signs[k]
                # Adding an arbitrary unknown signal leaves the recovery unchanged.
                raw = y+np.asarray(signs)[:, None]*np.arange(5+n)
                var = np.linalg.norm(raw[a]-raw[b])**2/2.
                u = (raw[i]+raw[j])/2.
                v = (raw[i]-raw[j])/2.-s*raw[k]
                common = -s*(u @ v)
                recovery = ((v @ v-u @ u-var)/2., common, u @ u-var/2.-common, var)
                np.testing.assert_allclose(recovery, energies, rtol=0., atol=1.e-14)

    def test_malformed_schedules(self):
        for counts, signs in (((2, 1), (1, -1)), ((1, 1), (1, 0)), ((1, 0), (1,)),
                              ((1, 1, 1), (-1, 1, 1)), ((1.5, 1), (-1, 1))):
            with self.assertRaises(ValueError):
                check(counts, signs)


if __name__ == '__main__':
    unittest.main()
