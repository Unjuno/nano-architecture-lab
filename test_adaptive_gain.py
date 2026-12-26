import itertools
import unittest

import numpy as np

from adaptive_gain import FIELDS, GAIN, dimensions, evaluate, multipliers
from age_gate import prefixes
from gain_allocation import decompose
from gain_transfer import observations
from key_switch import path_gate, streams


class AdaptiveTests(unittest.TestCase):
    def test_ramp_and_permutation(self):
        d = np.array([[5.], [10.], [12.5], [15.]])
        m = multipliers(d[::-1], d)
        np.testing.assert_allclose(m['adaptive'][:, 0], [1, 1, (1+GAIN)/2, GAIN])
        np.testing.assert_array_equal(m['adaptive'][::-1], m['reuse'])
        np.testing.assert_array_equal(m['rolled'][1:], m['adaptive'][:-1])
        np.testing.assert_array_equal(m['rolled'][0], m['adaptive'][-1])

    def test_all_permutations(self):
        x = np.array([0., .04, .12, .15])
        slope = np.array([.03, -.02, -.01, .01])
        curve = np.array([.4, .3, .2, .1])

        def change(a):
            return np.mean(a*slope + a**2*curve)

        constant, spread, assignment, total = decompose(x, slope, curve)
        expected = np.mean([change(np.array(a)) for a in itertools.permutations(x)])
        self.assertAlmostEqual(constant, change(x.mean()))
        self.assertAlmostEqual(constant+spread, expected)
        self.assertAlmostEqual(assignment, change(x)-expected)
        self.assertAlmostEqual(total, change(x))

    def test_explicit_gates_and_thresholds(self):
        for dim in (10, 15):
            keys = next(streams(dim, 31700))[2]
            n, p, s = next(prefixes(keys, (25,)))
            k, p, s = keys[:, 1:n+1], p[:, 1:], s[:, 1:]
            after, pooled = dimensions(k)
            sq = (k[:, :-1]*k[:, 1:]).sum(-1)**2
            ref = next(observations(dim, 31700))[0]
            np.testing.assert_allclose(ref, path_gate(sq, after))
            scores = evaluate(k, p, s, dim)
            risks = {}
            for path, d in [('after', after), ('pooled', pooled)]:
                for method, a in multipliers(after, pooled).items():
                    g = np.minimum(1., a*path_gate(sq, d))
                    risks[path, method] = (1+p*g*g-2*s*g).mean()
            base = risks['after', 'none']
            limit = .8*(risks['after', 'fixed']-base) if dim == 15 else .0001
            for key, values in scores.items():
                row = dict(zip(FIELDS, values))
                self.assertAlmostEqual(row['risk'], risks[key])
                self.assertAlmostEqual(row['vs_none'], risks[key]-risks[key[0], 'none'])
                self.assertAlmostEqual(row['vs_rolled'], row['selection']+row['curvature'])
                self.assertAlmostEqual(row['margin'], risks[key]-base-limit)


if __name__ == '__main__':
    unittest.main()
