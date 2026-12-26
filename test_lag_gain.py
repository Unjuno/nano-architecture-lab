import itertools
import unittest

import numpy as np

import disjoint_gain as prior
import lag_gain as lag
from lag_assignment import contrast


class LagGainTest(unittest.TestCase):
    def test_prior_and_zero_extra(self):
        args = (5, 10, .91, 0., 38200, 7)
        baseline = prior.trial(*args)[prior.RULES.index('lag6')]
        x = lag.trial(*args)
        self.assertGreater(baseline[0], 0)
        np.testing.assert_allclose(x[lag.REF, :4], baseline[1:5], atol=1e-15)
        self.assertAlmostEqual(x[0, 1], 0.)
        self.assertAlmostEqual(x[lag.REF, 4], 0.)

    def test_grid(self):
        samples = np.full((7, 24), .14)
        samples[:, :8] = np.linspace(.17, .55, 7)[:, None]
        active = np.zeros((5, 7), bool)
        active[0, [1, 3]] = True
        active[2, [0, 1, 2, 4, 6]] = True
        partial = np.arange(49).reshape(7, 7)/50
        change = partial[lag.GAINS.index(1.13)]
        for enabled in (True, False):
            if not enabled:
                active[2] = False
            y = lag.score(samples, active, change, partial)
            d = prior.estimate(samples)
            vote = prior.confirm(samples)[prior.RULES.index('lag6')]
            for i, (cut, low, high) in enumerate(lag.RULES):
                effect = base = union = ref = count = 0
                for j in range(7):
                    if active[0, j]:
                        base += change[j]
                    elif active[2, j]:
                        union += change[j]
                        if vote[j]:
                            ref += change[j]
                            count += int(d[j] < cut)
                            gain = low if d[j] < cut else high
                            effect += partial[lag.GAINS.index(gain), j]
                expected = np.array([base+effect, effect, effect-union,
                                     effect-.8*union, effect-ref, count])/7
                np.testing.assert_allclose(y[i], expected, atol=1e-15)

    def test_worst_cell_and_direction_means(self):
        x = np.zeros((8, 4, len(lag.RULES), len(lag.FIELDS)))
        x[0, 0, :, 3] = -.004
        x[2, :, :, 3] = -.002
        x[7, 3, :, 0] = .0002
        x[7, 3, -1, 0] = .00005
        np.testing.assert_allclose(lag.margins(x)[:, 0], [.001, .002, -.0001])
        self.assertEqual(lag.select(x)['joint'], len(lag.RULES)-1)

    def test_assignment(self):
        low = np.array([True, False, False, True])
        allowed = np.array([True, True, True, False])
        a, b = np.array([2, 4, 5, 99]), np.array([1, 3, 8, 98])
        shuffled = np.mean([np.where(p, a[:3], b[:3]).sum()/4
                            for p in itertools.permutations(low[:3])])
        assigned = (2+3+8)/4
        np.testing.assert_allclose(contrast(low, allowed, a, b),
                                   [assigned, shuffled, assigned-shuffled, 1])
        self.assertEqual(contrast(low, ~allowed, a, b)[2:], (0, 0))
        self.assertEqual(contrast(low, allowed & ~allowed, a, b), (0, 0, 0, 0))
