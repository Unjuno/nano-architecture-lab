import unittest

import numpy as np

from age_gate import prefixes
from blend_control import control
from blend_power import coefficients
from compressed_power import compressed
from cross_readout import readouts
from key_chain import tangent
from key_switch import gates, streams
from reuse_gate import contrast, designs, summaries
from switch_power import calibrate


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.keys = next(streams(10, 30300, 32))[2][:, :26]
        self.later = self.keys[:, 1:]
        _, power, signal = next(prefixes(self.keys, (25,)))
        self.power, self.signal = power[:, 1:], signal[:, 1:]
        self.denom = next(compressed(self.keys, (25,)))[1]['diagonal']

    def test_same_marginal_estimates(self):
        for name, pairs in designs(self.later):
            same = np.concatenate([w for _, w, _ in pairs])
            separate = np.concatenate([w for _, _, w in pairs])
            np.testing.assert_array_equal(np.sort(same), np.sort(separate))
            if name == 'donor':
                own = tangent(self.later)
                self.assertTrue(np.all(own[:1] != same[:1]))
                np.testing.assert_array_equal(same, np.roll(own, 1))
                np.testing.assert_array_equal(separate, np.roll(own, 2))

    def test_halves_disjoint_on_odd_prefix(self):
        original = dict(designs(self.later))['halves'][0]
        changed = self.later.copy()
        changed[:, 12:] = changed[::-1, 12:]
        altered = dict(designs(changed))['halves'][0]
        np.testing.assert_array_equal(original[0], altered[0])
        np.testing.assert_array_equal(original[2][::-1], altered[2])

    def test_reference_and_control(self):
        gate = gates(self.later)['path']
        terms = coefficients(gate, calibrate(gate, self.denom), self.power, self.signal)
        w = (tangent(self.later) >= 10).astype(float)
        row = summaries(terms, w)
        baseline = control(terms, w)
        np.testing.assert_allclose(row[[0, 3, 4, 5]], baseline[[0, 1, 4, 5]])
        data = dict(contrast(self.later, self.power, self.signal, self.denom, (.667, 0., 1.)))
        np.testing.assert_allclose(data['own', 'shared', 'split'][:-1], row)
        for (design, mode, policy), scores in data.items():
            ref = data[design, 'shared', policy]
            np.testing.assert_allclose(scores[:2], ref[:2])
            self.assertAlmostEqual(scores[-1], scores[2]-ref[2])

    def test_single_stream_average_and_variance(self):
        fitted = (.667, 0., 1.)
        batch = dict(readouts(self.later, self.denom, fitted))
        single = dict(readouts(self.later[:1], self.denom[:1], fitted))
        for key, pair in batch.items():
            np.testing.assert_allclose(single[key], pair[:, :1])
            self.assertTrue(np.all((pair >= 0) & (pair <= 1)))
            np.testing.assert_array_equal(pair[:, :, -1], 1.)
            def loss(g):
                return 1 + self.power*g*g - 2*self.signal*g
            diff = loss(pair).mean(0) - loss(pair.mean(0))
            np.testing.assert_allclose(diff, self.power*pair.var(0), atol=1e-14)

    def test_constant_weight_null(self):
        for _, row in contrast(self.later, self.power, self.signal, self.denom, (.5, .5, .5)):
            np.testing.assert_allclose(row[-3:], 0., atol=1e-14)


if __name__ == '__main__':
    unittest.main()
