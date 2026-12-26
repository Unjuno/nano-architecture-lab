import unittest

import numpy as np

from attenuation import evaluate as previous
from direction import evaluate
from isotropic import prediction, simulate
from order_bias import choose, sample


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.keys, scores, _ = sample(32, range(27430, 27462))
        self.writes = choose(scores, 16, 0.)
        self.results = dict(evaluate(self.keys, self.writes))

    def test_matches_unmodified_queries(self):
        ref = dict(previous(self.keys, self.writes))
        for strength, name in [(0., 'raw'), (1., 'tail')]:
            np.testing.assert_allclose(self.results[name, 'raw'][:, :4],
                                       ref[strength, 'none'][:, [0, 1, 3, 4]])

    def test_gate_identity_and_first_error(self):
        for (write, _), values in self.results.items():
            first, later, opened, masked, change = values.T
            np.testing.assert_allclose(masked, (first + 15 * later + 16) / 32)
            np.testing.assert_allclose(change, masked - opened)
            self.assertTrue(np.all(change <= 0))
            np.testing.assert_allclose(first, self.results[write, 'raw'][:, 0])
            if write == 'all':
                np.testing.assert_allclose(first, .03**2)

    def test_projected_directions_ignore_anchor_overlap(self):
        anchor = self.keys[:, :1]
        later = self.keys[:, 1:]
        tangent = later - (later * anchor).sum(-1, keepdims=True) * anchor
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        altered = np.concatenate([anchor, .8 * anchor + .6 * tangent], axis=1)
        other = dict(evaluate(altered, self.writes))
        np.testing.assert_allclose(other['all', 'all'], self.results['all', 'all'],
                                   atol=1e-14)

    def test_two_key_formula(self):
        for dim in (2, 15, 16):
            expected = 1 / dim + 3 / (dim * (dim + 2))
            np.testing.assert_allclose(prediction(dim, 2, sigma=0.), [expected, 0.],
                                       atol=1e-14)

    def test_position_curve(self):
        for dim, length in [(15, 7), (16, 15)]:
            observed = simulate(dim, length, 27500, batch=4096)
            np.testing.assert_allclose(observed, prediction(dim, length), atol=.025)


if __name__ == '__main__':
    unittest.main()
