import unittest

import numpy as np

from adaptive_gain import evaluate as previous
from age_gate import prefixes
from key_switch import streams
from rank_gain import evaluate, perturb, strengths


class RankTests(unittest.TestCase):
    def test_noise_preserves_anchor_and_norms(self):
        keys = next(streams(10, 32200, batch=8))[2]
        np.testing.assert_array_equal(perturb(keys, 1, 0), keys)
        noisy = perturb(keys, 1, .1)
        np.testing.assert_array_equal(noisy[:, 0], keys[:, 0])
        np.testing.assert_allclose(np.linalg.norm(noisy, axis=-1), 1)
        np.testing.assert_allclose((noisy[:, :1]*noisy[:, 1:]).sum(-1), 0, atol=1e-14)
        self.assertGreater(np.linalg.norm(noisy-keys), 0)

    def test_prefix_matches_svd(self):
        keys = next(streams(12, 32201, batch=8))[2]
        noisy = perturb(keys, 1, .05)[:, 1:]
        for n, strength in strengths(noisy):
            sv = np.linalg.svd(noisy[:, :n], compute_uv=False)
            np.testing.assert_allclose(strength[:, 0], sv[:, 13]/np.sqrt(n), atol=1e-13)
        for _, strength in strengths(keys[:, 1:]):
            self.assertTrue(np.all(strength < 1e-7))

    def test_subtract_floor(self):
        keys = next(streams(15, 32203, batch=8))[2][:, 1:]
        for n, strength in strengths(keys, subtract_floor=True):
            sv = np.linalg.svd(keys[:, :n], compute_uv=False)
            expected = (sv[:, 13]**2 - sv[:, 14]**2)/n
            np.testing.assert_allclose(strength[:, 0]**2, expected, atol=1e-14)

    def test_direction_count(self):
        keys = np.eye(16)[None]
        levels = dict(strengths(keys, (13, 14, 15)))
        self.assertEqual(levels[13].item(), 0.)
        for n in (14, 15):
            self.assertAlmostEqual(levels[n].item(), 1/np.sqrt(n))

    def test_gate_switch_and_previous_baselines(self):
        keys = next(streams(15, 32202, batch=8))[2]
        n, p, s = next(prefixes(keys, (25,)))
        args = (keys[:, 1:n+1], p[:, 1:], s[:, 1:])
        ref = previous(*args, 15)
        scores = evaluate(*args, np.full((8, 1), .02), 15)
        for threshold, name in [(.02, 'fixed'), (.04, 'none')]:
            active, risk, delta, fixed, adaptive, margin = scores[threshold]
            self.assertEqual(active, float(name == 'fixed'))
            self.assertAlmostEqual(risk, ref['after', name][1])
            self.assertAlmostEqual(delta, ref['after', name][2])
            self.assertAlmostEqual(fixed, ref['after', name][4])
            self.assertAlmostEqual(adaptive, risk-ref['after', 'adaptive'][1])
            self.assertAlmostEqual(margin, ref['after', name][-1])


if __name__ == '__main__':
    unittest.main()
