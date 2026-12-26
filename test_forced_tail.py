import unittest

import numpy as np

from forced_tail import orthogonalize, replay, tail_mask
from order_bias import choose, first_error, sample


class ForcedTailTests(unittest.TestCase):
    def test_tail_matches_remaining_quota(self):
        _, scores, _ = sample(32, range(13200, 13232))
        for budget in (1, 8, 16, 32):
            for weight in (0., 1.):
                writes = choose(scores, budget, weight)
                before = budget - 1 - (writes.cumsum(1) - writes)
                np.testing.assert_array_equal(tail_mask(writes),
                                               before == np.arange(31, 0, -1))

    def test_orthogonalize_preserves_unit_norm_and_prefix(self):
        keys, _, _ = sample(8, range(13232, 13240))
        first, accepted = keys[:, 0], keys[:, 1:]
        mask = np.arange(7) < np.arange(8)[:, None]
        result = orthogonalize(first, accepted, mask)
        np.testing.assert_array_equal(result[~mask], accepted[~mask])
        np.testing.assert_allclose(np.linalg.norm(result, axis=2), 1.)
        dots = np.einsum('bd,btd->bt', first, result)
        np.testing.assert_allclose(dots[mask], 0., atol=1e-14)
        with self.assertRaises(ValueError):
            orthogonalize(first, first[:, None], np.ones((8, 1), dtype=bool))

    def test_replay_controls_and_interaction(self):
        keys, _, _ = sample(8, range(13240, 13248))
        first, accepted = keys[:, 0], keys[:, 1:]
        ranks = np.tile(np.arange(7), (8, 1))
        mask = ranks >= np.arange(8)[:, None]
        shared = mask & (ranks >= 5)
        s = replay(first, accepted, mask, ranks, shared)
        np.testing.assert_allclose(s['common_effect'] + s['extra_effect'], s['reduction'])
        self.assertAlmostEqual(s['neutral'][0], .03**2)
        self.assertAlmostEqual(s['control'][0], s['neutral'][0])
        self.assertAlmostEqual(s['reduction'][-1], 0.)
        for i in range(8):
            expected = first_error(first[i:i+1], np.roll(accepted[i:i+1], -i, axis=1))
            self.assertAlmostEqual(s['early'][i], expected[0])
            prefix = first_error(first[i:i+1], accepted[i:i+1, :i])
            self.assertAlmostEqual(s['neutral'][i], prefix[0])

    def test_shared_suffix_keys_match(self):
        keys, scores, _ = sample(32, range(13248, 13312))
        a, b = [choose(scores, 16, w) for w in (0., 1.)]
        common = tail_mask(a & b)
        np.testing.assert_array_equal(common, tail_mask(a) & tail_mask(b))
        for writes in (a, b):
            selected = keys[:, 1:][writes].reshape(len(keys), 15, -1)
            np.testing.assert_array_equal(selected[common[writes].reshape(len(keys), 15)],
                                          keys[:, 1:][common])


if __name__ == '__main__':
    unittest.main()
