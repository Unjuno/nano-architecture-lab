import unittest

import numpy as np

from attenuation import attenuate, evaluate
from capacity import risk
from forced_tail import orthogonalize, tail_mask
from order_bias import choose, first_error, sample
from sequence import transfer


class AttenuationTests(unittest.TestCase):
    def setUp(self):
        self.keys, scores, _ = sample(32, range(16500, 16516))
        self.writes = choose(scores, 16, 0.)
        self.active = np.column_stack((np.ones(16, bool), self.writes))
        self.forced = np.column_stack((np.zeros(16, bool), tail_mask(self.writes)))

    def test_endpoints_and_norm(self):
        full = orthogonalize(self.keys[:, 0], self.keys, self.forced)
        np.testing.assert_allclose(attenuate(self.keys, self.forced, 1.), full, atol=1e-14)
        np.testing.assert_array_equal(attenuate(self.keys, self.forced, 0.), self.keys)
        for strength in (.25, .5, .75):
            result = attenuate(self.keys, self.forced, strength)
            np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1.)
            np.testing.assert_array_equal(result[~self.forced], self.keys[~self.forced])

    def test_compressed_basis_against_full_transfer(self):
        results = dict(evaluate(self.keys, self.writes))
        changed = attenuate(self.keys, self.forced, .5)
        for i, (keys, active, tail) in enumerate(zip(self.keys, self.active, self.forced)):
            matrix = transfer(changed[i], active.astype(float))
            for name, mask in [('none', np.zeros(32, bool)), ('tail', tail),
                               ('later', np.arange(32) > 0)]:
                q = keys.copy()
                q[mask] -= np.outer(keys[mask] @ keys[0], keys[0])
                e = risk(q, matrix, .03)
                expected = [e[0], e[active][1:].mean(), e[1:].mean(), e.mean(),
                            np.where(active, e, 1.).mean(), e[tail].sum() / 15]
                np.testing.assert_allclose(results[.5, name][i], expected, atol=1e-14)

    def test_anchor_unchanged_by_readout(self):
        selected = self.keys[self.active].reshape(16, 16, -1)
        for (strength, _), values in evaluate(self.keys, self.writes):
            changed = attenuate(selected, self.forced[self.active].reshape(16, 16), strength)
            expected = first_error(changed[:, 0], changed[:, 1:])
            np.testing.assert_allclose(values[:, 0], expected, atol=1e-14)

    def test_no_forced_writes(self):
        writes = np.zeros_like(self.writes)
        writes[:, :15] = True
        values = dict(evaluate(self.keys, writes))
        np.testing.assert_array_equal(values[0., 'none'], values[1., 'tail'])
        self.assertTrue(np.all(values[1., 'tail'][:, -1] == 0))


if __name__ == '__main__':
    unittest.main()
