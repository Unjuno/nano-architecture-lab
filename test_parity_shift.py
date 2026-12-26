import unittest

import numpy as np

from parity_shift import alignments, evaluate, flags
from parity_votes import counts, evaluate as previous


class ShiftTest(unittest.TestCase):
    def test_endpoint_identity_and_reversal(self):
        code = np.random.default_rng(46700).integers(4, size=(50, 28), dtype=np.uint8)
        y = alignments(code)
        np.testing.assert_array_equal(y[:, 0]-y[:, 2], code[:, 0].astype(int)-code[:, -1])
        np.testing.assert_array_equal(alignments(code[:, ::-1]), -y)
        np.testing.assert_array_equal(alignments(3-code), -y)

    def test_no_wrap_and_correct_polarity(self):
        np.testing.assert_array_equal(alignments(np.tile([3, 0], 14)), [42, 14, 39, 13])
        np.testing.assert_array_equal(alignments(np.array([3, 1, 1, 0])), [3, 2, 0, 0])

    def test_votes_and_magnitude_separate(self):
        y = flags(np.full(5, 5), np.full(5, 4), np.array([5, 5, 5, 4, 5]),
                  np.array([0, -1, 1, 4, 4]))
        np.testing.assert_array_equal(y['agree'], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(y['endpoint'], [1, 1, 1, 0, 1])
        np.testing.assert_array_equal(y['four_votes'], [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(y['both'], [0, 0, 0, 0, 1])

    def test_previous_joint_and_disagreement_partition(self):
        rng = np.random.default_rng(46701)
        c = rng.integers(4, size=(4, 24, 8, 28))
        z = alignments(c)
        losses = rng.normal(size=(*c.shape[:-1], 2))
        old = previous(np.concatenate([abs(z[..., :1]), losses, counts(c)], axis=-1))['joint']
        y = evaluate(np.concatenate([losses, z], axis=-1))
        np.testing.assert_allclose(y['joint'][..., [0, 2, 5]], old[..., [0, 1, 4]])
        for row in y.values():
            np.testing.assert_allclose(row[..., 1], row[..., 6:].sum(-1))

    def test_trimmed_controls_against_explicit_deletions(self):
        from parity_trim import decisions
        code = np.random.default_rng(47000).integers(4, size=(500, 28), dtype=np.uint8)
        y = decisions(code)
        ref = flags(*alignments(code).T)
        np.testing.assert_array_equal(y[:, 1], ref['four_votes'])
        votes = np.sign(code[:, ::2].astype(int)-code[:, 1::2])
        direct = np.stack([ref['joint'] & (abs(np.delete(votes, i, axis=1).sum(1)) >= 4)
                           for i in range(14)])
        np.testing.assert_array_equal(y[:, 2], direct[0])
        np.testing.assert_array_equal(y[:, 3], direct[-1])
        np.testing.assert_allclose(y[:, 4], direct.mean(0))
