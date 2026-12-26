import itertools
import unittest

import numpy as np

import query_sign
import sign_alignment
import value_sign
import value_switch as switch


class ValueSwitchTest(unittest.TestCase):
    def test_schedule_and_causality(self):
        x = switch.schedule(48, 24)
        np.testing.assert_array_equal(x[:2, 23:25], [[.4, -.4], [-.4, .4]])
        args = (5, 10, .91, 0., 39800, 3)
        a = next(switch.trace(*args, switch=26))
        b = next(switch.trace(*args, switch=32))
        for left, right in zip(a, b, strict=True):
            np.testing.assert_array_equal(left, right)

    def test_stationary_matches_previous(self):
        args = (6, 8, .93, .1, 39800, 4)
        prev = value_sign.trial(*args)
        x = switch.trial(*args)
        for i, (a, b) in enumerate(switch.SHIFTS):
            if a == b:
                for rule, old in [('pooled', 'pooled'), ('last12', 'recent'), ('known', 'known')]:
                    self.assertAlmostEqual(x[switch.RULES.index(rule), i, 2],
                                           prev[value_sign.RULES.index(old), value_sign.CORRS.index(a), 0])
        np.testing.assert_allclose(x[:, :, 3], x[:, :, 4]+x[:, :, 5], atol=1e-14)
        np.testing.assert_array_equal(x[-1, :, :2], 0.)

    def test_local_positions(self):
        dots = np.array([[1., 2., 3., 4.]])
        np.testing.assert_allclose(query_sign.local(dots, 2, True), [[1.5, 2.5, 3.5, 4.]])
        np.testing.assert_allclose(query_sign.local(dots, 2, False), [[0., 1., 1.5, 2.5]])

    def test_query_controls(self):
        args = (5, 5, .91, 0., 39801, 5)
        baseline = switch.trial(*args)
        y = query_sign.trial(*args)
        np.testing.assert_allclose(y[:2, :, 1], baseline[:2, :, 2], atol=1e-14)
        np.testing.assert_allclose(y[:, :, 2], y[:, :, 5]+y[:, :, 6], atol=1e-14)
        np.testing.assert_allclose(y[:2, :, 4], 0., atol=1e-14)

    def test_same_position_shuffle(self):
        dots = np.array([[.3, -.4], [0., .4], [0., -.4], [.4, 0.], [.4, .4]])
        neutral = np.array([True, True, False, False, False])
        positive = np.array([True, True, True, True, False])
        delta = np.arange(15).reshape(5, 3)
        actual = sign_alignment.score(dots, neutral, positive, delta)
        actions = np.array([[1, 0], [1, 1], [0, 0], [1, 0], [0, 0]])
        expected = []
        for a, b in itertools.product(itertools.permutations([0, 1]),
                                      itertools.permutations([2, 3])):
            expected.append((actions[[*a, *b, 4]]*delta[:, :-1]).sum()/delta.size)
        self.assertAlmostEqual(actual[0], expected[0])
        self.assertAlmostEqual(actual[3], expected[0]-np.mean(expected))
