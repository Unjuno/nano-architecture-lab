from importlib.util import find_spec
import unittest

import numpy as np

import first_components as model
from lab import unit
import route_timing
import row_transport
from trace_read import dot, propagate


class FirstComponentsTest(unittest.TestCase):
    def test_same_seed_overlap_with_experiment_213(self):
        seeds = [4, 83, 781, 10]
        early, late = model.trial(seeds)
        original = route_timing.trial(seeds)
        for i, j in [(0, 0), (-1, 2)]:
            np.testing.assert_allclose(early[:, i][:, [0, 3]], original[:, j, 0][:, [0, 2]],
                                       rtol=0., atol=1.e-13)
        np.testing.assert_allclose(late[:, :, -1], original[:, 2:, 1][:, :, [0, 2]],
                                   rtol=0., atol=1.e-13)
        self.assertEqual(len(model.TEST), 16384)
        self.assertGreater(model.TEST[0], row_transport.TEST[-1])

    def test_distinct_components_and_exact_orthogonality(self):
        rng = np.random.default_rng(37)
        a = unit(rng.normal(size=(11, 6)))
        k = .9*a
        v = rng.normal(size=a.shape)
        k += np.sqrt(1.-.9**2)*unit(v-dot(a, v)[:, None]*a)
        q = rng.normal(size=a.shape)
        proxy = rng.uniform(-1., 1., len(q))
        for b in model.FIRST:
            f, w, u, selected = model.decompose(a, k, q, proxy, b)
            self.assertTrue(selected.all())
            expected = propagate(q, k, .995, b)+b*proxy[:, None]*k
            np.testing.assert_allclose(f+w+u, expected, rtol=0., atol=1e-14)
            np.testing.assert_allclose(dot(k, f), .995*.9*(1.-b), atol=1e-14)
            if b == 1.:
                np.testing.assert_allclose(dot(k, w), 0., atol=1e-14)
                np.testing.assert_allclose(dot(f+w, u), 0., atol=1e-14)
        f, w, u, active = model.decompose(a, -a, q, proxy, 1.)
        self.assertFalse(active.any())
        np.testing.assert_array_equal(w, 0.)
        np.testing.assert_array_equal(u, 0.)

    def test_zero_proposal_defaults_and_zero_output_flag(self):
        state = np.eye(3)[None]
        anchor, blank = state[:, 0], np.zeros((1, 3))
        for matrix, loss, absent in ((state, 0., 0.), (0.*state, 1., 1.)):
            rows = model.early(matrix, 0.*state, anchor, anchor, [blank]*4, [True])
            np.testing.assert_array_equal(rows[0, :6], loss)
            self.assertEqual(rows[0, 6], absent)

    def test_averaging_order_and_eight_time_denominator(self):
        first = np.zeros((3, 5, 8))
        first[..., :4] = (8., 6., 4., 1.)
        later = np.zeros((3, 2, 7, 2))
        later[..., 0] = np.arange(1, 8)
        main, desc = model.metrics(first, later)
        self.assertEqual((len(main), len(desc)), (58, 90))
        np.testing.assert_array_equal(main['b=0.50 prior'], 2.5)
        np.testing.assert_array_equal(main['b=0.50 latest'], 4.5)
        np.testing.assert_array_equal(main['b=0.50 prior_minus_latest'], -2.)
        np.testing.assert_array_equal(main['b=0.50 interaction'], 1.)
        np.testing.assert_array_equal(main['b=1.00 c=0.5 J2_minus_J1'], 1/8)
        np.testing.assert_array_equal(main['b=1.00 c=1.0 J8_minus_J1'], 28/8)
        np.testing.assert_array_equal(desc['b=1.00 c=1.0 average', 'J0'], 1/8)
        np.testing.assert_array_equal(desc['b=1.00 c=1.0 average', 'J8'], 36/8)
        with self.assertRaises(ValueError):
            model.metrics(first, later[:, :, :6])

    @unittest.skipUnless(find_spec('scipy'), 'SciPy required for the triangular solve')
    def test_from_three_blocks_of_full_history(self):
        from tools import verify_first_components as verify
        seeds = [229, 90, 280, 55, 302]
        groups = model.metrics(*model.trial(seeds))
        checks = verify.summaries(*verify.trial(seeds))
        for first, second in zip(groups, checks, strict=True):
            self.assertEqual(list(first), list(second))
            np.testing.assert_allclose(np.stack(list(first.values())), np.stack(list(second.values())),
                                       rtol=0., atol=1.e-13)
