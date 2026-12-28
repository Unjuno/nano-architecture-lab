import csv
from importlib.util import find_spec
import io
import unittest

import numpy as np

from examples.overwritten_recall import run
from row_code import RowCode, decompose, encode
import row_transport as model
import timed_compare


class RowTransportTest(unittest.TestCase):
    def test_erased_writes_and_identical_state_do_not_identify_the_marked_value(self):
        target, memory, coefficient = run()
        np.testing.assert_array_equal(coefficient, 0.)
        np.testing.assert_array_equal(memory.state[0], memory.state[1])
        np.testing.assert_allclose(memory.decode(), target, rtol=0., atol=1e-14)
        exchanged = memory._replace(code=memory.code[::-1])
        np.testing.assert_allclose(exchanged.decode(), target[::-1], rtol=0., atol=1e-14)
        np.testing.assert_allclose(memory.code, [[.5, -np.sqrt(.75)], [-.5, np.sqrt(.75)]], atol=1e-14)
        self.assertEqual(sum(a.size for a in memory), 2*(2*2+2))

    def test_rank_drop_loses_information_even_when_final_rank_recovers(self):
        _, memory, coefficient = run(rank_drop=True)
        np.testing.assert_array_equal(np.linalg.matrix_rank(memory.state), [2, 2])
        np.testing.assert_array_equal(coefficient, 0.)
        np.testing.assert_allclose(memory.decode(), 0., atol=1.e-14)

    def test_repeated_projections_are_not_the_last_projection(self):
        memory = RowCode(np.zeros((1, 2, 3)))
        a, b = [row[None] for row in np.eye(2)]
        x, y, z = [row[None] for row in np.eye(3)]
        for t, (k, v) in enumerate([(b, y), (a, x), (a, .6*x+.8*z), (a, x)]):
            memory, _, _, _ = memory.write(k, v, alpha=1., beta=1., mark=t == 1)
            if t == 2:
                intermediate = memory.decode()
        np.testing.assert_allclose(intermediate, .6*(.6*x+.8*z), atol=1e-14)
        np.testing.assert_allclose(memory.decode(), .36*x, atol=1e-14)
        np.testing.assert_allclose(decompose(memory.state).project(x), x, atol=1e-14)
        discarded = model.squared(intermediate-x)+model.squared(memory.decode()-intermediate)
        np.testing.assert_allclose(discarded+model.squared(memory.decode()), 1., atol=1e-14)

    def test_cutoff_and_zero_state(self):
        matrix = np.stack([np.diag([1., 1e-12, 1e-10]), np.zeros((3, 3))])
        factor = decompose(matrix)
        np.testing.assert_array_equal(factor.keep.sum(-1), [2, 0])
        row = np.ones((2, 3))
        expected = [[1., 0., 1.], [0., 0., 0.]]
        np.testing.assert_allclose(factor.decode(encode(matrix, row)), expected)
        np.testing.assert_allclose(factor.project(row), expected)

    def test_single_mark_and_noise_only_at_read_time(self):
        k = np.eye(2)
        v = np.eye(3)[:2]
        memory = RowCode(np.zeros((2, 2, 3)))
        with self.assertRaises(ValueError):
            memory.decode()
        with self.assertRaises(ValueError):
            memory.write(k, v, alpha=1., beta=.5, mark=True)
        memory, _, _, _ = memory.write(k, v, alpha=.9, beta=1., mark=True)
        with self.assertRaises(ValueError):
            memory.write(k, v, alpha=1., beta=1., mark=True)
        before = memory.decode()
        np.testing.assert_allclose(memory.decode(-memory.state), 0.)
        np.testing.assert_array_equal(memory.decode(), before)

    def test_all_criteria_and_diagnostic_aggregation(self):
        self.assertGreater(model.TEST[0], timed_compare.TEST[-1])
        self.assertEqual(len(model.TEST), 4096)
        data = np.zeros((2, 6, 2, 4, 9))
        data[:, :, :, :, 0] = 3.
        data[:, :, :, :, 1] = 1.
        data[:, 2, :, :, 1] = 2.
        data[:, 3, :, -1, 7] = .67
        main, desc = model.metrics(data)
        self.assertEqual((len(main), len(desc)), (74, 540))
        np.testing.assert_array_equal(main['beta=0.5 noise_16_minus_15'], [1., 1.])
        np.testing.assert_array_equal(main['beta=1.0 norm_17_minus_24'], [.67, .67])
        checks = np.zeros((2, 6, 2, 6))
        checks[0, ..., 0] = 4
        checks[1, ..., 0] = 7
        checks[1, ..., -1] = .25
        stream = io.StringIO()
        model.archive_checks(stream, checks)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(float(r['min_rank']) == 4. and float(r['pythagoras_max']) == .25
                            for r in rows))

    @unittest.skipUnless(find_spec('scipy'), 'requires SciPy for the independent history solve')
    def test_trajectory_matches_a_history_solve_with_direct_row_projections(self):
        from tools import verify_row_transport as verify
        seeds, widths = [61, 102], (8, 16, 17)
        data, checks = model.trial(seeds, widths)
        expected = verify.trial(seeds, widths)
        np.testing.assert_allclose(data, expected, rtol=0., atol=1.e-8)
        np.testing.assert_array_equal(checks[..., 0], [[8, 8], [16, 16], [16, 16]])
        self.assertLess(checks[:2, :, 2].max(), 1e-10)
        self.assertLess(checks[..., -2:].max(), 1e-7)
        self.assertTrue((data[...,-1] >= 0.).all())
        self.assertTrue((np.diff(data[..., 7], axis=-1) < 1e-7).all())
