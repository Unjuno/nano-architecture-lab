import unittest

import numpy as np

import crossed_gate
import marked_gate
from marked_read import ReadPlan
import read_direction as model


class ReadDirectionTest(unittest.TestCase):
    def test_two_directions_and_null_reads(self):
        raw = np.array([[3., 4.], [0., 0.], [1., 2.], [0., 0.], [0., 1.]])
        z = np.array([[0., 7.], [2., 0.], [0., 0.], [0., 0.], [0., -3.]])
        gate = np.array([.4, 0., 0., 0., 0.])
        gated, turned, resized, direct = model.outputs(raw, z, gate)
        np.testing.assert_array_equal(direct, z)
        np.testing.assert_allclose(turned, [[0., 2.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
        np.testing.assert_allclose(resized, [[4.2, 5.6], [2., 0.], [0., 0.], [0., 0.], [0., 3.]])
        np.testing.assert_allclose(np.linalg.norm(turned, axis=-1), np.linalg.norm(gated, axis=-1))

    def test_identical_and_orthogonal_reads(self):
        observed = np.array([[[[1., 0.], [0., 1.]]], [[[1., 0.], [1., 0.]]]])
        plan = ReadPlan(np.array([[1., 0.]]), np.array([[0., 1.]]), np.zeros(1))
        score = model.score(plan, observed, np.array([[[0., 1.]], [[1., 0.]]]))
        np.testing.assert_allclose(score[0, 0, :7], [1., 1., 2., 0., 0., 1., 0.])
        np.testing.assert_array_equal(score[1, 0, :7], np.zeros(7))

    def test_reproduce_both_endpoints_and_attribution(self):
        seeds = range(6)
        data = model.trial(seeds)
        baseline = marked_gate.trial(seeds)
        np.testing.assert_array_equal(data[..., 0], baseline[..., 0])
        np.testing.assert_array_equal(data[..., 3], baseline[..., 4])
        np.testing.assert_allclose(data[..., 5]+data[..., 6], data[..., 0]-data[..., 3], atol=1e-15)
        np.testing.assert_allclose(data[..., 5]-data[..., 6], data[..., 2]-data[..., 1], atol=1e-15)
        primary, detail = model.metrics(data)
        self.assertEqual(len(primary), 5)
        self.assertEqual(len(detail), 60)
        np.testing.assert_allclose(primary['turn_after_8'], data[:, 1, 4])
        self.assertGreater(min(model.TEST), max(crossed_gate.TEST))
        self.assertEqual(len(model.TEST), 8192)
