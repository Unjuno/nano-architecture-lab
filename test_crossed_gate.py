import unittest

import numpy as np

import crossed_gate as model
import gate_guard
import marked_gate
from marked_read import ReadPlan


class CrossedGateTest(unittest.TestCase):
    def test_each_donor_and_matching_target(self):
        rng = np.random.default_rng(499)
        state = rng.normal(size=(2, 3, 4, 6))
        noise = rng.normal(size=state.shape)
        target = rng.normal(size=(2, 3, 6))
        plan = ReadPlan(rng.normal(size=(3, 4)), rng.normal(size=(3, 4)), np.ones(3))
        cells = model.cells(plan, state, noise, .3, target)
        for i, j, b in np.ndindex(2, 2, 3):
            query = plan.key[b]
            read = query @ (state[i, b]+.3*noise[j, b])
            for x, y in np.ndindex(2, 2):
                other = state[i^x, b]+.3*noise[j^y, b]
                raw = query @ other
                prediction = plan.direction[b] @ other
                multiplier = np.clip((raw@prediction)/(raw@raw), 0., 1.)
                expected = np.square(read*multiplier-target[i, b]).sum()
                self.assertAlmostEqual(cells[i, j, b, x+2*y], expected)
        diagonal = (cells[0, 0]+cells[1, 1])/2
        direct = marked_gate.score(plan, state+.3*noise, target).mean(0)
        np.testing.assert_allclose(diagonal[:, [0, 3]], direct[:, [0, 2]])

    def test_zero_noise_and_exact_decomposition(self):
        rows = model.trial(range(4))
        primary, descriptive = model.metrics(rows)
        self.assertEqual(len(primary), 3)
        self.assertEqual(len(descriptive), 105)
        np.testing.assert_array_equal(rows[:, :, 0, 0], rows[:, :, 0, 2])
        np.testing.assert_array_equal(rows[:, :, 0, 1], rows[:, :, 0, 3])
        np.testing.assert_allclose(rows[..., 4]-rows[..., 5], rows[..., 1]-rows[..., 2],
                                   rtol=0, atol=1e-15)
        self.assertGreater(min(model.TEST), max(gate_guard.TEST))
        self.assertEqual(len(model.TEST), 8192)

    def test_one_factor_only(self):
        losses = np.array([[.2, .3, .2, .3], [.1, .1, .4, .4], [.1, .4, .8, 1.3]])
        values = model.effects(losses)
        np.testing.assert_allclose(values[:, 4:], [[.1, 0., 0.], [0., .3, 0.], [.4, .8, .2]],
                                   atol=1e-15)
