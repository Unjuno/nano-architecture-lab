import unittest

import numpy as np

from examples.routed_recall import run
from lab import unit
from predicted_memory import PredictedMemory
from route_timing import trial
from routed_memory import RoutedMemory
from tools.verify_routed_memory import trial as scored
from trace_read import read, reorient


class RoutedMemoryTest(unittest.TestCase):
    def test_both_streams_match_the_four_schedules_before_averaging(self):
        seeds = [630, 213, 981, 99, 7]
        expected = trial(seeds)
        np.testing.assert_allclose(run(seeds), expected[..., 3], rtol=0., atol=1e-13)
        np.testing.assert_allclose(scored(seeds), expected[..., [0, 3]], rtol=0., atol=1e-13)

    def test_mixed_gates_override_one_read_only(self):
        memory = RoutedMemory(4, 2, 3)
        reference = PredictedMemory(4, 2, 3)
        key = np.array([[1., 0.]]*4)
        next_key = np.array([[.8, .6], [.8, .6], [0., 1.], [.6, .8]])
        v = np.array([[1., 0., 0.]]*4)
        w = np.array([[.6, .8, 0.]]*3+[[-.6, .8, 0.]])
        memory.step(key, v, alpha=1., beta=1., mark=True)
        reference.write(key, v, alpha=1., beta=1., mark=True)
        key.fill(0.)
        alpha, beta = np.array([.85, .8, 1., .9]), np.array([1., .5, .5, .5])
        actual = memory.step(next_key, w, alpha=alpha, beta=beta, query=True)
        reference.write(next_key, w, alpha=alpha, beta=beta)
        np.testing.assert_array_equal(actual.ordinary, reference.recall().ordinary)
        np.testing.assert_allclose(actual.output[0], [np.linalg.norm(actual.ordinary[0]), 0., 0.],
                                   atol=1e-14)
        np.testing.assert_allclose(actual.output[[1, 3]], reference.recall().output[[1, 3]], atol=1e-14)
        self.assertFalse(np.allclose(actual.output[0], reference.recall().output[0]))
        np.testing.assert_allclose(actual.output[2], actual.ordinary[2], atol=1e-14)
        # Rows 0 and 1 have large alignment. Row 3 uses the negative proxy.
        later = memory.step(next_key, w, alpha=.91, beta=1., query=True)
        reference.write(next_key, w, alpha=.91, beta=1.)
        np.testing.assert_allclose(later.output[[0, 1, 3]], reference.recall().output[[0, 1, 3]],
                                   rtol=0., atol=1e-14)

    def test_omitted_read_and_noisy_read_do_not_affect_later_writes(self):
        rng = np.random.default_rng(37)
        memories = [RoutedMemory(5, 3, 4) for _ in range(2)]
        for t in range(10):
            k, v = [unit(rng.normal(size=(5, d))) for d in (3, 4)]
            args = dict(alpha=.91, beta=1. if t < 5 else .5, mark=t == 2)
            if t == 3:
                noise = rng.normal(size=(5, 3, 4))
                memories[0].step(k, v, **args, query=True, noise=noise)
                self.assertIsNone(memories[1].step(k, v, **args))
            elif t < 3:
                for memory in memories:
                    self.assertIsNone(memory.step(k, v, **args))
            else:
                a, b = [memory.step(k, v, **args, query=True) for memory in memories]
                for x, y in zip(a, b, strict=True):
                    np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(memories[0].state, memories[1].state)

    def test_small_alignment_clears_correlations_and_uses_the_current_gates(self):
        memory = RoutedMemory(1, 2, 2)
        identity = np.eye(2)
        k = identity[:1]
        memory.step(k, k, alpha=1., beta=1., mark=True)
        direction = k.copy()
        for key in [np.array([[.1, np.sqrt(.99)]]), np.array([[.6, .8]])]:
            direction = .9*(direction-.5*(direction @ key.T)*key)
            observation = memory.step(key, -k, alpha=.9, beta=.5, query=True)
            expected = reorient(memory.state, direction, read(memory.state, k))[0]
            np.testing.assert_allclose(observation.output, expected, atol=1e-14)
            np.testing.assert_allclose(observation.direction_norm, np.linalg.norm(direction))
        np.testing.assert_array_equal(memory._memory.trace.product, 0.)

    def test_zero_proposal_and_errors_do_not_consume_the_first_read(self):
        memory = RoutedMemory(1, 2, 2)
        key = np.eye(2)[:1]
        value = np.eye(2)[1:]
        with self.assertRaises(ValueError):
            memory.step(key, value, alpha=1., beta=.5, mark=True)
        with self.assertRaises(ValueError):
            memory.step(key, value, alpha=1., beta=1., query=True)
        np.testing.assert_array_equal(memory.state, 0.)
        memory.step(key, key, alpha=.9, beta=1., mark=True)
        saved = memory.state.copy()
        for bad in (dict(mark=True), dict(noise=np.zeros_like(saved)), dict(query=True, noise=[1]),
                    dict(query=True, noise=np.full_like(saved, np.inf))):
            with self.assertRaises(ValueError):
                memory.step(key, value, alpha=.9, beta=1., **bad)
        with self.assertRaises(ValueError):
            memory.step(key, key*0., alpha=.9, beta=1., query=True)
        np.testing.assert_array_equal(memory.state, saved)
        result = memory.step(key, value, alpha=.9, beta=1., query=True)
        np.testing.assert_array_equal(result.fallback, [True])
        np.testing.assert_array_equal(result.output, value)
        np.testing.assert_array_equal(result.direction_norm, [0.])
