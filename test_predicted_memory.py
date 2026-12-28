import unittest

import numpy as np

from examples.predicted_recall import run
import innovation_trace
from lab import step, unit, write_with_prediction
from predicted_memory import PredictedMemory
import trace_compare


class PredictedMemoryTest(unittest.TestCase):
    def test_stream_matches_both_original_experiments(self):
        seeds = [95, 701, 8, 34]
        actual = run(seeds)
        # Both scores are checked per seed, at all delays, before any averaging over seeds.
        np.testing.assert_allclose(actual[..., 0], trace_compare.trial(seeds)[..., 0],
                                   rtol=0., atol=1e-14)
        np.testing.assert_allclose(actual[..., 1], innovation_trace.trial(seeds)[0][..., 2],
                                   rtol=0., atol=1e-14)

    def test_pre_write_prediction_and_post_write_query_are_distinct(self):
        rng = np.random.default_rng(39)
        k = unit(rng.normal(size=(6, 5)))
        v = unit(rng.normal(size=(6, 8)))
        q = unit(rng.normal(size=(6, 5)))
        state = rng.normal(size=(6, 5, 8))
        updated, prediction = write_with_prediction(state, k, v, alpha=.91, beta=.7)
        next_state, read = step(state, k, v, q, alpha=.91, beta=.7, gate=.8)
        for i in range(len(k)):
            prior = state[i]*.91
            x = k[i] @ prior
            y = prior+.7*np.outer(k[i], v[i]-x)
            np.testing.assert_allclose(prediction[i], x, atol=1e-14)
            np.testing.assert_allclose(updated[i], y, atol=1e-14)
            np.testing.assert_allclose(read[i], .8*q[i] @ y, atol=1e-14)
        np.testing.assert_array_equal(updated, next_state)

    def test_recall_is_observational_and_input_storage_is_not_aliased(self):
        rng = np.random.default_rng(67)
        memory = PredictedMemory(3, 2, 5)
        k = unit(rng.normal(size=(3, 2)))
        v = unit(rng.normal(size=(3, 5)))
        predicted = memory.write(k, v, alpha=1., beta=1., mark=True)
        np.testing.assert_array_equal(predicted, 0.)
        expected = v.copy()
        k.fill(0.)
        v.fill(0.)
        original = memory.state.copy()
        noise = rng.normal(size=memory.state.shape)
        gated = memory.recall(noise=noise, gate=[1., .4, 0.])
        open_read = memory.recall(noise=noise)
        np.testing.assert_allclose(gated.output, np.array([1., .4, 0.])[:, None]*open_read.output)
        np.testing.assert_array_equal(memory.state, original)
        np.testing.assert_allclose(memory.recall().output, expected, atol=1e-14)
        self.assertEqual(memory.trace.vector.size+memory.trace.product.size, 3*(2+1))

    def test_batched_controls_and_zero_proposal(self):
        memory = PredictedMemory(2, 2, 3)
        key = np.eye(2)
        value = np.eye(3)[:2]
        memory.write(key, value, alpha=1., beta=[1., 0.], mark=True)
        np.testing.assert_array_equal(memory.recall().fallback, [False, True])
        memory.write(key, value, alpha=[.5, 0.], beta=0.)
        np.testing.assert_allclose(memory.recall().ordinary, [[.5, 0., 0.], [0., 0., 0.]])
        np.testing.assert_array_equal(memory.recall().direction_norm, [.5, 0.])

    def test_invalid_write_or_read_cannot_change_existing_state(self):
        memory = PredictedMemory(1, 2, 3)
        with self.assertRaises(ValueError):
            memory.recall()
        k, v = [[1., 0.]], [[1., 0., 0.]]
        memory.write(k, v, alpha=.995, beta=1., mark=True)
        saved = memory.state.copy()
        for bad in (np.array([[np.nan, 0., 0.]]), [[1.]], [[0., 0., 0.]]):
            with self.assertRaises(ValueError):
                memory.write(k, bad, alpha=.995, beta=.5)
        with self.assertRaises(ValueError):
            memory.write(k, v, alpha=1., beta=.5, mark=True)
        for args in ({'gate': -1.}, {'noise': [0.]}, {'gate': np.nan}):
            with self.assertRaises(ValueError):
                memory.recall(**args)
        np.testing.assert_array_equal(memory.state, saved)
