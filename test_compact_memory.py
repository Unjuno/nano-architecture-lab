import unittest

import numpy as np

import energy_gate
from energy_read import compact_read, estimate
from examples.compact_recall import run
from lab import unit
from predicted_memory import CompactMemory, PredictedMemory


class CompactMemoryTest(unittest.TestCase):
    def test_every_delay_and_gate_pair_matches_207(self):
        seeds = [9, 117, 681]
        expected = energy_gate.trial(seeds)
        for j, (_, alpha, beta) in enumerate(energy_gate.CASES):
            actual = run(seeds, alpha, beta)
            np.testing.assert_allclose(actual[..., 0], expected[:, j, :, 4], rtol=0., atol=1e-14)
            np.testing.assert_array_equal(actual[..., 2], expected[:, j, :, 13])
            self.assertTrue(((actual[..., 1] >= 0.) & (actual[..., 1] <= 1.)).all())

    def test_state_and_trace_match_without_saving_the_key(self):
        rng = np.random.default_rng(207)
        dims = (5, 4, 11)
        narrow = CompactMemory(*dims)
        regular = PredictedMemory(*dims)
        for t in range(10):
            key = unit(rng.normal(size=dims[:2]))
            value = unit(rng.normal(size=dims[::2]))
            controls = dict(alpha=rng.random(5), beta=rng.random(5), mark=t == 3)
            proxies = [m.write(key, value, **controls) for m in (narrow, regular)]
            np.testing.assert_array_equal(*proxies)
            np.testing.assert_array_equal(narrow.state, regular.state)
            np.testing.assert_array_equal(narrow.trace.vector, regular.trace.vector)
            if t >= 3:
                noise = rng.normal(size=dims)*.08
                full = regular.recall(noise=noise)
                wanted = estimate(regular.state+noise, regular.trace.direction, full.ordinary)
                actual = narrow.recall(noise=noise)
                np.testing.assert_array_equal(actual.output, wanted.capped)
                np.testing.assert_array_equal(actual.unit_limit, wanted.unit_limit)
                np.testing.assert_array_equal(actual.absent, wanted.absent)
        self.assertEqual(set(vars(narrow)), {'state', 'trace'})
        arrays = [a for obj in (narrow, narrow.trace) for a in vars(obj).values()
                  if isinstance(a, np.ndarray)]
        self.assertEqual(sum(a.size for a in arrays), 5*(4*11+4+1))
        self.assertTrue(all(a.dtype == np.float64 for a in arrays))

    def test_overwrite_on_an_axis_decays_to_a_tiny_signed_read(self):
        memory = CompactMemory(1, 2, 3)
        k = [[1., 0.]]
        values = [np.array([[1., 0., 0.]]), np.array([[-.6, .8, 0.]])]
        for t in range(129):
            v = values[t % 2]
            memory.write(k, v, alpha=.995, beta=1., mark=t == 0)
            result = memory.recall()
            np.testing.assert_allclose(result.output, (-.6)**t*v, atol=0., rtol=1e-13)
            np.testing.assert_allclose(result.length, [.6**t], atol=0., rtol=1e-13)

    def test_mixed_zero_inputs_and_underflow(self):
        key = np.array([[1., 0.], [0., 0.], [1., 0.], [1e-230, 0.]])
        state = np.zeros((4, 2, 3))
        state[:, 0, 1] = [.5, 1., 0., 1.]
        result = compact_read(state, key)
        np.testing.assert_array_equal(result.absent, [False, True, True, False])
        np.testing.assert_array_equal(result.unit_limit, [True, False, False, False])
        np.testing.assert_array_equal(result.length, [1., 0., 0., 1e-230])
        np.testing.assert_array_equal(result.output[:, 1], result.length)

    def test_rejections_and_reads_leave_memory_unchanged(self):
        memory = CompactMemory(1, 2, 2)
        with self.assertRaises(ValueError):
            memory.recall()
        k = np.array([[1., 0.]])
        v = np.array([[0., 1.]])
        memory.write(k, v, alpha=.995, beta=1., mark=True)
        with self.assertRaises(ValueError):
            memory.write(v, k, alpha=1., beta=1., mark=True)
        k.fill(0.)
        v.fill(0.)
        for noise in (k, np.full((1, 2, 2), np.inf)):
            with self.assertRaises(ValueError):
                memory.recall(noise=noise)
        self.assertTrue(memory.recall(noise=-memory.state).absent[0])
        np.testing.assert_array_equal(memory.recall().output, [[0., 1.]])

    def test_external_scorer_reconstructs_both_read_lengths(self):
        from tools import verify_compact_memory

        seeds = [5, 28, 682]
        scores = verify_compact_memory.trial(seeds)
        table = energy_gate.trial(seeds)
        np.testing.assert_allclose(scores, table[..., [4, 5, 13, 14, 15]], rtol=0., atol=1e-14)
