import unittest

import numpy as np

from examples.timed_recall import run
from lab import unit
from marked_gate import LAGS, MARK
from timed_memory import TimedMemory
from tools.verify_timed_memory import trial
from trace_gates import gate_schedule
from predicted_memory import CompactMemory


class TimedMemoryTest(unittest.TestCase):
    def test_rates_mark_and_reads_with_two_noise_levels(self):
        rng = np.random.default_rng(63)
        memory = TimedMemory(3, retention=.980, writing=1.)
        standard = CompactMemory(3, 16, 16)
        alpha, beta = gate_schedule(.980, 1.)
        for t in range(MARK+129):
            k, v = [unit(rng.normal(size=(3, 16))) for _ in range(2)]
            memory.write(k, v)
            standard.write(k, v, alpha=alpha[t], beta=beta[t], mark=t == MARK)
            self.assertEqual(memory.lag, None if t < MARK else t-MARK)
            if t-MARK in LAGS:
                saved = memory.state.copy()
                trace = memory.trace.direction.copy()
                for sigma in (.03, .30):
                    noise = rng.normal(size=saved.shape)*sigma/4
                    a = memory.recall(sigma=sigma, noise=noise)
                    b = memory.recall(sigma=sigma, noise=noise)
                    np.testing.assert_array_equal(a.output, b.output)
                    self.assertTrue((a.length <= 1.).all())
                    np.testing.assert_allclose(np.linalg.norm(a.output, axis=1), a.length, atol=1e-14)
                np.testing.assert_array_equal(saved, memory.state)
                np.testing.assert_array_equal(trace, memory.trace.direction)
            np.testing.assert_array_equal(memory.state, standard.state)
            np.testing.assert_array_equal(memory.trace.vector, standard.trace.vector)
        self.assertEqual(memory.state.size+memory.trace.vector.size+memory.trace.product.size, 3*273)

    def test_calibration_and_validity_of_read_times(self):
        for a, b in ((.991, .5), (.995, .7)):
            with self.assertRaises(ValueError):
                TimedMemory(1, retention=a, writing=b)
        memory = TimedMemory(1, retention=.995, writing=.5)
        k = np.eye(16)[:1]
        for n in range(65):
            with self.assertRaises(ValueError):
                memory.recall(sigma=.03)
            memory.write(k, k)
        self.assertEqual(memory.lag, 1)
        with self.assertRaises(ValueError):
            memory.recall(sigma=.1)
        with self.assertRaises(ValueError):
            memory.recall(sigma=.03, noise=k)
        with self.assertRaises(ValueError):
            memory.write(0.*k, k)
        self.assertEqual(memory.lag, 1)

    def test_stream_and_scorer_match_scheduled_experiment(self):
        from pathlib import Path
        import timed_compare as experiment
        root = Path(__file__).resolve().parent
        with (root / 'length_reference.csv').open() as f:
            calibration = experiment.load_reference(f)
        with (root / 'length_exchange.csv').open() as f:
            k = experiment.load_lengths(f)
        seeds = [27, 426, 1]
        data = experiment.trial(seeds, calibration, k)
        np.testing.assert_allclose(trial(seeds), data[..., [0, 5]], rtol=0., atol=1e-13)
        np.testing.assert_allclose(run(seeds), data[:, 0, :, :, 5].swapaxes(1, 2),
                                   rtol=0., atol=1e-13)
