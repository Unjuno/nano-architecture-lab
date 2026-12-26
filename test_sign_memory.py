import unittest

import numpy as np

import sign_alignment
import sign_memory as memory
import sign_noise
from lab import step
from value_switch import BEFORE, trace


class SignMemoryTest(unittest.TestCase):
    def test_features_and_delta(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(5, 10, 16))
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        for f in memory.features(x, memory.frequencies(16, 0)):
            np.testing.assert_allclose(np.linalg.norm(f, axis=2), 1., atol=1e-14)
            m = memory.DeltaMemory(5, f.shape[-1], 3)
            state = np.zeros_like(m.state)
            for i in range(10):
                target = rng.normal(size=(5, 3))
                k = f[:, i]
                m.write(k, target)
                state, _ = step(state, k, target, k)
                np.testing.assert_allclose(m.state, state, atol=1e-14)
                np.testing.assert_allclose(m.read(k[:, None])[:, :, 0], target.T, atol=1e-14)

    def test_exact_reference(self):
        args = (5, 10, .91, .1, 40100, 5)
        x = memory.trial(*args)
        rows = trace(*args, BEFORE, memory.CONDITIONS, memory.generate)
        expected = []
        for dots, _, neutral, positive, delta in rows:
            groups = [np.split(v, 3) for v in (dots, neutral, positive, delta)]
            expected.append([sign_alignment.score(*g) for g in zip(*groups, strict=True)])
        ref = np.mean(expected, axis=0)
        np.testing.assert_allclose(x[1, :, 0], ref[:, 1], atol=1e-14)
        np.testing.assert_allclose(x[1, :, -1], ref[:, 0], atol=1e-14)
        np.testing.assert_array_equal(x[1, :, 3:5], 0.)

    def test_write_lag(self):
        # Unique orthogonal addresses recover every completed pair, even at startup.
        f = np.eye(48)[None]
        rows = trace(6, 8, .93, 0., 40101, 1, BEFORE, memory.CONDITIONS, memory.generate)
        y = memory.replay(rows, [f], [f], 1)
        np.testing.assert_allclose(y[1], y[2], atol=1e-14)

    def test_noise_controls(self):
        args = (5, 5, .91, .1, 40102, 3)
        x = sign_noise.trial(*args)
        keys = memory.perturb(memory.shift_keys(5, 5, 40102, .91, 3), 40102, .1)
        f = memory.fourier(keys[:, 1:], memory.frequencies(16, 40102))
        rows = trace(*args, BEFORE, memory.CONDITIONS, memory.generate)
        expected = memory.replay(rows, [f], [f], 3)
        np.testing.assert_allclose(x[:3], expected, atol=1e-14)

    def test_mixture_budget_and_matched_controls(self):
        import sign_mixture as mix

        keys = np.eye(16)
        features = memory.fourier(keys, memory.frequencies(16, 5), mix.SCALES[-1])
        self.assertEqual(features.shape, (16, 256))
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.)
        x = mix.trial(6, 8, .91, 0., 40103, 3)
        for i, name in enumerate(('narrow', 'mid', 'wide')):
            for noise in mix.NOISE:
                idx = mix.RULES.index(f'{name}_{noise}')
                np.testing.assert_array_equal(x[idx, :, -3+i], 0.)
                paired = mix.RULES.index(f'mixed_{noise}')
                np.testing.assert_allclose(x[paired, :, -3+i], x[paired, :, 0]-x[idx, :, 0],
                                           atol=1e-14)
