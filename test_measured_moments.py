"""Causal conditional moments, empirical reads and an exact small-state enumeration."""
from itertools import product
import unittest

import numpy as np

from conditional_mark import ConditionalMark, MomentMemory
from lab import unit, write_with_prediction
from marked_product import ProductTrace
from measured_moments import FIELDS, metrics, trial
from previous_probe import estimate
from probe_phases import FIELDS as PHASE_FIELDS, trial as phase_trial
from tools import verify_measured_moments as reference
from trace_read import read


class MeasuredTest(unittest.TestCase):
    def test_tangent_signs_and_expected_gain_for_every_prefix(self):
        rng = np.random.default_rng(592)
        k = unit(rng.normal(size=(7, 4)))
        marked = np.array([.6, -.8])
        original = rng.normal(size=(4, 2))
        original += np.outer(k[0], marked-k[0] @ original)
        exact = ConditionalMark.mark(original, marked)
        signs = np.array(list(product([1., -1.], repeat=6))).T
        state = np.broadcast_to(original, (64, 4, 2))
        value = np.broadcast_to(marked, (64, 2))
        for t, (cosine, alpha, beta) in enumerate(zip([-.6, .8, 0., 1., -.2, -1.],
                                                       [.98, 1., .5, .8, .99, .94],
                                                       [1., .2, .1, .5, 0., .98], strict=True)):
            key = k[t+1]
            tangent = value[:, ::-1]*[1., -1.]
            value = cosine*value+np.sqrt(1.-cosine**2)*signs[t, :, None]*tangent
            state = write_with_prediction(state, np.tile(key, (64, 1)), value,
                                          alpha=alpha, beta=beta)[0]
            exact = exact.advance(key, alpha=alpha, beta=beta, corr=cosine)
            gram = (state @ state.swapaxes(-1, -2)).mean(0)
            np.testing.assert_allclose(exact.moments.gram, gram, rtol=0., atol=1.e-13)
            np.testing.assert_allclose(exact.moments.recent, (state @ value[..., None]).mean(0)[:, 0],
                                       rtol=0., atol=1.e-13)
            np.testing.assert_allclose(exact.cross, (state @ marked).mean(0), rtol=0., atol=1.e-13)
            self.assertAlmostEqual(exact.product.item(), (value @ marked).mean())
            for sigma in (.03, .3):
                code = exact.coefficient(sigma)
                rival = rng.normal(size=4)

                def risk(x):
                    outputs = read(state, x)
                    return np.mean(np.sum((outputs-marked)**2, -1))+sigma**2*np.sum(x*x)

                gain = risk(rival)-risk(code)
                self.assertGreaterEqual(gain, 0.)
                diff = rival-code
                self.assertAlmostEqual(gain, diff @ (gram+sigma**2*np.eye(4)) @ diff)
                self.assertAlmostEqual(risk(code), 1.-code @ exact.cross)

    def test_stream_keeps_only_moments_and_an_estimated_probe(self):
        rng = np.random.default_rng(593)
        for refine in [False, True]:
            stream = MomentMemory(ProductTrace(np.zeros((3, 4, 7))))
            with self.assertRaises(ValueError):
                stream.coefficient(.03)
            for t in range(11):
                key, value = [unit(rng.normal(size=(3, p))) for p in (4, 7)]
                a, b = np.array([1., .6, .98]), 1. if t == 3 else np.array([1., .5, .2])
                if t > 3:
                    r = estimate(stream.trace.state, stream.trace.code, value)
                    check = check.advance(key, alpha=a, beta=b, corr=r)
                stream = stream.write(key, value, alpha=a, beta=b, mark=t == 3, refine=refine)
                if t < 3:
                    self.assertIsNone(stream.moments)
                    continue
                if t == 3:
                    check = ConditionalMark.mark(stream.trace.state, value)
                np.testing.assert_allclose(stream.moments.gram, check.moments.gram, atol=1.e-13)
                np.testing.assert_allclose(stream.trace.direction, check.cross, atol=1.e-13)
                np.testing.assert_allclose(stream.coefficient(.03), check.coefficient(.03), atol=1.e-11)
                noisy = stream.trace.state+rng.normal(size=(3, 4, 7))*.04
                observed = stream.read(noisy, sigma=.1)
                readout = read(noisy, check.coefficient(.1))
                expected = readout/np.maximum(1., np.linalg.norm(readout, axis=1, keepdims=True))
                np.testing.assert_allclose(observed, expected, rtol=0., atol=1.e-12)
                self.assertEqual((stream.trace.direction.size+stream.trace.product.size+
                                  stream.trace.code.size+stream.moments.recent.size+
                                  stream.moments.gram.size), 3*(4**2+3*4+1))
            with self.assertRaises(ValueError):
                stream.read(noisy[:, :-1], sigma=.1)
            with self.assertRaises(ValueError):
                stream.write(key, value, alpha=a, beta=1., mark=True)

    def test_unsupported_inputs(self):
        state = np.zeros((2, 3))
        unit_value = np.eye(3)[1]
        for value in (np.zeros(3), unit_value[:2], unit_value*np.nan):
            with self.assertRaises(ValueError):
                ConditionalMark.mark(state, value)
        mark = ConditionalMark.mark(state, unit_value)
        for sigma in [0., -1., np.inf, np.nan]:
            with self.assertRaises(ValueError):
                mark.coefficient(sigma)
        for key, a, b, corr in [([1., 1.], 1., 1., 0.), ([1.], 1., 1., 0.),
                                ([1., 0.], -.1, 1., 0.), ([1., 0.], .8, np.inf, 0.),
                                ([1., 0.], .8, .2, 1.1)]:
            with self.assertRaises(ValueError):
                mark.advance(key, alpha=a, beta=b, corr=corr)

    def test_history_and_measured_trace_replication(self):
        seeds = range(595, 598)
        observed = trial(seeds)
        direct = reference.trial(seeds)
        np.testing.assert_allclose(observed, direct, atol=1.e-9, rtol=0.)
        phases = phase_trial(seeds)
        for marker in 'EZ':
            np.testing.assert_allclose(observed[:, :, :, 0, :, FIELDS.index(marker)],
                                       phases[..., PHASE_FIELDS.index(marker+'_XG')].swapaxes(1, 2),
                                       rtol=0., atol=1.e-10)
        for index in [4, 5]:
            np.testing.assert_allclose(observed[:, :, 1, ..., 3], observed[:, :, 1, ..., index],
                                       rtol=0., atol=1.e-10)
        for left, right, count in zip(metrics(observed), reference.summaries(direct),
                                      (224, 960), strict=True):
            self.assertEqual(len(left), count)
            self.assertEqual(list(left), list(right))
            np.testing.assert_allclose(list(left.values()), list(right.values()),
                                       rtol=0., atol=1.e-9)
        with self.assertRaises(ValueError):
            metrics(observed[:, :-1])
