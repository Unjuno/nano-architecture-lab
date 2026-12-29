"""Checks for using the realized state product at a mark and for splitting proxy phases."""
from itertools import product
import unittest

import numpy as np

from lab import unit, write_with_prediction
from marked_gate import LAGS, MARK, schedules
from marked_product import ProductTrace
from probe_compare import trial as previous
from probe_phases import FIELDS, metrics, path, trial
from tools import verify_probe_phases as reference
from value_dimension import draw


class StartTest(unittest.TestCase):
    def test_full_write_rejects_invalid_marks_and_hidden_reads(self):
        k, v = np.eye(3)[:2, None]
        memory = ProductTrace(np.zeros((1, 3, 3)))
        with self.assertRaises(ValueError):
            memory.read()
        for x, y, rate in [(2.*k, v, 1.), (k, v*.5, 1.), (k, v, .5)]:
            with self.assertRaises(ValueError):
                memory.write(x, y, alpha=.9, beta=rate, mark=True)
        marked = memory.write(k, v, alpha=.9, beta=1., mark=True)
        with self.assertRaises(ValueError):
            marked.write(k, v, alpha=.9, beta=1., mark=True)
        with self.assertRaises(ValueError):
            marked.read(noise=np.nan)
        with self.assertRaises(ValueError):
            marked.read(mode='none')

    def test_streaming_against_all_reported_lags(self):
        rng = np.random.default_rng(211)
        n, p = 3, 64
        keys = unit(rng.normal(size=(n*192, 16))).reshape(n, 192, 16)
        _, r, _, _ = schedules()
        values, noise = [np.stack(x) for x in
                         zip(*(draw(range(901, 901+n), r, p, i) for i in (1, 2)), strict=True)]
        for beta in (.5, 1.):
            expected = path(keys, values, noise, r, beta)
            for refine, suffix in ((False, 'XL'), (True, 'XG')):
                trace = ProductTrace(np.zeros((2*n, 16, p)))
                for t in range(192):
                    key = np.tile(keys[:, t], (2, 1))
                    v = values[:, :, t].reshape(2*n, p)
                    rate = .5 if t < MARK else 1. if t == MARK else beta
                    trace = trace.write(key, v, mark=t == MARK, alpha=.995, beta=rate, refine=refine)
                    if t < MARK:
                        self.assertEqual(trace[1:], (None, None, None))
                    if t == MARK:
                        np.testing.assert_allclose(trace.direction,
                                                   (trace.state @ v[..., None])[..., 0], rtol=0., atol=1.e-14)
                    if t-MARK not in LAGS:
                        continue
                    lag = list(LAGS).index(t-MARK)
                    self.assertEqual(sum(x.size for x in trace[1:]), 2*n*33)
                    for mode in 'EZ':
                        result = trace.read(mode=mode, noise=.03*noise[:, :, lag].reshape(2*n, 16, p))
                        err = (result.reshape(2, n, p)-values[:, :, MARK])**2
                        goal = expected[:, lag, FIELDS.index(mode+'_'+suffix)]
                        np.testing.assert_allclose(err.sum(2).mean(0), goal, rtol=0., atol=1.e-12)

    def test_conditional_mean_at_mark_by_enumeration(self):
        # Dimension two, all 2^6 sign choices, two different patterns around the mark.
        rng = np.random.default_rng(2351)
        keys = unit(rng.normal(size=(7, 4)))
        signs = np.array(list(product((-1., 1.), repeat=6)))
        n = len(signs)
        for rates in [(.6, -.6), (-.4, .75)]:
            values = np.tile([1., 0.], (n, 1))
            states = np.zeros((n, 4, 2))
            truth = np.zeros((1, 4))
            for t in range(7):
                key = keys[t]
                r = rates[0] if t <= 3 else rates[1]
                if t:
                    normal = values[:, ::-1]*[-1., 1.]
                    values = r*values+np.sqrt(1.-r*r)*normal*signs[:, t-1:t]
                beta = 1. if t == 3 else .5
                factor = .995*(np.eye(4)-beta*np.outer(key, key))
                states, _ = write_with_prediction(states, np.tile(key, (n, 1)), values,
                                                  alpha=.995, beta=beta)
                if t <= 3:
                    truth = r*(truth @ factor)+beta*key
                    if t == 3:
                        target = values.copy()
                        measured = (states @ target[..., None])[..., 0]
                        prod = 1.
                else:
                    prod *= r
                    measured = measured @ factor+beta*prod*key
                    truth = truth @ factor+beta*prod*key
                if t >= 3:
                    oracle = (states @ target[..., None])[..., 0]
                    cond = np.repeat(oracle.reshape(8, 8, 4).mean(1), 8, axis=0)
                    np.testing.assert_allclose(cond, measured, rtol=0., atol=1.e-14)
                    np.testing.assert_allclose(oracle.mean(0), truth[0], rtol=0., atol=1.e-14)
                    error = np.mean((truth-oracle)**2-(measured-oracle)**2, 0)
                    np.testing.assert_allclose(error, np.mean((truth-measured)**2, 0),
                                               rtol=0., atol=1.e-14)

    def test_explicit_value_products_and_experiment_225_baselines(self):
        seeds = range(709, 711)
        measured = trial(seeds)
        estimated = reference.trial(seeds)
        np.testing.assert_allclose(measured, estimated, rtol=0., atol=1.e-10)
        _, baseline, _ = previous(seeds)
        np.testing.assert_allclose(measured[..., [0, 3, 6, 8, 11, 14]],
                                   baseline[..., [2, 3, 4, 7, 8, 9]], rtol=0., atol=1.e-11)
        for obs, exp, count in zip(metrics(measured), reference.summaries(estimated),
                                   (152, 1000), strict=True):
            self.assertEqual(list(obs), list(exp))
            self.assertEqual(len(obs), count)
            np.testing.assert_allclose(list(obs.values()), list(exp.values()), atol=1.e-10, rtol=0.)
        with self.assertRaises(ValueError):
            metrics(measured[:, :, :-1])
