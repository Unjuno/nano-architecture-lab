import io
import unittest

import numpy as np

import shrink_slope as model
import slope_mixture as prior
from test_slope_mixture import examples, policy


class ShrinkTest(unittest.TestCase):
    def test_frozen(self):
        for ids in (prior.TRAIN, prior.TEST):
            self.assertTrue(set(ids).isdisjoint(model.TEST))
        with open('slope_fit.csv') as stream:
            _, shared, ratios = model.read_policy(stream)
        np.testing.assert_allclose((shared+ratios)/2, [.6075008935641475, .9171959983153856])
        for value in ('nan', '-1', '1.1'):
            with self.assertRaises(ValueError):
                model.read_policy(io.StringIO('sample,cutoff,shared,shallow,steep\nall,1,.8,.4,'+value))

    def test_direct_and_paired(self):
        args = examples()
        p, _, w, u, d, a, b = args
        rule = policy()
        result = model.compare(*args, scale=5., high=9., policy=rule[:3])
        m = dict(zip(model.METRICS, result.T, strict=True))
        top = p <= -10
        r = np.where(p < -11, .9, .2)
        left = np.clip(u+5.625*d, 0., 2.)
        right = np.clip(u+9*d, 0., 2.)

        def risk(t):
            x = left+np.asarray(t)[..., None]*(right-left)
            return (top*(w*(a*x-b)**2).sum(-1)).mean(0)

        half = risk((r+.7)/2)
        swapped = np.where(top & top[::-1], r[::-1], r)
        for key, x in [('vs_shared', .7), ('vs_slope', r), ('vs_swap', (swapped+.7)/2)]:
            np.testing.assert_allclose(m[key], half-risk(x), atol=1e-14)
        np.testing.assert_allclose(m['gain'], (risk(.7)+risk(r))/2-half, atol=1e-14)
        for k in model.PRIMARY:
            np.testing.assert_allclose(m[k], m['shallow_'+k]+m['steep_'+k])
        old = prior.compare(np.zeros((4, 4), int), *args, scale=5., high=9., policy=rule)
        np.testing.assert_allclose(m['slope_vs_shared'], old[:, 0])
