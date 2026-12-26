import io
import unittest

import numpy as np

import clipped_threshold as model
import direction_threshold as prior
import route_threshold
from test_route_threshold import example


class ClipTest(unittest.TestCase):
    def test_symmetric_training_only(self):
        cuts = np.arange(11)/10
        delta = np.array([1.]*10+[-100.])
        self.assertEqual(model.fit(cuts, delta, False), (1., None))
        self.assertEqual(model.fit(cuts, delta, True), (-1., 1.))
        self.assertEqual(model.fit(cuts, -delta, True)[0], .95)
        self.assertEqual(model.fit(cuts[:0], delta[:0], True), (-1., None))

    def test_refit_by_seed(self):
        seed = np.arange(48)%16
        cuts = np.arange(48)/48
        delta = np.random.default_rng(107).normal(size=48)
        t, _, _, lo, hi, count, trim, changed = model.sensitivity(
            seed, cuts, delta, np.arange(16), True)
        def direct(removed):
            keep = ~np.isin(seed, removed)
            y = delta[keep]
            bound = np.percentile(abs(y), 90)
            return model.optimum(cuts[keep], np.sign(y)*np.minimum(abs(y), bound))
        ref = [direct(i) for i in range(16)]
        self.assertEqual((lo, hi), (min(ref), max(ref)))
        def flips(x):
            return ((cuts <= t) != (cuts <= x)).sum()
        self.assertEqual(count, max(map(flips, ref)))
        self.assertEqual(trim, direct(np.argsort(abs(delta.reshape(3, 16)).max(0))[-10:]))
        self.assertEqual(changed, flips(trim))

    def test_raw_score_and_nested_switches(self):
        for seeds in (model.TRAIN, prior.TEST, route_threshold.TEST):
            self.assertTrue(set(model.TEST).isdisjoint(seeds))
        records = [(16, example())]
        self.assertEqual(model.train(io.StringIO(), records)[:3], prior.train(io.StringIO(), records))
        for u, d in ((.3, .7), (1., -1.), (-1., 1.)):
            values = model.aggregate(16, example(), (.1, .3, .7, u, d))
            m = dict(zip(model.METRICS, np.moveaxis(values, -1, 0)))
            np.testing.assert_allclose(m['vs_raw'], m['up_vs_raw']+m['down_vs_raw'], atol=1e-15)
            dest, (scores, y) = example()
            a, b = prior.paths(scores)
            cut = prior.boundary(a, b)
            split = (a < 0) != (b < 0)
            use_b = split & (cut <= np.where(b < 0, u, d))
            raw = split & (cut <= np.where(b < 0, .3, .7))
            norm = model.COUNT*len(model.RHOS)*len(model.AGES)*len(y)
            self.assertAlmostEqual(m['vs_base'].sum()*norm,
                                   np.where(use_b, np.where(b < 0, y, -y), 0).sum())
            self.assertAlmostEqual((m['up_changed']+m['down_changed']).sum()*norm,
                                   (use_b != raw).sum())
