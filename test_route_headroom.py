import csv
import io
import unittest

import numpy as np

import amplitude_layout as layouts
import centered_read as adjacent
from layout_weight import TEST as PREVIOUS
from readout_strength import LENGTH, chain, trajectories
from route_headroom import (AGES, METRICS, RHOS, ROUTES, TEST, aggregate, compare, cosines,
                            overlap, predictions, simulate)


class RouteTest(unittest.TestCase):
    def test_frozen_paths(self):
        rng = np.random.default_rng(84024)
        keys = trajectories(84024, *RHOS, 1, AGES[:1], durations=(LENGTH,))[0, 0]
        corr = rng.uniform(-.6, .6, size=(1, LENGTH))
        values = np.stack([chain(rng.normal(size=(1, LENGTH+1, 16)), corr) for _ in range(2)])
        w, local, gain = rng.random((3, 1, 28))
        args = keys, values, w, local, (gain-.5)/4
        levels, beta = (.28, .23, .35), 1.39
        scores, target = simulate(*args, corr, codebook=(levels, beta))
        pred, linear, q = simulate(*args, corr, codebook=(levels, beta), with_loss=True)
        np.testing.assert_array_equal(pred, scores)
        np.testing.assert_allclose(target, .75*(linear+2.25*q), atol=1e-14)
        ref, truth, _ = layouts.simulate(*args, corr, codebook=levels)
        np.testing.assert_array_equal(target, truth)
        np.testing.assert_allclose(scores[:2], ref[-2:], atol=1e-15)
        old = layouts.variants(corr, levels)[layouts.MODES.index('early')]
        for i, history in enumerate((corr, old), 2):
            terms = adjacent.simulate(*args, history)
            np.testing.assert_allclose(scores[i], predictions(beta, *terms[:5])[1], atol=1e-15)

    def test_upper_bound(self):
        rng = np.random.default_rng(84025)
        scores = rng.normal(size=(4, 2, 96))
        target = rng.normal(size=(2, 96))
        target[:, :4] = 0.
        scores[1:, :, 4:8] = -scores[0, :, 4:8]
        data = compare(scores, target)
        def metric(key):
            return data[:, METRICS.index(key)]
        losses = np.where(scores < 0, target, 0.)
        for i, route in enumerate(ROUTES, 1):
            gain = metric(route+'_gain')
            oracle = losses[0]-np.minimum(losses[0], losses[i])
            np.testing.assert_allclose(gain, oracle.mean(0))
            np.testing.assert_allclose(metric(route+'_cost')-gain, metric(route+'_alternative'),
                                       atol=1e-14)
            self.assertTrue((gain <= metric('base_regret')).all())
            self.assertTrue((metric(route+'_average') >= -gain).all())
        np.testing.assert_allclose(metric('matched_minus_recent_gain'),
                                   metric('matched_gain')-metric('recent_gain'), atol=1e-14)

    def test_clustered_cosines(self):
        self.assertTrue(set(TEST).isdisjoint(PREVIOUS))
        rng = np.random.default_rng(84026)
        pred = rng.normal(size=(4, 2, 120))
        target = rng.normal(size=(2, 120))
        dest = np.column_stack([np.arange(120)%10, np.arange(120)%2,
                                np.arange(120)//10%2, np.arange(120)%4])
        data = aggregate(10, (dest, (pred, target)))
        out = io.StringIO()
        overlap(out, data, draws=500)
        row = next(r for r in csv.DictReader(io.StringIO(out.getvalue()))
                   if r['pattern']=='step' and r['contrast']=='neighbor_minus_recent')
        counts = np.random.default_rng(70506).multinomial(10, np.full(10, .1), size=500)
        errors = pred-target
        def ref(weights):
            w = weights[dest[:, 0]]*(dest[:, 2]==0)
            def dot(a, b):
                return (w*a*b).sum()
            def cosine(e):
                x = errors[0]
                return dot(x, e)/np.sqrt(dot(x, x)*dot(e, e))
            return cosine(errors[2])-cosine(errors[1])
        self.assertAlmostEqual(float(row['cosine_or_difference']), ref(np.ones(10)))
        self.assertAlmostEqual(float(row['lower']), np.quantile([ref(w) for w in counts], .025))
        with self.assertRaises(ValueError):
            cosines(np.zeros(3))
