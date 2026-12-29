"""Independent redraw classification, exact polynomial paths and sampler equivalence."""
import csv
import io
import unittest
from unittest.mock import patch

import numpy as np

import paired_pulse
import pulse_sample
import readout_strength as original
import transfer_width as model
import width_selection
from tools import verify_transfer_outputs, verify_transfer_width


class TransferWidthTest(unittest.TestCase):
    def test_two_causes_a_zeroed_choice_and_unmatched_rows(self):
        # Rejected, assigned zero, retained but optimized to zero, both kept, unmatched.
        assigned = np.array([.4, .6, .1, .3, .7, 0., .5, .2, .5])
        skip = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0], bool)
        t = np.array([.5, .6, 0., .3, 0., 0., 0., .2, .5])
        columns = np.array([1, 3, 4, 7, 1, 3, 4, 7, 9])
        draw = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0])
        a = np.linspace(-2., 2., len(t))
        c = np.linspace(.1, 1.1, len(t))
        result = model.effects(assigned, skip, t, draw, columns, a, -a, c)
        row = dict(zip(model.FIELDS, result, strict=True))
        self.assertEqual((row['one_pairs'], row['skipped_pairs'], row['zero_pairs']), (3, 2, 1))
        self.assertEqual((row['one_different'], row['skipped_different'], row['zero_different']),
                         (2, 1, 1))
        self.assertEqual(row['one_affected'], 1)

        def cost(w):
            return np.mean(w*(a+w*c))

        for group, sources in [('one', [0, 1, 2]), ('skipped', [0, 2]), ('zero', [1])]:
            moved = t.copy()
            for i in sources:
                moved[i], moved[i+4] = 0., t[i]
            self.assertAlmostEqual(row[group+'_gap'], cost(t)-cost(moved))
            for h in (.0001, .125, .33, .5, 1.):
                value = cost(t+h*(moved-t))
                line = h*row[group+'_slope']+h**2*row[group+'_curvature']
                self.assertAlmostEqual(line, value-cost(t), places=14)
        self.assertAlmostEqual(row['one_gap'], row['skipped_gap']+row['zero_gap'])
        old = np.where(skip, 0., assigned)
        self.assertAlmostEqual(row['pre_gap'], cost(old)-cost(old[[4, 5, 6, 3, 0, 1, 2, 7, 8]]))

    def test_no_change_and_invalid_masks(self):
        v = np.array([.2, .2, .4])
        d, j = np.array([0, 1, 0]), np.array([3, 3, 4])
        res = model.effects(v, np.zeros(3, bool), v, d, j, v, -v, v)
        np.testing.assert_array_equal(res[:-2], np.zeros(len(res)-2))
        self.assertEqual(res[-1], res[-2])
        with self.assertRaises(ValueError):
            model.effects(v, np.ones(3, bool), v, d, j, v, -v, v)
        with self.assertRaises(ValueError):
            model.effects(v, np.zeros(3, bool), v, d, j, v, -v, -v)

    def test_original_secondary_and_direct_mixed_costs(self):
        rng = np.random.default_rng(91127)
        n = 8
        gate = np.tile(np.linspace(.1, .9, n), 2)
        # A single minimum rank is needed to assign a width of exactly zero.
        gate[0] = .05
        group = gate > .68
        draw, columns = np.repeat([0, 1], n), np.tile(np.arange(n), 2)
        columns[0] = n
        counts = np.zeros(2)
        for _ in range(20):
            top = rng.uniform(.6, 1.8, (2*n, 5))
            low = top-rng.uniform(.2, .5, top.shape)
            weights = rng.uniform(.1, 1., top.shape)
            power = rng.uniform(.2, 1., top.shape)
            signal = rng.normal(size=top.shape)
            forecast = power*(top-rng.uniform(-.1, .11, top.shape))
            delta = .3*(low-top)

            def terms(x):
                return (2.*weights*delta*(power*top-x)).sum(-1)/weights.sum(-1)

            c = (weights*power*delta**2).sum(-1)/weights.sum(-1)
            a, predicted = terms(signal), terms(forecast)
            data = (np.stack([gate, gate, predicted, c]), draw, columns)
            result = model.policies(data, .68, a, c)
            earlier = width_selection.policies(data, .68, a, c)
            for i, j in [(0, 1), (9, 8), (10, 9), (11, 10), (21, 12)]:
                self.assertAlmostEqual(result[i], earlier[j])
            check = verify_transfer_outputs.direct(gate, group, columns, low, top,
                                                   weights, power, signal, forecast, .3)
            np.testing.assert_allclose(result, check[2:], atol=1.e-12, rtol=0.)
            counts += [result[13], result[17]]
        self.assertTrue((counts > 0).all())

    def test_batching_preserves_streams_and_labels(self):
        def proposals(seed, *_):
            selected = {2: [0, 0, 7], 3: [1, 4], 7: [2]}.get(seed, [])
            idx = np.asarray(selected, int)
            rng = np.random.default_rng(seed)
            c = rng.uniform(-.9, .9, (len(idx), original.LENGTH))
            return idx, c, *rng.uniform(size=(3, len(idx), 28))

        def echo(*args):
            return args

        def score(key, values, w, local, gain, corr, *, codebook):
            return (values[:, :, 0, 0], values[:, :, 1, 0], w, local, gain,
                    values[:, :, 2, 0], key[:, 0].T, corr.T, values[:, :, 4, 0])

        with (patch.object(original, 'candidates', side_effect=proposals),
              patch.object(paired_pulse, 'candidates', side_effect=proposals)):
            seeds = range(15)
            old, measured = original.sample(seeds, None, None, None, echo, with_corr=True,
                                            falling_pulse_only=True)
            dest, *inputs = paired_pulse.inputs(seeds, None, None, None)
            np.testing.assert_array_equal(old, dest)
            for a, b in zip(measured, inputs, strict=True):
                np.testing.assert_array_equal(a, b)
            records = paired_pulse.draw(seeds, None, None, None, None, score)
            for i, (count, record) in enumerate(records):
                part = seeds[6*i:6*i+6]
                baseline = pulse_sample.draw(part, None, None, None, None, score)
                self.assertEqual(count, len(part))
                if baseline is None:
                    self.assertIsNone(record)
                else:
                    np.testing.assert_array_equal(record[0], baseline[0])
                    for a, b in zip(baseline[1], record[1], strict=True):
                        np.testing.assert_array_equal(a, b)
            self.assertEqual(paired_pulse.draw(range(10, 14), None, None, None, None, score),
                             [(4, None)])

    def test_inference_families(self):
        rng = np.random.default_rng(9011)
        rows = [(i, 3, 4, *rng.normal(size=len(model.FIELDS))) for i in range(10)]
        out, pairs = io.StringIO(), io.StringIO()
        model.report(out, pairs, rows, seeds=range(100))
        table = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(tuple(r['metric'] for r in table), verify_transfer_width.FIELDS)
        self.assertEqual([r['scope'] for r in table], ['primary']+['secondary']*8+['description']*16)
        self.assertEqual([i for i, r in enumerate(table) if r['multiplier']], list(range(1, 9)))
        x = np.array(rows)[:, 3:12]
        ids = np.random.default_rng(241).integers(10, size=(20000, 10))
        draws = x[ids].mean(1)
        np.testing.assert_allclose([float(table[0][k]) for k in ('lower', 'upper')],
                                   np.percentile(draws[:, 0], [2.5, 97.5]))
        se = x.std(0, ddof=1)/np.sqrt(len(x))
        critical = np.quantile(abs((draws-x.mean(0))/se)[:, 1:].max(1), .95)
        self.assertAlmostEqual(float(table[1]['multiplier']), critical)
        for bad in (rows[:1], rows[::-1], rows*2):
            with self.assertRaises(ValueError):
                model.report(out, pairs, bad, seeds=range(100))
