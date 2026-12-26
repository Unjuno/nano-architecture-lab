import io
import itertools
import unittest

import numpy as np

from gate_reach import trace
from parity_shift import alignments, evaluate
from parity_threshold import record
from tail_intervention import interventions, report, scores


class TailInterventionTest(unittest.TestCase):
    levels = np.array([.76, .92, 1.15, 1.46])

    def setUp(self):
        rng = np.random.default_rng(47800)
        self.x = rng.random((8, 24, 8, 28, 4))
        self.x[..., 0] = rng.integers(4, size=self.x.shape[:-1])

    def test_exact_subset_moments(self):
        d = np.array([2., -3., 0., 4., 1., -2., -5.])
        draws = np.array([sum(row) for row in itertools.combinations(d, 4)])
        mean, second = interventions(d)['random']
        self.assertAlmostEqual(mean, draws.mean())
        self.assertAlmostEqual(second, (draws**2).mean())

    def test_partition_and_baselines(self):
        x = self.x
        y = scores(x, self.levels)
        old = record(x, self.levels)
        data = np.concatenate([old[..., 1:], alignments(x[..., 0])], axis=-1)
        ref = evaluate(data)
        for name, rule in [('joint', 'joint'), ('all', 'four_votes')]:
            np.testing.assert_allclose(y[name][..., 0], ref[rule][..., 2], atol=1e-14)
        np.testing.assert_allclose(y['tail'][..., 1]+y['rest'][..., 1], y['all'][..., 1],
                                   atol=1e-14)
        np.testing.assert_allclose(y['random'][..., 1], y['all'][..., 1]/7, atol=1e-14)

    def test_agrees_with_age_trace(self):
        x = self.x
        parts = trace(x, self.levels, by_age=True)[..., -1]
        for name, i in [('tail', -1), ('head', 0)]:
            ref = parts[..., i].reshape(len(x), 12, 2, 8)
            y = scores(x, self.levels)[name][:, :-1]
            np.testing.assert_allclose(y[..., 1], ref.mean((2, 3)), atol=1e-14)
            np.testing.assert_allclose(y[..., 5], (ref**2).mean((2, 3)), atol=1e-14)

    def test_reject_unpaired_codes(self):
        other = self.x.copy()
        other[0, 0, 0, 0, 0] = (other[0, 0, 0, 0, 0]+1) % 4
        with self.assertRaises(AssertionError):
            report(io.StringIO(), [self.x, other], self.levels)

    def test_paired_report_and_single_recheck(self):
        import csv
        other = self.x.copy()
        other[..., 1:3] *= .5
        out = io.StringIO()
        report(out, [self.x, other], self.levels)
        selected = {r['rho']: r for r in csv.DictReader(io.StringIO(out.getvalue()))
                    if r['method'] == 'tail' and r['before'] == 'all'}
        for field in ('vs_joint', 'vs_joint_se'):
            self.assertAlmostEqual(float(selected['0.98-0.93'][field]),
                                   .5*float(selected['0.98'][field]))
        out = io.StringIO()
        report(out, [self.x], self.levels, (.98,))
        self.assertEqual({r['rho'] for r in csv.DictReader(io.StringIO(out.getvalue()))}, {'0.98'})
