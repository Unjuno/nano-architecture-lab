import csv
import io
import itertools
import unittest

import numpy as np

import gate_budget as model
import output_improvement


class GateBudgetTest(unittest.TestCase):
    def test_exact_uniform_subsets(self):
        changes = np.array([[-4., 1.], [1., .25], [3., .5], [-2., .75], [2., 1.]])
        for k in (1, 2, 4):
            data = np.array([[*block.sum(0), len(block)] for block in (changes[:k], changes[k:])])
            result = model.policies(data[None])[0]
            gate = changes[:k].sum(0)/len(changes)
            subsets = itertools.combinations(range(len(changes)), k)
            random = np.mean([changes[list(ids)].sum(0) for ids in subsets], axis=0)/len(changes)
            np.testing.assert_allclose(result, [(gate-random).sum(), gate.sum(), random.sum(),
                                                *(gate-random)], atol=1e-14)

    def test_common_seeds_and_paired_draws(self):
        data = np.array([[[2, 0, 1], [4, 0, 1]], [[0, 0, 0], [9, 0, 1]],
                         [[-4, 0, 1], [-2, 0, 1]]], float)
        out, pairs = io.StringIO(), io.StringIO()
        model.report(out, pairs, data, range(10, 13))
        self.assertEqual([r['seed'] for r in csv.DictReader(io.StringIO(pairs.getvalue()))],
                         ['10', '12'])
        r = next(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([float(r[k]) for k in ('mean', 'lower', 'upper')], [-.5]*3)

    def test_sample(self):
        self.assertGreater(min(model.TEST), max(output_improvement.TEST))
        self.assertEqual(len(model.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            model.experiment(None, [], 5., high=9., policy=None, thresholds=None, pairs_out=None)
