import unittest
from unittest.mock import patch

import high_gradient_rank as original
import high_gradient_replication as replication


class ReplicationTest(unittest.TestCase):
    def test_disjoint_sample(self):
        self.assertEqual(len(replication.TEST), len(original.TEST))
        self.assertGreater(min(replication.TEST), max(original.TEST))
        with self.assertRaisesRegex(ValueError, '8192'):
            original.experiment(None, [(8192, None)], 1., high=2., policy=None,
                                thresholds=None, pairs_out=None, seeds=replication.TEST[:-1])

    def test_frozen_policy(self):
        with patch.object(original, 'observations', return_value=[]) as collect, \
                patch.object(original, 'report') as report:
            original.experiment(None, [(8192, None)], 1., high=2., policy=None,
                                thresholds=None, pairs_out=None, seeds=replication.TEST,
                                rng_seed=replication.RNG_SEED)
        self.assertEqual(collect.call_args.args[-1], replication.TEST)
        self.assertIs(collect.call_args.kwargs['evaluate'], original.policies)
        self.assertIs(collect.call_args.kwargs['score_fn'].func, original.scores)
        self.assertTrue(collect.call_args.kwargs['include_draw'])
        report.assert_called_once_with(None, None, [], 8192, original.METRICS, 181)
