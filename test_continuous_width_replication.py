import unittest
from unittest.mock import patch

import continuous_width as original
import continuous_width_replication as replication


class ContinuousReplicationTest(unittest.TestCase):
    def test_sample(self):
        self.assertGreater(min(replication.TEST), max(original.TEST))
        self.assertEqual(len(replication.TEST), 8192)
        with self.assertRaisesRegex(ValueError, '8192'):
            original.experiment(None, [(8192, None)], 1., high=2., policy=None,
                                thresholds=None, pairs_out=None, seeds=replication.TEST[:-1])

    def test_frozen_design(self):
        with patch.object(original, 'observations', return_value=[]) as collect, \
                patch.object(original, 'report') as report:
            original.experiment(None, [(8192, None)], 1., high=2., policy=(0., .5, [0., .75]),
                                thresholds=None, pairs_out=None, seeds=replication.TEST,
                                rng_seed=replication.RNG_SEED)
        self.assertEqual(collect.call_args.args[-1], replication.TEST)
        self.assertIs(collect.call_args.kwargs['evaluate'], original.policies)
        fn = collect.call_args.kwargs['score_fn']
        self.assertIs(fn.func, original.scores)
        self.assertEqual(fn.keywords['step'], .375)
        self.assertEqual(original.METRICS[0], 'continuous_minus_skip')
        report.assert_called_once_with(None, None, [], 8192, original.METRICS, 193)
