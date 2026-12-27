"""Replicate experiment 183 with random assignment as the primary comparator."""
import sys
from functools import partial

from free_gradient_rank import (BLOCK, observations, policies as original, read_high,
                                read_policy, read_thresholds, report, run, scores, simulate)

TEST = range(476800, 484992)
METRICS = ('free_minus_shuffle', 'free', 'shuffle', 'normalized',
           'free_minus_normalized', 'rank_changed')


def policies(values, threshold, linear, quadratic):
    vs_prior, free, shuffle, prior, vs_shuffle, changed = original(
        values, threshold, linear, quadratic)
    return vs_shuffle, free, shuffle, prior, vs_prior, changed


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=partial(scores, high=high), include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 184)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate)
