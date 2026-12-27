"""Order fixed full-window widths by ascending first-half gate strength."""
import sys
from functools import partial

import numpy as np

from reverse_rank import (BLOCK, fractions, observations, read_high, read_policy,
                          read_thresholds, report, reverse_moments, run, simulate)

TEST = range(392800, 400992)
METRICS = ('prefix_minus_shuffle', 'prefix', 'shuffle', 'full', 'prefix_minus_full',
           'linear_gap', 'quadratic_gap', 'rank_changed')


def policies(gates, threshold, linear, quadratic):
    full, prefix = gates[:2]
    if not np.isfinite(prefix).all():
        raise ValueError('need finite ordering scores')
    widths, _ = fractions(full, threshold)
    first, second = reverse_moments(prefix, widths)
    full_first, full_second = reverse_moments(full, widths)
    changed = np.any(np.sign(prefix[:, None]-prefix) != np.sign(full[:, None]-full))
    early = np.mean(first*linear+second*quadratic)
    whole = np.mean(full_first*linear+full_second*quadratic)
    shuffled = widths.mean()*linear.mean()+np.mean(widths**2)*quadratic.mean()
    return (early-shuffled, early, shuffled, whole, early-whole,
            np.mean((first-widths.mean())*linear), np.mean((second-np.mean(widths**2))*quadratic), int(changed))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=lambda record, j: record[1][-2][:, j]))
    report(out, pairs_out, rows, len(TEST), METRICS, 174)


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
