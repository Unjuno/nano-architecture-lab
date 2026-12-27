"""Compare gate ranks with the exact mean over permutations of identical widths."""
import sys
from functools import partial

import numpy as np

from rank_budget import (BLOCK, fractions, observations, read_high, read_policy,
                         read_thresholds, report, run, simulate)

TEST = range(376000, 384192)
METRICS = ('rank_minus_shuffle', 'rank', 'shuffle', 'linear_gap', 'quadratic_gap',
           'shuffle_minus_uniform')


def policies(scores, threshold, linear, quadratic):
    widths, _ = fractions(scores, threshold)
    first = widths.mean()
    second = np.mean(widths**2)
    ranked = np.mean(widths*(linear+widths*quadratic))
    # Each row receives each width with probability 1/n, including duplicate widths.
    shuffled = first*linear.mean()+second*quadratic.mean()
    return (ranked-shuffled, ranked, shuffled, np.mean((widths-first)*linear),
            np.mean((widths**2-second)*quadratic), widths.var()*quadratic.mean())


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST, evaluate=policies))
    report(out, pairs_out, rows, len(TEST), METRICS, 172)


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
