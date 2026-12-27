"""Assign the same reductions in reverse gate order, integrating tied scores."""
import sys
from functools import partial

import numpy as np

from rank_budget import (BLOCK, fractions, observations, read_high, read_policy,
                         read_thresholds, report, run, simulate)

TEST = range(384400, 392592)
METRICS = ('reverse_minus_shuffle', 'reverse', 'shuffle', 'linear_gap', 'quadratic_gap',
           'reverse_minus_rank', 'tie_variance_cost')


def reverse_moments(scores, widths):
    """Use each width once, averaging over permutations within each tied score."""
    order = np.argsort(scores)
    descending = np.sort(widths)[::-1]
    _, counts = np.unique(scores, return_counts=True)
    first = np.empty(len(scores))
    second = np.empty(len(scores))
    start = 0
    for count in counts:
        block = slice(start, start+count)
        indices = order[block]
        first[indices] = descending[block].mean()
        second[indices] = np.mean(descending[block]**2)
        start += count
    return first, second


def policies(scores, threshold, linear, quadratic):
    widths, _ = fractions(scores, threshold)
    first, second = reverse_moments(scores, widths)
    reverse = np.mean(first*linear+second*quadratic)
    shuffled = widths.mean()*linear.mean()+np.mean(widths**2)*quadratic.mean()
    ranked = np.mean(widths*(linear+widths*quadratic))
    return (reverse-shuffled, reverse, shuffled, np.mean((first-widths.mean())*linear),
            np.mean((second-np.mean(widths**2))*quadratic), reverse-ranked,
            np.mean((second-first**2)*quadratic))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST, evaluate=policies))
    report(out, pairs_out, rows, len(TEST), METRICS, 173)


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
