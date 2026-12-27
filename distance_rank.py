"""Give larger reductions to rows whose bounded output multipliers differ less."""
import sys
from functools import partial

import numpy as np

from oracle_rank import (BLOCK, assignment, fractions, observations, read_high,
                         read_policy, read_thresholds, report, run, simulate)
from output_mixture import BOOST, bounded_change
from reverse_rank import reverse_moments

TEST = range(426400, 434592)
METRICS = ('distance_minus_shuffle', 'distance', 'shuffle', 'optimal',
           'distance_minus_optimal', 'linear_gap', 'quadratic_gap')


def scores(record, j, *, scale, high):
    _, _, weights, local, gain, _, _, gates, _ = record[1]
    u, d = local[j], gain[j]
    _, low, _ = bounded_change(BOOST*scale, u, d)
    raw, upper, _ = bounded_change(high, u, d)
    free = weights[j]*(raw == upper)
    total = free.sum(-1)
    if not np.all(total > 0):
        raise ValueError('need positive unclipped weight')
    distance = (free*(upper-low)**2).sum(-1)/total
    return np.stack((gates[0, j], distance))


def policies(values, threshold, linear, quadratic):
    gate, distance = values
    if not np.isfinite(distance).all():
        raise ValueError('need finite distances')
    widths, _ = fractions(gate, threshold)
    first, second = reverse_moments(distance, widths)
    ranked = np.mean(first*linear+second*quadratic)
    cost = linear[:, None]*widths + quadratic[:, None]*widths**2
    shuffle = cost.mean()
    optimal = cost[np.arange(len(widths)), assignment(cost)].mean()
    return (ranked-shuffle, ranked, shuffle, optimal, ranked-optimal,
            np.mean((first-widths.mean())*linear),
            np.mean((second-np.mean(widths**2))*quadratic))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=partial(scores, scale=scale, high=high)))
    report(out, pairs_out, rows, len(TEST), METRICS, 178)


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
