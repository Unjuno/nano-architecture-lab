"""Assign fixed reductions by predicted quadratic loss, then evaluate on actual signals."""
import sys
from functools import partial

import numpy as np

from free_gradient_rank import (BLOCK, observations, read_high, read_policy, read_thresholds,
                                report, run, scores as slope_scores, simulate)
from oracle_rank import assignment
from output_mixture import BOOST, bounded_change
from reverse_rank import fractions, reverse_moments

TEST = range(485200, 493392)
METRICS = ('predicted_minus_slope', 'predicted', 'slope', 'shuffle', 'optimal',
           'predicted_minus_shuffle', 'predicted_minus_optimal', 'changed')


def scores(record, indices, *, scale, high, step):
    gate, slope, _ = slope_scores(record, indices, high=high)
    _, _, w, u, d, power, _, _, estimate = record[1]
    j = indices[1]
    _, _, low = bounded_change(BOOST*scale, u[j], d[j])
    raw, upper, right = bounded_change(high, u[j], d[j])
    free = w[j]*(raw == upper)
    shift = step*(low-right)
    a = power[indices]
    linear = (2*free*shift*(a*upper-estimate[indices])).sum(-1)
    quadratic = (free*a*shift**2).sum(-1)
    weight = free.sum(-1)
    return np.stack((gate, slope, linear/weight, quadratic/weight))


def policies(values, threshold, linear, quadratic):
    gate, slope, p, q = values
    widths, _ = fractions(gate, threshold)
    selected = assignment(p[:, None]*widths+q[:, None]*widths**2)
    first, second = reverse_moments(slope, widths)
    changed = not np.allclose(widths[selected], first, atol=1e-14, rtol=0)
    actual = linear[:, None]*widths+quadratic[:, None]*widths**2
    rows = np.arange(len(widths))
    predicted = actual[rows, selected].mean()
    ranked = np.mean(first*linear+second*quadratic)
    shuffle = actual.mean()
    optimal = actual[rows, assignment(actual)].mean()
    return (predicted-ranked, predicted, ranked, shuffle, optimal,
            predicted-shuffle, predicted-optimal, int(changed))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(scores, scale=scale, high=high, step=step)
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 185)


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
