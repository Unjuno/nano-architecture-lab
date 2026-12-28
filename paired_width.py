"""Test redraw-specific allocation by exchanging widths within matched key histories."""
import csv
from functools import partial
import sys

import numpy as np

from continuous_width import (BLOCK, allocate, observations, optimize, read_high, read_policy,
                              read_thresholds, report, run, scores, simulate)
from pulse_sample import dataset

TEST = range(577600, 610368)
METRICS = ('own_minus_swap', 'own', 'swap', 'predicted_gap', 'eligible_pairs',
           'different_pairs', 'affected', 'linear_gap', 'quadratic_gap')


def matched_scores(record, indices, *, scale, high, step):
    # The column identifies one key path, age, and gate shared by both redraws.
    return scores(record, indices, scale=scale, high=high, step=step), *indices


def exchange(draw, column, active):
    """Return a permutation exchanging only complete pairs of eligible redraws."""
    if not np.isin(draw, (0, 1)).all():
        raise ValueError('expected two redraws')
    first, second = (np.flatnonzero(active & (draw == i)) for i in (0, 1))
    for side in (first, second):
        if len(np.unique(column[side])) != len(side):
            raise ValueError('duplicate column in one redraw')
    _, left, right = np.intersect1d(column[first], column[second], return_indices=True)
    i, j = first[left], second[right]
    order = np.arange(len(draw))
    order[i], order[j] = j, i
    return order, i


def policies(data, threshold, linear, quadratic):
    values, draw, column = data
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    p, q = values[2:]
    new = optimize(old, p, q)
    order, left = exchange(draw, column, old > 0)
    swapped = new[order]
    own = np.mean(new*(linear+quadratic*new))
    other = np.mean(swapped*(linear+quadratic*swapped))
    delta = new-swapped
    first = np.mean(delta*linear)
    second = np.mean(delta*(new+swapped)*quadratic)
    predicted = np.mean(delta*(p+q*(new+swapped)))
    changed = np.count_nonzero(np.abs(delta[left]) > 1e-12)
    return (first+second, own, other, predicted, len(left), changed,
            int(changed > 0), first, second)


def inputs_writer(stream):
    """Archive sufficient coefficients for reproducing the allocation without replay."""
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['seed', 'column', 'draw', 'gate', 'forecast_linear',
                     'actual_linear', 'quadratic'])

    def audit(seed, data, threshold, linear, quadratic):
        (gate, _, p, q), draw, column = data
        # Only the linear term uses the forecast of the true signal.
        np.testing.assert_array_equal(q, quadratic)
        for inputs in zip(column, draw, gate, p, linear, q, strict=True):
            writer.writerow([seed, *inputs])
    return audit


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out, inputs_out=None):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 32768 evaluation seeds')
    step = 1-(policy[1]+policy[2][1])/2
    score_fn = partial(matched_scores, scale=scale, high=high, step=step)
    audit = inputs_writer(inputs_out) if inputs_out is not None else None
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=score_fn, include_draw=True,
                             audit=audit))
    report(out, pairs_out, rows, len(TEST), METRICS, 196)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with (open(sys.argv[7], 'w', newline='') as pairs_out,
          open(sys.argv[8], 'w', newline='') as inputs_out):
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out, inputs_out=inputs_out)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate, dataset_fn=dataset)
