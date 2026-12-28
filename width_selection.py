"""Experiment 208. Separate paired exchanges at the selection and allocation stages."""
import csv
from functools import partial
import sys

import numpy as np

from paired_intervals import simultaneous
from paired_width import (BLOCK, allocate, dataset, exchange, inputs_writer, matched_scores,
                          observations, optimize, read_high, read_policy, read_thresholds,
                          run, simulate)

TEST = range(724000, 789536)
PRIMARY = ('both_gap',)
SECONDARY = ('one_gap', 'either_gap', 'midpoint_gap', 'one_minus_both')
DETAILS = ('both_pairs', 'both_different', 'both_affected', 'one_pairs', 'one_different',
           'one_affected', 'predicted_both', 'predicted_one', 'predicted_midpoint',
           'curvature_credit', 'own', 'either_swap', 'midpoint')
FIELDS = PRIMARY+SECONDARY+DETAILS


def effects(old, own, draw, column, linear, predicted, quadratic):
    """Classify with old, then intervene on own. Include zeros and unmatched rows."""
    order, left = exchange(draw, column, np.ones(len(draw), dtype=bool))
    active = old > 0.
    both = active & active[order] & (order != np.arange(len(old)))
    one = active ^ active[order]
    swap = own[order]
    delta = own-swap
    midpoint = .5*(own+swap)

    def difference(x, signal):
        return (own-x)*(signal+quadratic*(own+x))

    actual_gap = difference(swap, linear)
    forecast_gap = difference(swap, predicted)
    mid_gap = difference(midpoint, linear).mean()
    paired, selected = [np.mean(mask*actual_gap) for mask in (both, one)]

    def loss(values):
        return np.mean(values*(linear+quadratic*values))

    curvature = np.mean(quadratic*delta**2)/4
    np.testing.assert_allclose([paired+selected, mid_gap, mid_gap],
                               [loss(own)-loss(swap), loss(own)-loss(midpoint),
                                (paired+selected)/2+curvature], rtol=0., atol=1e-15)

    def counts(mask):
        use = mask[left]
        changed = np.count_nonzero(use & (abs(delta[left]) > 1e-12))
        return np.count_nonzero(use), changed, int(changed > 0)

    return (paired, selected, actual_gap.mean(), mid_gap, selected-paired,
            *counts(both), *counts(one), (both*forecast_gap).mean(), (one*forecast_gap).mean(),
            difference(midpoint, predicted).mean(), curvature, loss(own), loss(swap),
            loss(midpoint))


def policies(data, threshold, linear, quadratic):
    values, draw, column = data
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    pred, q = values[2:]
    own = optimize(old, pred, q)
    return effects(old, own, draw, column, linear, pred, quadratic)


def report(out, pairs_out, rows, *, seeds=TEST):
    if len(rows) < 2:
        raise ValueError('need multiple common seeds')
    table = np.array(rows)
    if (table.shape != (len(rows), len(FIELDS)+3) or not np.isfinite(table).all()
            or not np.all(np.diff(table[:, 0]) > 0) or (table[:, 1:3] <= 0).any()):
        raise ValueError('expected finite, ordered observations with both groups')
    pairs = csv.writer(pairs_out, lineterminator='\n')
    pairs.writerow(['seed', 'strong_rows', 'weak_rows', *FIELDS])
    pairs.writerows(rows)
    x = table[:, 3:]
    rng = np.random.default_rng(208)
    draws = np.concatenate([np.mean(x[rng.integers(len(x), size=(100, len(x))), 0], axis=1)
                            for _ in range(200)])
    primary = np.quantile(draws, (.025, .975))
    _, _, low, high, multiple = simultaneous(x[:, 1:5], 208)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['scope', 'metric', 'seeds', 'common', 'strong_rows', 'weak_rows',
                     'mean', 'se', 'lower', 'upper', 'multiplier'])
    counts = table[:, 1:3].sum(0).astype(int)
    for j, (name, values) in enumerate(zip(FIELDS, x.T, strict=True)):
        if j == 0:
            scope, interval = 'primary', (*primary, '')
        elif j < 5:
            scope, interval = 'secondary', (low[j-1], high[j-1], multiple)
        else:
            scope, interval = 'description', ('', '', '')
        writer.writerow([scope, name, len(seeds), len(x), *counts, values.mean(),
                         values.std(ddof=1)/np.sqrt(len(x)), *interval])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out, inputs_out,
               seeds=TEST):
    if sum(n for n, _ in records) != len(seeds):
        raise ValueError('expected all evaluation seeds')
    score = partial(matched_scores, scale=scale, high=high, step=1-(policy[1]+policy[2][1])/2)
    rows = list(observations(records, scale, high, policy, thresholds, seeds,
                             evaluate=policies, score_fn=score, include_draw=True,
                             audit=inputs_writer(inputs_out)))
    report(out, pairs_out, rows, seeds=seeds)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with (open(sys.argv[7], 'w', newline='') as pairs, open(sys.argv[8], 'w', newline='') as inputs):
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs, inputs_out=inputs)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate, dataset_fn=dataset)
