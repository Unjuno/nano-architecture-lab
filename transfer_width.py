"""Experiment 241. Move mass from the selected redraw to its matched partner."""
import csv
from functools import partial
import sys

import numpy as np

from paired_intervals import simultaneous
from paired_pulse import dataset
from paired_width import (BLOCK, allocate, exchange, inputs_writer, matched_scores, observations,
                          optimize, read_high, read_policy, read_thresholds, run, simulate)

TEST = range(1173900, 1239436)
SECONDARY = ('skipped_gap', 'zero_gap', 'skipped_minus_zero', 'pre_gap', 'one_minus_pre',
             'one_slope', 'skipped_slope', 'zero_slope')
GROUPS = ('one', 'skipped', 'zero')
DETAILS = tuple(m+'_'+k for m in GROUPS for k in ('pairs', 'different', 'affected', 'curvature'))+(
    'predicted_gap', 'midpoint_gap', 'own', 'exchange')
FIELDS = ('one_gap', *SECONDARY, *DETAILS)


def effects(assigned, skip, own, draw, column, linear, predicted, quadratic):
    """Only one member has a positive width immediately before continuous optimization."""
    old = np.where(skip, 0., assigned)
    if not (np.all(assigned >= 0.) and np.all(~skip | (assigned > 0.))
            and np.all((old > 0.) | (own == 0.)) and np.all(quadratic >= 0.)):
        raise ValueError('invalid assignment, rejected rows, or curvature')
    partner, _ = exchange(draw, column, np.ones(len(draw), dtype=bool))
    selected = (old > 0.) & (old[partner] == 0.)
    rejected = selected & skip[partner]
    excluded = selected & (assigned[partner] == 0.)
    if not np.array_equal(rejected ^ excluded, selected):
        raise ArithmeticError('incomplete partition')

    def terms(width, use):
        # Each pair contributes once, from its retained member. Unaffected
        # rows still enter the denominator, just as in experiment 208.
        t = np.where(use, width, 0.)
        slope = np.mean(t*(linear[partner]-linear-2.*quadratic*t))
        curvature = np.mean((quadratic+quadratic[partner])*t*t)
        return -(slope+curvature), slope, curvature

    cases = (selected, rejected, excluded)
    (one, skipped, zero), slopes, curves = zip(*(terms(own, mask) for mask in cases), strict=True)
    pre = terms(old, selected)[0]
    stats = []
    for mask, curve in zip(cases, curves, strict=True):
        changed = np.count_nonzero(mask & (abs(own) > 1.e-12))
        stats.extend([int(mask.sum()), changed, int(changed > 0), curve])
    move = selected | selected[partner]
    swap = np.where(move, own[partner], own)

    def score(w, x=linear):
        return (w*(x+w*quadratic)).mean()

    actual, other = score(own), score(swap)
    forecast = score(own, predicted)-score(swap, predicted)
    half = score(own)-score((own+swap)/2.)
    np.testing.assert_allclose([one, one, half, own.sum()],
                               [skipped+zero, actual-other, .5*one+.25*curves[0], swap.sum()],
                               rtol=1.e-14, atol=1.e-15)
    return (one, skipped, zero, skipped-zero, pre, one-pre, *slopes, *stats,
            forecast, half, actual, other)


def policies(data, threshold, linear, quadratic):
    values, draw, column = data
    assigned, skip = allocate(values, threshold)
    old = np.where(skip, 0., assigned)
    p, q = values[2:]
    own = optimize(old, p, q)
    return effects(assigned, skip, own, draw, column, linear, p, quadratic)


def report(out, pairs_out, rows, *, seeds=TEST):
    table = np.asarray(rows)
    if (len(rows) < 2 or table.shape != (len(rows), len(FIELDS)+3)
            or not np.isfinite(table).all() or not (np.diff(table[:, 0]) > 0).all()
            or (table[:, 1:3] <= 0).any() or any(r[0] not in seeds for r in rows)):
        raise ValueError('incomplete common-seed table')
    pairs = csv.writer(pairs_out, lineterminator='\n')
    pairs.writerow(['seed', 'strong_rows', 'weak_rows', *FIELDS])
    pairs.writerows(rows)
    x = table[:, 3:]
    rng = np.random.default_rng(241)
    draws = np.concatenate([rng.choice(x[:, 0], (100, len(x))).mean(1) for _ in range(200)])
    primary = np.quantile(draws, [.025, .975])
    end = len(SECONDARY)+1
    _, _, low, high, multiple = simultaneous(x[:, 1:end], 241, count_repeats=True)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['scope', 'metric', 'seeds', 'common', 'strong_rows', 'weak_rows',
                     'mean', 'se', 'lower', 'upper', 'multiplier'])
    counts = table[:, 1:3].sum(0).astype(int)
    for j, (name, column) in enumerate(zip(FIELDS, x.T, strict=True)):
        if j == 0:
            scope, interval = 'primary', (*primary, '')
        elif j < end:
            scope, interval = 'secondary', (low[j-1], high[j-1], multiple)
        else:
            scope, interval = 'description', ('', '', '')
        writer.writerow([scope, name, len(seeds), len(rows), *counts, column.mean(),
                         column.std(ddof=1)/np.sqrt(len(x)), *interval])


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out, inputs_out,
               seeds=TEST):
    if sum(n for n, _ in records) != len(seeds):
        raise ValueError('incomplete sample')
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
