"""Allocate a fixed output reduction by average gate rank within each seed."""
import csv
import sys
from functools import partial

import numpy as np

from paired_output_loss import BLOCK, read_high, read_policy, read_thresholds, row_effects, run, simulate

TEST = range(367600, 375792)
METRICS = ('rank_minus_gate', 'rank', 'gate', 'uniform', 'rank_minus_uniform',
           'linear_gap', 'quadratic_gap')


def fractions(scores, threshold):
    scores = np.asarray(scores)
    gate = (scores > threshold).astype(float)
    p = gate.mean()
    if not 0 < p < 1 or not np.isfinite(scores).all():
        raise ValueError('need finite scores in both groups')
    # Wins minus losses equals twice the average rank minus n+1, including ties.
    centered = np.sign(scores[:, None]-scores).sum(1)/(len(scores)-1)
    rank = p+min(p, 1-p)*centered
    return rank, gate


def policies(scores, threshold, linear, quadratic):
    rank, gate = fractions(scores, threshold)
    def loss(t):
        return np.mean(t*(linear+t*quadratic))
    ranked, concentrated, uniform = map(loss, (rank, gate, gate.mean()))
    return (ranked-concentrated, ranked, concentrated, uniform, ranked-uniform,
            np.mean((rank-gate)*linear), np.mean((rank**2-gate)*quadratic))


def observations(records, scale, high, policy, thresholds, seeds, *,
                 evaluate=policies, score_fn=None, include_draw=False, audit=None):
    start = 0
    for n, record in records:
        if record is not None:
            dest, keep, group, valid, values = row_effects(record, scale, high, policy, thresholds)
            gates = record[1][-2]
            for i in range(n):
                rows = valid & keep & (dest[:, 0] == i)
                draw, j = np.nonzero(rows)
                k = np.count_nonzero(group[j] == 0)
                if 0 < k < len(j):
                    indices = (draw, j) if include_draw else j
                    scores = gates[0, j] if score_fn is None else score_fn(record, indices)
                    inputs = (scores, thresholds[0], *(v[rows] for v in values))
                    result = evaluate(*inputs)
                    if audit is not None:
                        audit(seeds[start+i], *inputs)
                    yield seeds[start+i], k, len(j)-k, *result
        start += n


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST))
    report(out, pairs_out, rows, len(TEST), METRICS, 171)


def report(out, pairs_out, rows, sample_size, metrics, rng_seed):
    if len(rows) < 2:
        raise ValueError('need at least two common seeds')
    writer = csv.writer(pairs_out, lineterminator='\n')
    writer.writerow(['seed', 'strong_rows', 'weak_rows', *metrics])
    writer.writerows(rows)
    values = np.array(rows)[:, 3:]
    rng = np.random.default_rng(rng_seed)
    draws = np.empty((20000, len(metrics)))
    for i in range(0, len(draws), 200):
        ids = rng.integers(len(rows), size=(200, len(rows)))
        draws[i:i+200] = values[ids].mean(1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'seeds', 'common', 'strong_rows', 'weak_rows', 'mean', 'lower', 'upper'])
    counts = np.array(rows)[:, 1:3].sum(0).astype(int)
    for j, name in enumerate(metrics):
        writer.writerow([name, sample_size, len(rows), *counts, values[:, j].mean(), lo[j], hi[j]])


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
