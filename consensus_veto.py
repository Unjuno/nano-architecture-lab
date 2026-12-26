"""Accept local gain corrections only if both endpoint tables predict improvement."""
import csv
import sys

import numpy as np

from correlation_veto import (CASES, EVAL, RHOS, SEEDS, STRESS, blend, calibrate, changes,
                              collect, decisions, proposals, read_scales, read_tables)

TEST = range(49600, 49728)

FIELDS = ('proposed', 'accepted', 'vs_joint', 'vs_all', 'vs_mean', 'vs_random',
          'vs_random_mean', 'vs_distance', 'retention_margin', 'partial', 'partial_mean',
          'benefit', 'harm')


def choices(code, training):
    low, high = training[.93], training[.98]
    a, b = decisions(code, low), decisions(code, high)
    mean = decisions(code, blend(low, high, .5))[1]
    return {'both': a[1] & b[1], 'mean': mean, 'either': a[1] | b[1],
            'local_both': a[0] & b[0], 'low': a[1], 'high': b[1]}


def matched(delta, pool, k):
    """Expected sum when keeping k uniformly sampled proposals from each record."""
    n = pool.sum(-1)
    if np.any(k > n):
        raise ValueError('not enough candidates')
    return np.where(pool, delta, 0.).sum(-1)*(k/np.maximum(n, 1))


def scores(x, levels, training):
    baseline, delta, gain = changes(x, levels)
    proposed = proposals(gain)
    rules = choices(x[..., 0].astype(int), training)
    pool = proposed & rules['mean']
    if np.any(proposed & rules['both'] & ~pool):
        raise ValueError('consensus must be a subset of mean acceptance')
    n, m = proposed.sum(-1), pool.sum(-1)
    full = np.where(proposed, delta, 0.).sum(-1)
    mean = np.where(pool, delta, 0.).sum(-1)
    rows = {}
    for name, flag in rules.items():
        accepted = proposed & flag
        k = accepted.sum(-1)
        loss = np.where(accepted, delta, 0.)
        d = loss.sum(-1)
        # Only the intersection and mean are guaranteed subsets of the mean table.
        if name in ('both', 'mean'):
            contrast = d-matched(delta, pool, k)
            partial = (k > 0) & (k < m)
        else:
            contrast = partial = np.full_like(d, np.nan)
        y = np.stack([n, k, d, d-full, d-mean, d-matched(delta, proposed, k),
                      contrast, d+baseline, d+.1*baseline, (k > 0) & (k < n), partial,
                      np.minimum(loss, 0.).sum(-1), np.maximum(loss, 0.).sum(-1)], axis=-1)
        pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
        rows[name] = np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'schedule', 'before', 'after', 'offset', 'method', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))

    def emit(rho, rows):
        for name, y in rows.items():
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *['' if np.isnan(v) else f'{v:.10g}' for v in row]])

    for rho, x in zip(EVAL, samples, strict=True):
        rows = scores(x, levels, training)
        if rho == RHOS[0]:
            first = rows
            code = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(code, x[..., 0])
        emit(rho, rows)
        if rho == RHOS[1]:
            emit('endpoints', {key: (first[key]+rows[key])/2 for key in rows})


def outcomes(high, low, levels, training):
    """Cross-tabulate predictions and actual conditional improvement at both endpoints."""
    code = high[..., 0].astype(int)
    np.testing.assert_array_equal(code, low[..., 0])
    rules = choices(code, training)
    _, a, gain = changes(high, levels)
    _, b, other = changes(low, levels)
    np.testing.assert_array_equal(gain, other)
    eligible = proposals(gain)
    predicted = rules['high'].astype(int)*2+rules['low']
    actual = (a < 0).astype(int)*2+(b < 0)
    return eligible, predicted, actual, (a+b)/2


def breakdown(out, high, low, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['schedule', 'prediction', 'count', 'neither', 'low_only', 'high_only',
                     'both', 'contribution', 'contribution_se'])
    eligible, pred, actual, loss = outcomes(high, low, levels, training)
    groups = [('regular', slice(0, 2*len(CASES))), ('alternating', slice(2*len(CASES), None))]
    for group, section in groups:
        for i, name in enumerate(('neither', 'low_only', 'high_only', 'both')):
            mask = (eligible & (pred == i))[:, section]
            counts = np.bincount(actual[:, section][mask], minlength=4)
            contribution = (loss[:, section]*mask).sum(-1).mean((1, 2))
            writer.writerow([group, name, counts.sum(), *counts, contribution.mean(),
                             contribution.std(ddof=1)/np.sqrt(len(high))])


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    report(sys.stdout, (collect(r, TEST, scales) for r in EVAL), levels, training)
