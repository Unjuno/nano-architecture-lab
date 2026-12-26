"""Separate key-correlation matching from the effect of position-specific decoding."""
import csv
import sys

import numpy as np

from correlation_limits import report as report_limits
from position_veto import (CASES, RHOS, SEEDS, STRESS, calibrate, changes, collect,
                           decisions, proposals, read_scales, read_tables)

TEST = range(49300, 49428)
MID = .95
EVAL = (*RHOS, MID)


def blend(low, high, weight):
    """Mix sufficient statistics before deciding whether to accept a proposal."""
    if not 0 <= weight <= 1:
        raise ValueError('interpolation only')
    def mix(a, b):
        np.testing.assert_array_equal(a[..., 0], b[..., 0])
        # The same proposed records underlie both endpoints, so do not double counts.
        result = a*(1-weight)+b*weight
        result[..., 0] = a[..., 0]
        return result
    return (tuple(mix(a, b) for a, b in zip(low[0], high[0], strict=True)),
            mix(low[1], high[1]))


def tables_for(rho, training):
    lo, hi = min(RHOS), max(RHOS)
    low, high = training[lo], training[hi]
    weight = (rho-lo)/(hi-lo)
    return {'low': low, 'high': high, 'mean': blend(low, high, .5),
            'matched': blend(low, high, weight), 'opposite': blend(low, high, 1-weight)}


FIELDS = ('proposed', 'accepted', 'vs_base', 'vs_all', 'vs_local', 'vs_opposite',
          'vs_mean', 'interaction', 'vs_low', 'vs_high', 'switch_vs_local', 'switch_vs_opposite')


def scores(x, levels, tables, expanded=False):
    _, delta, gain = changes(x, levels, all_records=expanded)
    proposed = proposals(gain)
    code = x[..., 0].astype(int)
    rules = {key: decisions(code, table) for key, table in tables.items()}
    def loss(flag):
        return np.where(proposed & flag, delta, 0.).sum(-1)
    losses = {key: [loss(flag) for flag in pair] for key, pair in rules.items()}
    all_loss = loss(True)
    n = proposed.sum(-1)
    rows = {}
    for key, pair in rules.items():
        for i, flag in enumerate(pair):
            d = losses[key][i]
            position = d-losses[key][0]
            other = losses['opposite'][i]-losses['opposite'][0]
            y = np.stack([n, (proposed & flag).sum(-1), d, d-all_loss, position,
                          d-losses['opposite'][i], d-losses['mean'][i], position-other,
                          d-losses['low'][i], d-losses['high'][i],
                          (proposed & (flag != pair[0])).sum(-1),
                          (proposed & (flag != rules['opposite'][i])).sum(-1)], axis=-1)
            pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
            rows[key, ('local', 'band')[i]] = np.concatenate(
                [pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)
    return rows


def report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'scope', 'training', 'method', 'schedule', 'before', 'after',
                     'offset', *FIELDS, *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))

    def emit(rho, scope, key, method, y):
        stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
        for label, row in zip(labels, stats, strict=True):
            writer.writerow([rho, scope, key, method, *label, *[f'{v:.10g}' for v in row]])

    first = {}
    for rho, x in zip(EVAL, samples, strict=True):
        if rho == RHOS[0]:
            codes = x[..., 0].copy()
        else:
            np.testing.assert_array_equal(codes, x[..., 0])
        tables = tables_for(rho, training)
        for scope in ('actual', 'expanded'):
            rows = scores(x, levels, tables, scope == 'expanded')
            for (key, method), y in rows.items():
                if key in ('matched', 'opposite', 'mean'):
                    emit(rho, scope, key, method, y)
                    if rho == RHOS[0]:
                        first[scope, key, method] = y
                    elif rho == RHOS[1]:
                        emit('endpoints', scope, key, method, (y+first[scope, key, method])/2)


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    scales = read_scales(sys.stdin)
    training = {r: calibrate(collect(r, SEEDS, scales), levels) for r in RHOS}
    samples = [collect(r, TEST, scales) for r in EVAL]
    report(sys.stdout, samples, levels, training)
    with open(sys.argv[2], "w") as stream:
        report_limits(stream, samples[:2], levels, training)
