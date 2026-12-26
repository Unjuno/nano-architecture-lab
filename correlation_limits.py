"""Diagnostic value of knowing rho for the same proposed intervention at both endpoints."""
import csv

import numpy as np

from position_veto import CASES, STRESS, changes, decisions, proposals

FIELDS = ('proposed', 'sign_flip', 'band_flip', 'both_flip', 'common_best',
          'separate_best', 'opportunity', 'covered', 'correct', 'wrong')


def limits(a, b, proposed, accept_a, accept_b):
    shared = np.minimum(0., (a+b)/2)
    separate = (np.minimum(0., a)+np.minimum(0., b))/2
    flip = a*b < 0
    switched = accept_a != accept_b
    value = np.where(flip, np.minimum(abs(a), abs(b))/2, 0.)
    right = (accept_a == (a < 0)) & (accept_b == (b < 0))
    return np.stack([proposed, proposed & flip, proposed & switched, proposed & flip & switched,
                     proposed*shared, proposed*separate, proposed*value,
                     proposed*switched*value, proposed*right*value,
                     proposed*switched*(~right)*value], axis=-1)


def scores(samples, levels, training, expanded):
    high, low = samples
    code = high[..., 0].astype(int)
    np.testing.assert_array_equal(code, low[..., 0])
    _, a, gain = changes(high, levels, all_records=expanded)
    _, b, other = changes(low, levels, all_records=expanded)
    np.testing.assert_array_equal(gain, other)
    y = limits(a, b, proposals(gain), decisions(code, training[.98])[1],
               decisions(code, training[.93])[1]).sum(-2)
    pairs = y.reshape(len(y), -1, 2, y.shape[-2], len(FIELDS)).mean((2, 3))
    return np.concatenate([pairs, pairs[:, :len(CASES)].mean(1, keepdims=True)], axis=1)


def report(out, samples, levels, training):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['scope', 'schedule', 'before', 'after', 'offset', *FIELDS,
                     *[k+'_se' for k in FIELDS]])
    labels = [('regular', a, b, '') for a, b in CASES]
    labels.extend(('alternating', s, s, offset) for s, offset in STRESS)
    labels.append(('regular', 'all', 'all', ''))
    for scope in ('actual', 'expanded'):
        y = scores(samples, levels, training, scope == 'expanded')
        stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
        for label, row in zip(labels, stats, strict=True):
            writer.writerow([scope, *label, *[f'{v:.10g}' for v in row]])
