"""Average top gains before clipping or average paired outputs after clipping."""
import csv
import sys
from functools import partial

import numpy as np

from bounded_gain import bounded_change
from fit_top_gain import (AGES, BLOCK, BOOST, COUNT, PATTERNS, RHOS, decisions, fixed_gain,
                          run, summarize)

TEST = range(132300, 136396)
PRIMARY = ('mid_vs_low', 'mid_vs_high', 'mid_vs_output')
METRICS = (*PRIMARY, 'active', 'top', 'low_clipped', 'mid_clipped', 'high_clipped',
           'changed', 'high_vs_low', 'output_vs_low', 'output_vs_high', 'curvature_gain',
           'changed_vs_low', 'unchanged_vs_low', 'changed_vs_high', 'unchanged_vs_high',
           'order_benefit', 'order_cost')


def read_high(stream):
    high, = [float(r['scale']) for r in csv.DictReader(stream)
             if r['group'] == 'top' and r['sample'] == 'all']
    if not np.isfinite(high) or high <= 0:
        raise ValueError('expected a finite positive top gain')
    return high


def compare(pred, curvature, *terms, scale, high):
    low = BOOST*scale
    if not np.isfinite(high) or high <= low:
        raise ValueError('expected ordered endpoints')
    decisions(pred, curvature, *terms, scale=scale)
    top = fixed_gain(pred, curvature, scale) == scale
    w, u, d, a, b = terms

    def apply(t):
        raw, bounded, change = bounded_change(t, u, d)
        return change, (raw != bounded) & (w > 0)

    left, lc = apply(low)
    mid, mc = apply((low+high)/2)
    right, rc = apply(high)
    # With the same proposal, the output is affine between clipping boundaries.
    output = np.where(lc | rc, (left+right)/2, mid)
    changed = top & ((mid != output) & (w > 0)).any(-1)

    def difference(x, y):
        return top*(w*(x-y)*((2*u+x+y)*a-2*b)).sum(-1)

    dl = difference(mid, left)
    dh = difference(mid, right)
    order = difference(mid, output)
    gain = top*(w*a*(right-left)**2).sum(-1)/4
    return np.stack([dl, dh, order, np.ones_like(pred), top, top & lc.any(-1),
                     top & mc.any(-1), top & rc.any(-1), changed, difference(right, left),
                     difference(output, left), difference(output, right), gain,
                     changed*dl, ~changed*dl, changed*dh, ~changed*dh,
                     np.maximum(-order, 0.), np.maximum(order, 0.)], axis=-1).mean(0)


def aggregate(n, record, scale, high):
    result = np.zeros((n, len(PATTERNS), len(METRICS)))
    if record is not None:
        dest, terms = record
        values = compare(*terms, scale=scale, high=high)
        np.add.at(result, (dest[:, 0], dest[:, 2]), values)
    return result/(COUNT*len(RHOS)*len(AGES))


def report(out, records, scale, high):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = np.concatenate([aggregate(n, r, scale, high) for n, r in records])
    summarize(out, data, metrics=METRICS, primary_metrics=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    run(TEST, partial(report, high=high), batch_size=BLOCK)
