"""Weighted mean squared output displacement on unclipped H blocks."""
import csv
import sys
from functools import partial

import numpy as np

from curvature_clip import (BLOCK, PATTERNS, RHOS, read_high, read_policy, read_thresholds,
                            run, simulate, split_terms)
from pulse_groups import METRICS, bootstrap, estimates

TEST = range(249200, 253296)


def weighted_terms(records, scale, high, policy, thresholds):
    cutoff, shared, ratios = policy
    step = 1-(shared+ratios[1])/2
    data = np.zeros((sum(n for n, _ in records), 2, 2))
    start = 0
    for n, record in records:
        if record is not None:
            dest, (p, c, w, u, d, a, _, gates, _) = record
            keep = (dest[:, 1] == RHOS.index(.98)) & (dest[:, 2] == PATTERNS.index('pulse'))
            steep = (p+scale*c < 0) & (-(p+2*scale*c) > cutoff)
            raw = u+high*d
            free = (raw >= 0) & (raw <= 2)
            low = np.clip(u+1.125*scale*d, 0., 2.)
            mass = steep[..., None]*free*w*a
            numerator = mass*(step*(raw-low))**2
            pairs = np.column_stack([term.sum((0, 2)) for term in (numerator, mass)])
            group = (gates[0] <= thresholds[0]).astype(int)
            np.add.at(data[start:start+n], (dest[keep, 0], group[keep]), pairs[keep])
        start += n
    return data


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = weighted_terms(records, scale, high, policy, thresholds)
    previous = split_terms(records, scale, high, policy, thresholds)['free']
    np.testing.assert_allclose(data[..., 0], previous[..., 0], rtol=1e-10, atol=1e-20)
    sums = data.sum(0)
    values = estimates(sums)
    lo, hi = bootstrap(data)
    quarters = estimates(data.reshape(4, -1, 2, 2).sum(1))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['metric', 'eligible_rows', 'seeds_with_mass', 'quadratic_sum', 'mass',
                     'mean', 'lower', 'upper', 'quarter_1', 'quarter_2', 'quarter_3', 'quarter_4'])
    for j, name in enumerate(METRICS):
        stats = [int(previous[:, j, 1].sum()), np.count_nonzero(data[:, j, 1]),
                 *sums[j]] if j < 2 else ['']*4
        writer.writerow([name, *stats, values[j], lo[j], hi[j], *quarters[:, j]])


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
