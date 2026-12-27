"""Compare the strong-minus-weak quadratic terms on free and clipped H blocks."""
import csv
import sys
from functools import partial

import numpy as np

from curvature_replication import (BLOCK, PATTERNS, RHOS, direct_quadratic, read_high,
                                   read_policy, read_thresholds, run, simulate)
from pulse_groups import report_rows
from slope_mixture import routes

TEST = range(244900, 248996)


def split_terms(records, scale, high, policy, thresholds):
    cutoff, shared, ratios = policy
    step = 1-(shared+ratios[1])/2
    data = np.zeros((sum(n for n, _ in records), 2, 3))
    start = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            *inputs, gates, change = terms
            keep = (dest[:, 1] == RHOS.index(.98)) & (dest[:, 2] == PATTERNS.index('pulse'))
            if not np.all(change[keep] < 0):
                raise ValueError('expected falling key similarity')
            _, steep, _, clipped, _, gain = routes(*inputs, scale=scale, high=high, cutoff=cutoff)
            quadratic = 4*step**2*gain*steep[..., None]
            free, bound = [(quadratic*mask).sum((0, 2)) for mask in (~clipped, clipped)]
            pairs = np.column_stack([free, bound, steep.sum(0)])
            group = (gates[0] <= thresholds[0]).astype(int)
            np.add.at(data[start:start+n], (dest[keep, 0], group[keep]), pairs[keep])
        start += n
    free, bound, count = np.moveaxis(data, -1, 0)
    # Both contributions use all eligible rows, even when a block type is absent.
    return {name: np.stack([value, count], axis=-1) for name, value in
            [('contrast', free-bound), ('free', free), ('clipped', bound), ('total', free+bound)]}


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    parts = split_terms(records, scale, high, policy, thresholds)
    direct = direct_quadratic(records, scale, high, policy, thresholds)
    np.testing.assert_allclose(parts['total'][..., 0], direct, rtol=1e-10, atol=1e-20)
    writer = csv.writer(out, lineterminator='\n')
    for name, part in parts.items():
        report_rows(writer, part, prefix=name+'_', header=name == 'contrast')


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
