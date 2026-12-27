"""Shrink frozen slope-specific output ratios halfway towards the shared ratio."""
import csv
import sys
from functools import partial

import numpy as np

from slope_mixture import (AGES, BLOCK, COUNT, PATTERNS, RHOS, loss, read_high, routes,
                           run, summarize)

TEST = range(145200, 149296)
PRIMARY = ('vs_shared', 'vs_slope')
METRICS = (*PRIMARY, 'active', 'top', 'steep', 'slope_vs_shared', 'vs_swap',
           'gain', 'shallow_vs_shared', 'steep_vs_shared', 'shallow_vs_slope', 'steep_vs_slope')


def read_policy(stream):
    row, = [r for r in csv.DictReader(stream) if r['sample'] == 'all']
    cutoff, shared, shallow, steep = (float(row[k]) for k in ('cutoff', 'shared', 'shallow', 'steep'))
    if not np.isfinite(cutoff) or cutoff < 0 or not all(0 <= x <= 1 for x in (shared, shallow, steep)):
        raise ValueError('invalid frozen slope policy')
    return cutoff, shared, np.array([shallow, steep])


def compare(*terms, scale, high, policy):
    cutoff, shared, ratios = policy
    top, steep, swap, _, d, g = routes(*terms, scale=scale, high=high, cutoff=cutoff)
    slope = ratios[steep.astype(int)]
    mid = (slope+shared)/2
    delta, gain = d.sum(-1), g.sum(-1)

    def risk(r):
        return top*loss(r, delta, gain)

    half = risk(mid)
    left = half-risk(shared)
    right = half-risk(slope)
    exchanged = risk((ratios[swap.astype(int)]+shared)/2)
    # Mean endpoint error minus the error of the mean output.
    benefit = top*gain*(slope-shared)**2
    return np.stack([left, right, np.ones_like(delta), top, steep, left-right,
                     half-exchanged, benefit, ~steep*left, steep*left, ~steep*right,
                     steep*right], axis=-1).mean(0)


def report(out, records, scale, *, high, policy, seeds=TEST, evaluator=compare,
           metrics=METRICS, primary=PRIMARY):
    result = np.zeros((len(seeds), len(PATTERNS), len(metrics)))
    start = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            values = evaluator(*terms, scale=scale, high=high, policy=policy)
            np.add.at(result[start:start+n], (dest[:, 0], dest[:, 2]), values)
        start += n
    if start != len(seeds):
        raise ValueError('incomplete evaluation sample')
    summarize(out, result/(COUNT*len(RHOS)*len(AGES)), metrics=metrics, primary_metrics=primary)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    run(TEST, partial(report, high=high, policy=policy), batch_size=BLOCK)
