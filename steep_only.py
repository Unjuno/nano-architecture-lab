"""Shrink the steep group's ratio alone and compare all four group choices."""
import sys
from functools import partial

import numpy as np

from shrink_slope import BLOCK, read_high, read_policy, routes, run
from shrink_slope import report as summarize_records

TEST = range(149500, 153596)
PRIMARY = ('vs_129', 'vs_130')
METRICS = (*PRIMARY, 'active', 'top', 'steep', 'vs_shallow_only', 'vs_shared', 'vs_swap',
           'changed', 'benefit_vs_129', 'cost_vs_129', 'benefit_vs_130', 'cost_vs_130',
           'steep_slope_before', 'steep_slope_after')


def compare(*terms, scale, high, policy):
    cutoff, shared, ratios = policy
    top, steep, swap, _, d, g = routes(*terms, scale=scale, high=high, cutoff=cutoff)
    delta, gain = d.sum(-1), g.sum(-1)
    original = ratios[steep.astype(int)]
    mid = (original+shared)/2
    chosen = np.where(steep, mid, original)
    exchanged = np.where(swap, (ratios[1]+shared)/2, ratios[0])

    def difference(x, y):
        return top*(x-y)*(delta+4*(x+y-1)*gain)

    before = steep*(delta+4*(2*original-1)*gain)
    after = steep*(delta+4*(2*chosen-1)*gain)
    a = difference(chosen, original)
    b = difference(chosen, mid)
    return np.stack([a, b, np.ones_like(delta), top, steep, a+b, difference(chosen, shared),
                     difference(chosen, exchanged), steep != swap, np.maximum(-a, 0.),
                     np.maximum(a, 0.), np.maximum(-b, 0.), np.maximum(b, 0.),
                     before, after], axis=-1).mean(0)


def report(out, records, scale, *, high, policy):
    summarize_records(out, records, scale, high=high, policy=policy, seeds=TEST,
                      evaluator=compare, metrics=METRICS, primary=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    run(TEST, partial(report, high=high, policy=policy), batch_size=BLOCK)
