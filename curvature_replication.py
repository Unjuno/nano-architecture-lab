"""Fixed-size replication with a direct check of the quadratic loss term."""
import sys
from functools import partial

import numpy as np

from pulse_curvature import (BLOCK, read_high, read_policy, read_thresholds, report_components,
                             run, simulate, totals)
from pulse_groups import PATTERNS, RHOS

TEST = range(236500, 244692)


def direct_quadratic(records, scale, high, policy, thresholds):
    """Check each seed's weighted squared output displacement without slope fitting."""
    cutoff, shared, ratios = policy
    step = 1-(shared+ratios[1])/2
    result = np.zeros((sum(n for n, _ in records), 2))
    start = 0
    for n, record in records:
        if record is not None:
            dest, (p, c, w, u, d, a, _, gate, _) = record
            keep = (dest[:, 1] == RHOS.index(.98)) & (dest[:, 2] == PATTERNS.index('pulse'))
            steep = (p+scale*c < 0) & (-(p+2*scale*c) > cutoff)
            low, upper = [np.clip(u+v*d, 0., 2.) for v in (1.125*scale, high)]
            loss = (w*a*(step*(upper-low))**2).sum(-1)
            group = (gate[0] <= thresholds[0]).astype(int)
            np.add.at(result[start:start+n], (dest[keep, 0], group[keep]),
                      (steep*loss).sum(0)[keep])
        start += n
    return result


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    data = totals(records, scale, high, policy, thresholds, with_curve=True)
    direct = direct_quadratic(records, scale, high, policy, thresholds)
    np.testing.assert_allclose(data[..., 2], direct, rtol=1e-10, atol=1e-20)
    report_components(out, data)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
