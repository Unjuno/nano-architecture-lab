"""Split the strong-gate endpoint effect by the generator's direction."""
import sys
from functools import partial

import numpy as np

import gate_endpoint as endpoint
from key_direction import (BLOCK, RHOS, evaluate_records, read_high, read_policy,
                           read_thresholds, run, simulate)

TEST = range(223600, 227696)
PRIMARY = ('increase', 'decrease')
METRICS = (*PRIMARY, 'total', 'active', 'steep', 'strong_increase', 'strong_decrease',
           'weak_increase', 'weak_decrease', 'direction_mismatch')


def compare(dest, terms, scale, high, policy, thresholds):
    *inputs, change = terms
    if change.shape != (len(dest),) or not np.isfinite(change).all():
        raise ValueError('expected one finite key change per pair')
    if RHOS != (.98, .93) or not np.isin(dest[:, 1], [0, 1]).all():
        raise ValueError('unknown direction')
    values = endpoint.compare(dest, inputs, scale, high, policy, thresholds)
    m = dict(zip(endpoint.METRICS, values.T, strict=True))
    # Only the strong group differs from the all-H steep-group reference.
    delta = m['vs_all_high']
    increasing = dest[:, 1] == 1
    return np.column_stack([delta*increasing, delta*~increasing, delta, m['active'], m['steep'],
                            m['strong']*increasing, m['strong']*~increasing,
                            m['weak']*increasing, m['weak']*~increasing,
                            np.sign(change) != np.where(increasing, 1, -1)])


def experiment(out, records, scale, *, high, policy, thresholds):
    evaluate_records(out, records, scale, high, policy, thresholds, TEST, compare, METRICS,
                     primary=PRIMARY)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
