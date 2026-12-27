"""Distinguish gate selection from the generator's direction label."""
import sys
from functools import partial

import numpy as np

import gate_endpoint as endpoint
from gate_shrink import BLOCK, RHOS, evaluate_records, read_high, read_policy, run
from low_prefix import read_thresholds

TEST = range(197800, 201896)
PRIMARY = ('vs_direction', 'vs_within')
METRICS = (*PRIMARY, 'vs_within_age', 'vs_pooled', 'direction_vs_pooled', 'steep',
           'disagree', 'mixed', 'mixed_age', 'decrease', 'decrease_disagree',
           'increase_disagree', 'decrease_vs_within', 'increase_vs_within', 'vs_129')


def rates(dest, count, weak, columns):
    """Exact marginal assignment probabilities with fixed weak counts per stratum."""
    _, index = np.unique(dest[:, columns], axis=0, return_inverse=True)
    n = np.bincount(index, weights=count)
    k = np.bincount(index, weights=weak)
    return np.divide(k, n, out=np.zeros_like(k), where=n > 0)[index]


def compare(dest, terms, scale, high, policy, thresholds):
    if RHOS != (.98, .93) or not np.isin(dest[:, 1], [0, 1]).all():
        raise ValueError('expected decreasing then increasing cosine')
    scores = endpoint.compare(dest, terms, scale, high, policy, thresholds)
    m = dict(zip(endpoint.METRICS, scores.T, strict=True))
    decrease = dest[:, 1] == 0
    steep, weak = m['steep'], m['weak']
    # A decreasing cosine selects H, an increasing cosine selects the lower ratio.
    direction = np.where(decrease, m['vs_all_high'], m['vs_all_down'])
    disagree = np.where(decrease, m['strong'], weak)

    def matched(columns):
        rate = rates(dest, steep, weak, columns)
        difference = rate*m['vs_all_high']+(1-rate)*m['vs_all_down']
        return difference, steep*((rate > 0) & (rate < 1))

    within, mixed = matched([0, 1, 2])
    age, mixed_age = matched([0, 1, 2, 3])
    pooled = m['vs_shuffle']
    return np.column_stack([direction, within, age, pooled, pooled-direction, steep,
                            disagree, mixed, mixed_age, steep*decrease, disagree*decrease,
                            disagree*~decrease, within*decrease, within*~decrease, m['vs_129']])


def experiment(out, records, scale, *, high, policy, thresholds):
    evaluate_records(out, records, scale, high, policy, thresholds, TEST, compare, METRICS,
                     primary=PRIMARY, primary_patterns=('pulse',))


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, with_windows=True)
