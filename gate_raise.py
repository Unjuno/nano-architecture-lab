"""Raise the steep ratio outside the intersection of two gate criteria."""
import sys
from functools import partial

import numpy as np

from gate_shrink import BLOCK, evaluate_records, read_high, read_policy, run, selection_rate
from low_prefix import read_thresholds
from shrink_slope import routes

TEST = range(172000, 176096)
PRIMARY = ('vs_129', 'vs_135')
METRICS = (*PRIMARY, 'vs_all_up', 'vs_shuffle', 'vs_down', 'two_way_vs_129',
           'two_way_vs_135', 'two_way_vs_raise', 'two_way_vs_shuffle', 'active', 'steep',
           'both', 'only_132', 'only_134', 'neither', 'only_132_loss', 'only_134_loss',
           'neither_loss', 'benefit', 'cost', 'down_vs_129', 'curvature_cost')


def effects(dest, terms, scale, high, policy, thresholds):
    cutoff, shared, ratios = policy
    r = ratios[1]
    step = (r-shared)/2
    if not (step > 0 and r+step <= 1):
        raise ValueError('expected a feasible positive upward step')
    *args, gates = terms
    if gates.shape != (3, len(dest)) or not np.isfinite(gates).all():
        raise ValueError('expected three finite gate statistics per pair')
    _, steep, _, _, d, g = routes(*args, scale=scale, high=high, cutoff=cutoff)
    whole = gates[0] > thresholds[0]
    early = gates[1] <= thresholds[1]
    # At a fixed ratio r the loss is exactly quadratic in the step.
    slope = d.sum(-1)+4*(2*r-1)*g.sum(-1)
    curve = 4*step**2*g.sum(-1)
    up = steep*(step*slope+curve)
    down = steep*(-step*slope+curve)
    return steep, whole, early, up, down, curve


def compare(dest, terms, scale, high, policy, thresholds):
    steep, whole, early, up, down, curve = effects(dest, terms, scale, high, policy, thresholds)
    both = whole & early
    only_full = whole & ~early
    only_first = ~whole & early
    neither = ~whole & ~early
    count = steep.mean(0)
    rate = selection_rate(dest, count, ~both)
    chosen = up*~both
    prior = down*both
    two_way = chosen+prior
    return np.stack([chosen, chosen-prior, chosen-up, chosen-rate*up, chosen-down*~both,
                     two_way, two_way-prior, two_way-chosen, two_way-rate*up-(1-rate)*down,
                     np.ones_like(up), steep, steep & both, steep & only_full, steep & only_first,
                     steep & neither, up*only_full, up*only_first, up*neither,
                     np.maximum(-chosen, 0.), np.maximum(chosen, 0.), down*~both,
                     curve*steep*~both], axis=-1).mean(0)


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
    run(TEST, report, batch_size=BLOCK, with_windows=True)
