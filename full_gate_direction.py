"""Choose the sign of a fixed output adjustment using only the full gate mean square."""
import sys
from functools import partial

import numpy as np

from gate_raise import (BLOCK, effects, evaluate_records, read_high, read_policy,
                        read_thresholds, run, selection_rate)

TEST = range(180600, 184696)
PRIMARY = ('vs_129', 'vs_132')
METRICS = (*PRIMARY, 'vs_137', 'vs_shuffle', 'vs_reverse', 'vs_all_up', 'vs_all_down',
           'active', 'steep', 'lowered', 'raised', 'changed', 'benefit', 'cost',
           'lowered_vs_129', 'raised_curve', 'lowered_curve')


def compare(dest, terms, scale, high, policy, thresholds):
    steep, whole, early, up, down, curve = effects(dest, terms, scale, high, policy, thresholds)
    # The prefix enters only the comparison to 137.
    chosen = np.where(whole, down, up)
    changed = whole & ~early
    rate = selection_rate(dest, steep.mean(0), whole)
    return np.stack([chosen, ~whole*up, changed*(down-up), chosen-rate*down-(1-rate)*up,
                     chosen-np.where(whole, up, down), chosen-up, chosen-down,
                     np.ones_like(up), steep, steep & whole, steep & ~whole, steep & changed,
                     np.maximum(-chosen, 0.), np.maximum(chosen, 0.), whole*down,
                     (steep & ~whole)*curve, (steep & whole)*curve], axis=-1).mean(0)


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
