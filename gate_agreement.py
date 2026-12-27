"""Compare intersection and union of two frozen output-gate decisions."""
import sys
from functools import partial

import numpy as np

import low_prefix as prior
from gate_shrink import BLOCK, evaluate_records, read_high, read_policy, run, selection_rate
from low_prefix import read_thresholds

TEST = range(167700, 171796)
METRICS = ('vs_129', 'vs_131', 'vs_132', 'vs_134', 'vs_union', 'vs_shuffle',
           'union_vs_129', 'union_vs_131', 'union_vs_shuffle', 'active', 'top', 'steep',
           'both', 'only_132', 'only_134', 'neither', 'benefit', 'cost')


def compare(dest, terms, scale, high, policy, thresholds):
    data = prior.compare(dest, terms, scale, high, policy, thresholds)
    m = dict(zip(prior.METRICS, data.T, strict=True))
    whole, first, _ = terms[-1] > thresholds[:, None]
    both = whole & ~first
    either = whole | ~first
    delta = m['vs_129']-m['vs_131']
    intersection = both*delta
    union = either*delta

    def shuffle(mask):
        return selection_rate(dest, m['steep'], mask)*delta

    # Relative to 132 or 134, only trajectories unique to that rule are skipped.
    return np.column_stack([intersection, intersection-delta, m['removed_loss'], -m['added_loss'],
                            intersection-union, intersection-shuffle(both), union, union-delta,
                            union-shuffle(either), m['active'], m['top'], m['steep'], m['both'],
                            m['removed'], m['added'], m['neither'], both*m['benefit'], both*m['cost']])


def experiment(out, records, scale, *, high, policy, thresholds):
    evaluate_records(out, records, scale, high, policy, thresholds, TEST, compare, METRICS)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, with_windows=True)
