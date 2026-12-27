"""Estimate the change in rounding-order advantage on identical trajectories."""
import sys
from functools import partial

import numpy as np

import rounded_keys as fixed
import shifted_keys as uniform
from shifted_keys import BITS, BLOCK, evaluate_records, read_high, read_policy, read_thresholds, run, simulate

TEST = range(215000, 219096)
FIELDS = ('fixed', 'uniform', 'attenuation', 'before_shift', 'after_shift',
          'flip_attenuation', 'gate_attenuation', 'decrease', 'increase')
METRICS = ('active', 'steep', *(f'b{b}_{field}' for b in BITS for field in FIELDS))
PRIMARY = tuple(f'b{b}_attenuation' for b in BITS)


def compare(dest, terms, scale, high, policy, thresholds):
    *inputs, dots = terms
    params = scale, high, policy, thresholds
    scores = fixed.from_products(dots)
    a = dict(zip(fixed.METRICS, fixed.compare(dest, (*inputs, scores), *params).T, strict=True))
    b = dict(zip(uniform.METRICS, uniform.compare(dest, terms, *params).T, strict=True))
    columns = [a['active'], a['steep']]
    for bits in BITS:
        key = f'b{bits}_'
        base = a[key+'before_vs_after']
        averaged = b[key+'before_vs_after']
        # Positive means the individual-rounding advantage shrinks under averaging.
        delta = averaged-base
        before = b[key+'before_vs_143']-a[key+'before_vs_143']
        after = b[key+'after_vs_143']-a[key+'after_vs_143']

        def alternate(strategy, fixed_strategy):
            reference = a[key+'before_'+fixed_strategy+'_vs_143']-a[key+'after_'+fixed_strategy+'_vs_143']
            return b[key+strategy+'_before_vs_after']-reference

        columns.extend([base, averaged, delta, before, after, alternate('flip', 'flip'),
                        alternate('gate', 'fallback'), delta*(dest[:, 1] == 0), delta*(dest[:, 1] == 1)])
    return np.column_stack(columns)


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
