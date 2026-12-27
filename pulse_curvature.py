"""Separate the first and second order effects of lowering H from one."""
import csv
import sys
from functools import partial

from pulse_groups import (BLOCK, read_high, read_policy, read_thresholds, report_rows,
                          run, simulate, totals)

TEST = range(232200, 236296)


def components(data):
    total = data[..., :2]
    quadratic = data[..., [2, 1]]
    linear = total.copy()
    linear[..., 0] -= quadratic[..., 0]
    return {'quadratic': quadratic, 'linear': linear, 'total': total}


def experiment(out, records, scale, *, high, policy, thresholds):
    data = totals(records, scale, high, policy, thresholds, with_curve=True)
    if len(data) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    report_components(out, data)


def report_components(out, data):
    writer = csv.writer(out, lineterminator='\n')
    # Each call resets the bootstrap RNG so all components use the same seed draws.
    for name, part in components(data).items():
        report_rows(writer, part, prefix=name+'_', header=name == 'quadratic')


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
