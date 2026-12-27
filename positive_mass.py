"""Separate positive-row frequency from conditional unclipped quadratic weight."""
import csv
import sys
from functools import partial

import numpy as np

from curvature_clip import (BLOCK, PATTERNS, RHOS, read_high, read_policy, read_thresholds,
                            routes, run, simulate)
from free_mass import collect_terms
from pulse_groups import report_rows

TEST = range(257800, 261896)


def row_inputs(record, scale, high, policy, thresholds):
    dest, terms = record
    *inputs, gates, _ = terms
    keep = (dest[:, 1] == RHOS.index(.98)) & (dest[:, 2] == PATTERNS.index('pulse'))
    _, steep, _, clipped, _, _ = routes(*inputs, scale=scale, high=high, cutoff=policy[0])
    w, a = inputs[2], inputs[5]
    mass = steep*(w*a*~clipped).sum(-1)
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('invalid row weight')
    group = (gates[0] <= thresholds[0]).astype(int)
    return dest, keep, group, steep, mass, (w*~clipped).sum(-1)


def row_terms(records, scale, high, policy, thresholds, *, with_weight=False, with_ratio=False):
    data = np.zeros((sum(n for n, _ in records), 2, 5 if with_ratio else 4 if with_weight else 3))
    start = 0
    for n, record in records:
        if record is not None:
            dest, keep, group, steep, mass, free_weight = row_inputs(
                record, scale, high, policy, thresholds)
            # Count positive redraws before combining paired rows or seeds.
            pairs = np.column_stack([mass.sum(0), (mass > 0).sum(0), steep.sum(0)])
            if with_weight or with_ratio:
                # Keep every free block in a positive row, even if its own a is zero.
                weight = (mass > 0)*free_weight
                pairs = np.column_stack([pairs, weight.sum(0)])
                if with_ratio:
                    ratio = np.divide(mass, weight, out=np.zeros_like(mass), where=mass > 0)
                    pairs = np.column_stack([pairs, ratio.sum(0)])
            np.add.at(data[start:start+n], (dest[keep, 0], group[keep]), pairs[keep])
        start += n
    return data


def experiment(out, records, scale, *, high, policy, thresholds):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('incomplete evaluation sample')
    data = row_terms(records, scale, high, policy, thresholds)
    previous = collect_terms(records, scale, high, policy, thresholds)
    np.testing.assert_allclose(data[..., [0, 2]], previous[..., 1:], rtol=1e-10, atol=1e-20)
    writer = csv.writer(out, lineterminator='\n')
    report_rows(writer, data[..., :2], prefix='conditional_')
    report_rows(writer, data[..., 1:], prefix='frequency_', header=False)
    report_rows(writer, data[..., [0, 2]], prefix='overall_', header=False)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    report = partial(experiment, high=high, policy=policy, thresholds=thresholds)
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
