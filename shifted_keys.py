"""Integrate both rounding orders over a uniform common grid origin."""
import sys
from functools import partial

import numpy as np

from key_direction import (BLOCK, effects, evaluate_records, read_high, read_policy,
                           read_thresholds, run, simulate_blocks)

TEST = range(210700, 214796)
BITS = (3, 4)


def simulate(keys, *args, codebook):
    terms = simulate_blocks(keys, *args, codebook=codebook, with_blocks=True, with_windows=True)
    dots = (keys[:, :-1]*keys[:, 1:]).sum(-1)
    return (*terms, dots)


FIELDS = ('before_tie', 'after_tie', 'before_mismatch', 'after_mismatch', 'disagree',
          'before_vs_143', 'after_vs_143', 'before_vs_after', 'flip_before_vs_after',
          'gate_before_vs_after', 'before_gate_vs_143', 'after_gate_vs_143')
METRICS = ('active', 'steep', *(f'b{b}_{k}' for b in BITS for k in FIELDS))
PRIMARY = tuple(f'b{b}_before_vs_after' for b in BITS)


def probabilities(dots, bits):
    """Return P(nonnegative), P(tie) for each order and P(disagree) on one shared grid."""
    if dots.ndim != 2 or dots.shape[1] < 2 or not np.isfinite(dots).all():
        raise ValueError('expected at least two finite products per row')
    left = dots.shape[1]//2
    right = dots.shape[1]-left
    means = np.column_stack([dots[:, :left].mean(1), dots[:, left:].mean(1)])
    # A translated nearest grid has codes floor(x*scale + u), u uniform on [0,1).
    # Its common additive offset cancels in each difference of means.
    scaled = np.column_stack([dots, means])*2**bits
    codes = np.floor(scaled).astype(np.int64)
    jumps = 1-(scaled-codes)
    order = jumps.argsort(axis=1)
    points = np.take_along_axis(jumps, order, axis=1)
    widths = np.diff(points, axis=1, prepend=0., append=1.)

    def signs(weights):
        # Integer cross-products avoid spurious nonzero differences on ties.
        start = (codes*weights).sum(1, keepdims=True)
        return np.cumsum(np.column_stack([start, weights[order]]), axis=1)

    before = signs(np.repeat([-right, left, 0], [left, right, 2]))
    after = signs(np.r_[np.zeros(left+right, dtype=np.int64), -1, 1])

    def measure(mask):
        return (widths*mask).sum(1)

    return (measure(before >= 0), measure(after >= 0), measure(before == 0),
            measure(after == 0), measure((before >= 0) != (after >= 0)))


def compare(dest, terms, scale, high, policy, thresholds):
    *inputs, dots = terms
    steep, strong, _, up, down, curve = effects(dest, inputs, scale, high, policy, thresholds)
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    ceiling = factor*up+factor*(factor-1)*curve*steep
    gap = (down-ceiling).mean(0)
    split = dots.shape[1]//2
    raw = dots[:, split:].mean(1) >= dots[:, :split].mean(1)
    increasing = dest[:, 1] == 1
    columns = [np.ones(len(dest)), steep.mean(0)]
    for bits in BITS:
        p, q, t, u, disagree = probabilities(dots, bits)
        before = (p-raw)*gap
        after = (q-raw)*gap
        diff = before-after
        tie_diff = (t-u)*gap
        columns.extend([t, u, np.where(increasing, 1-p, p), np.where(increasing, 1-q, q),
                        disagree, before, after, diff, diff-tie_diff, diff-tie_diff*~strong,
                        before-t*gap*~strong, after-u*gap*~strong])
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
