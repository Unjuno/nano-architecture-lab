"""Round adjacent-key products before or after averaging each half."""
import sys
from functools import partial

import numpy as np

from key_direction import (BLOCK, effects, evaluate_records, read_high, read_policy,
                           read_thresholds, run, simulate_blocks)

TEST = range(206400, 210496)
BITS = tuple(range(2, 9))


def changes(keys):
    if keys.shape[1] < 3:
        raise ValueError('need at least two adjacent products')
    dots = (keys[:, :-1]*keys[:, 1:]).sum(-1)
    return from_products(dots)


def from_products(dots):
    split = dots.shape[1]//2
    left, right = dots[:, :split], dots[:, split:]
    a, b = left.mean(1), right.mean(1)
    result = [b-a]
    for bits in BITS:
        scale = 2**bits
        before = np.rint(right*scale).mean(1)-np.rint(left*scale).mean(1)
        after = np.rint(b*scale)-np.rint(a*scale)
        result.extend([before/scale, after/scale])
    return np.stack(result)


def simulate(keys, *args, codebook):
    terms = simulate_blocks(keys, *args, codebook=codebook, with_blocks=True, with_windows=True)
    return (*terms, changes(keys))


FIELDS = ('ties', 'mismatch', 'changed', 'vs_143', 'fallback_vs_143', 'flip_vs_143')
METRICS = ('active', 'steep', 'raw_mismatch',
           *(f'b{b}_{mode}_{name}' for b in BITS for mode in ('before', 'after') for name in FIELDS),
           *(f'b{b}_before_vs_after' for b in BITS))
PRIMARY = ('b3_before_vs_after', 'b4_before_vs_after')


def compare(dest, terms, scale, high, policy, thresholds):
    *inputs, scores = terms
    if scores.shape != (1+2*len(BITS), len(dest)) or not np.isfinite(scores).all():
        raise ValueError('expected finite full and rounded changes for each pair')
    steep, strong, _, up, down, curve = effects(dest, inputs, scale, high, policy, thresholds)
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    ceiling = factor*up+factor*(factor-1)*curve*steep
    # Scores and gate decisions are shared across the paired redraws.
    gap = (down-ceiling).mean(0)
    count = steep.mean(0)
    increasing = dest[:, 1] == 1
    original = scores[0] >= 0
    ties = scores[1:] == 0
    lower = scores[1:] >= 0
    diff = (lower.astype(float)-original)*gap
    fallback = diff-ties*(~strong)*gap
    flip = diff-ties*gap
    parts = np.stack([ties, lower != increasing, (lower != original)*count, diff, fallback, flip],
                     axis=1).reshape(-1, len(dest))
    return np.column_stack([np.ones(len(dest)), count, original != increasing, parts.T,
                            (diff[::2]-diff[1::2]).T])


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
