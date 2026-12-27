"""Use the change in mean adjacent-key dot product to select the output mixture."""
import sys
from functools import partial

import numpy as np

from gate_raise import effects
from gate_shrink import BLOCK, RHOS, evaluate_records, read_high, read_policy, run
from low_prefix import read_thresholds
from strong_double import simulate as simulate_blocks

TEST = range(202100, 206196)


def key_change(keys):
    if keys.shape[1] < 3:
        raise ValueError('need two adjacent-key products')
    dots = (keys[:, :-1]*keys[:, 1:]).sum(-1)
    split = dots.shape[1]//2
    return dots[:, split:].mean(1)-dots[:, :split].mean(1)


def simulate(keys, *args, codebook):
    terms = simulate_blocks(keys, *args, codebook=codebook, with_blocks=True, with_windows=True)
    return (*terms, key_change(keys))


PRIMARY = ('vs_140',)
METRICS = ('vs_140', 'vs_direction', 'vs_129', 'vs_reverse', 'active', 'steep',
           'changed_gate', 'changed_direction', 'active_mismatch', 'ties',
           'absolute_change', 'decrease_vs_gate', 'increase_vs_gate')


def compare(dest, terms, scale, high, policy, thresholds):

    *inputs, change = terms
    if change.shape != (len(dest),) or not np.isfinite(change).all():
        raise ValueError('expected one finite key change per pair')
    if RHOS != (.98, .93) or not np.isin(dest[:, 1], [0, 1]).all():
        raise ValueError('unknown direction')
    steep, strong, _, up, down, curve = effects(dest, inputs, scale, high, policy, thresholds)
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    ceiling = factor*up+factor*(factor-1)*curve*steep
    lower = change >= 0
    chosen = np.where(lower, down, ceiling)
    # The generator's label enters only the reference and diagnostic breakdown.
    increasing = dest[:, 1] == 1
    gate_diff = chosen-np.where(strong, down, ceiling)
    mismatch = lower != increasing
    active = np.ones_like(chosen)
    return np.stack([gate_diff, chosen-np.where(increasing, down, ceiling), chosen,
                     chosen-np.where(lower, ceiling, down), active, steep, steep*(lower != strong),
                     steep*mismatch, active*mismatch, active*(change == 0), active*abs(change),
                     gate_diff*~increasing, gate_diff*increasing], axis=-1).mean(0)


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
    run(TEST, report, batch_size=BLOCK, evaluator=simulate)
