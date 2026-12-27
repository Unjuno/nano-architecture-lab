"""Use the frozen gate selector only on equal rounded half means."""
import sys
from functools import partial

import numpy as np

from gate_raise import effects
from shifted_keys import (BITS, BLOCK, evaluate_records, probabilities, read_high, read_policy,
                          read_thresholds, run, simulate)

TEST = range(219300, 223396)
FIELDS = ('tie', 'tie_weak', 'tie_strong', 'vs_increase', 'vs_decrease', 'vs_143',
          'vs_140', 'vs_coin', 'vs_midpoint', 'vs_reverse', 'mismatch')
METRICS = ('active', 'steep', *(f'b{b}_{field}' for b in BITS for field in FIELDS))
PRIMARY = ('b3_vs_increase', 'b3_vs_decrease')


def compare(dest, terms, scale, high, policy, thresholds):
    *inputs, dots = terms
    steep, strong, _, up, down, curve = effects(dest, inputs, scale, high, policy, thresholds)
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    ceiling = factor*up+factor*(factor-1)*curve*steep
    count = steep.mean(0)
    split = dots.shape[1]//2
    raw = dots[:, split:].mean(1) >= dots[:, :split].mean(1)
    # Difference of the two endpoint risks, averaged over paired redraws.
    gap = (down-ceiling).mean(0)
    # A deterministic midpoint removes the random endpoint draw's variance.
    midpoint_gain = (curve*steep*(factor+1)**2/4).mean(0)
    columns = [np.ones(len(dest)), count]
    for bits in BITS:
        p, _, tie, _, _ = probabilities(dots, bits)
        lower = p-tie*~strong
        increase = -tie*gap*~strong
        decrease = tie*gap*strong
        coin = (increase+decrease)/2
        columns.extend([tie, tie*count*~strong, tie*count*strong, increase, decrease,
                        (lower-raw)*gap, (lower-strong)*gap, coin, coin+tie*midpoint_gain,
                        increase+decrease, np.where(dest[:, 1] == 1, 1-lower, lower)])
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
