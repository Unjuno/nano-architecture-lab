"""Isolate raising the high-output fraction on weak full-window gates."""
import sys
from functools import partial

import numpy as np

from gate_raise import (BLOCK, effects, evaluate_records, read_high, read_policy,
                        read_thresholds, run, selection_rate)

TEST = range(184900, 188996)
PRIMARY = ('vs_129', 'vs_138')
METRICS = (*PRIMARY, 'vs_132', 'vs_shuffle', 'vs_strong_only', 'vs_all_up', 'vs_weak_down',
           'vs_ceiling', 'ceiling_vs_129', 'active', 'steep', 'weak', 'strong', 'ties',
           'benefit', 'cost', 'weak_curve')


def compare(dest, terms, scale, high, policy, thresholds):
    steep, strong, _, up, down, curve = effects(dest, terms, scale, high, policy, thresholds)
    weak = ~strong
    rate = selection_rate(dest, steep.mean(0), weak)
    chosen = weak*up
    skipped = -down*strong
    # The entire segment between the two bounded outputs is quadratic.
    # Rescale the linear and squared terms separately to evaluate the H endpoint.
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    quadratic = curve*(steep & weak)
    ceiling = factor*chosen+factor*(factor-1)*quadratic
    return np.stack([chosen, skipped, chosen+skipped, chosen-rate*up,
                     chosen-strong*up, chosen-up, chosen-weak*down,
                     chosen-ceiling, ceiling, np.ones_like(up), steep, steep & weak,
                     steep & strong, steep & (terms[-1][0] == thresholds[0]),
                     np.maximum(-chosen, 0.), np.maximum(chosen, 0.), quadratic], axis=-1).mean(0)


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
