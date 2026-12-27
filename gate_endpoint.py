"""Keep the strong-gate decrease and use only H on weak gates in the steep group."""
import sys
from functools import partial

import numpy as np

from gate_raise import (BLOCK, effects, evaluate_records, read_high, read_policy,
                        read_thresholds, run, selection_rate)

TEST = range(189200, 193296)
PRIMARY = ('vs_129', 'vs_138')
METRICS = (*PRIMARY, 'vs_132', 'vs_139', 'vs_weak_only', 'vs_shuffle', 'vs_mean',
           'vs_reverse', 'vs_all_high', 'vs_all_down', 'active', 'steep', 'weak',
           'strong', 'ties', 'benefit', 'cost', 'shuffle_vs_mean')


def compare(dest, terms, scale, high, policy, thresholds):
    steep, strong, _, up, down, curve = effects(dest, terms, scale, high, policy, thresholds)
    weak = ~strong
    _, shared, ratios = policy
    factor = 2*(1-ratios[1])/(ratios[1]-shared)
    ceiling = factor*up+factor*(factor-1)*curve*steep
    chosen = np.where(strong, down, ceiling)
    rate = selection_rate(dest, steep.mean(0), weak)
    shuffled = rate*ceiling+(1-rate)*down
    # The constant mean ratio removes the variance of the random assignment.
    variance = rate*(1-rate)*(factor+1)**2*curve*steep
    return np.stack([chosen, weak*(ceiling-up), weak*ceiling, chosen-weak*up,
                     strong*down, chosen-shuffled, chosen-shuffled+variance,
                     chosen-np.where(strong, ceiling, down), chosen-ceiling, chosen-down,
                     np.ones_like(up), steep, steep & weak, steep & strong,
                     steep & (terms[-1][0] == thresholds[0]), np.maximum(-chosen, 0.),
                     np.maximum(chosen, 0.), variance], axis=-1).mean(0)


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
