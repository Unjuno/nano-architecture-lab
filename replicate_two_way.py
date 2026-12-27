"""Replicate the frozen bidirectional output policy with six joint contrasts."""
import sys
from functools import partial

import numpy as np

import gate_raise as prior
from gate_raise import BLOCK, evaluate_records, read_high, read_policy, read_thresholds, run
from shrink_slope import routes

TEST = range(176300, 180396)
PRIMARY = ('vs_129', 'vs_135', 'vs_136')
METRICS = (*PRIMARY, 'vs_shuffle', 'vs_full_only', 'vs_prefix_only', 'vs_reverse',
           'vs_all_up', 'vs_all_down', 'active', 'steep', 'both', 'only_132', 'only_134',
           'neither', 'benefit', 'cost')


def compare(dest, terms, scale, high, policy, thresholds):
    frozen = prior.compare(dest, terms, scale, high, policy, thresholds)
    fields = dict(zip(prior.METRICS, frozen.T, strict=True))
    cutoff, shared, ratios = policy
    *args, gates = terms
    _, steep, _, _, d, g = routes(*args, scale=scale, high=high, cutoff=cutoff)
    whole = gates[0] > thresholds[0]
    early = gates[1] <= thresholds[1]
    r = ratios[1]
    step = (r-shared)/2
    chosen = np.where(whole & early, r-step, r+step)

    def difference(other):
        # Factor the difference of quadratic losses at the two output ratios.
        return steep*(chosen-other)*(d.sum(-1)+4*(chosen+other-1)*g.sum(-1))

    effect = difference(r)
    full = difference(np.where(whole, r-step, r+step))
    prefix = difference(np.where(early, r-step, r+step))
    return np.column_stack([fields['two_way_vs_129'], fields['two_way_vs_135'],
                            fields['two_way_vs_raise'], fields['two_way_vs_shuffle'],
                            full.mean(0), prefix.mean(0), difference(2*r-chosen).mean(0),
                            difference(r+step).mean(0), difference(r-step).mean(0),
                            fields['active'], fields['steep'], fields['both'],
                            fields['only_132'], fields['only_134'], fields['neither'],
                            np.maximum(-effect, 0.).mean(0), np.maximum(effect, 0.).mean(0)])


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
