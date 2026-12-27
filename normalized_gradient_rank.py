"""Compare high-endpoint slopes before and after division by unclipped weight."""
import sys
from functools import partial

import numpy as np

from high_gradient_rank import (BLOCK, gradient_scores, observations, policies as compare,
                                read_high, read_policy, read_thresholds, report, run, simulate)
from output_mixture import bounded_change

TEST = range(460000, 468192)
METRICS = ('normalized_minus_high', 'normalized', 'shuffle', 'high',
           'normalized_minus_shuffle', 'rank_changed')


def scores(record, indices, *, high):
    gate, raw_score = gradient_scores(record, indices, scale=high)
    w, u, d = record[1][2:5]
    j = indices[1]
    raw, bounded, _ = bounded_change(high, u[j], d[j])
    weight = (w[j]*(raw == bounded)).sum(-1)
    if not np.all(np.isfinite(weight) & (weight > 0)):
        raise ValueError('need positive finite unclipped weight')
    return np.stack((gate, raw_score/weight, raw_score))


def policies(values, threshold, linear, quadratic):
    vs_shuffle, normalized, shuffle, high, vs_high, changed, _, _ = compare(
        values, threshold, linear, quadratic)
    return vs_high, normalized, shuffle, high, vs_shuffle, changed


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=partial(scores, high=high), include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 182)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out)
        run(TEST, reporter, batch_size=BLOCK, evaluator=simulate)
