"""Restrict the predicted slope numerator to unclipped high-endpoint blocks."""
import sys
from functools import partial

import numpy as np

from gain_fraction import fractions
from normalized_gradient_rank import (BLOCK, observations, policies, read_high, read_policy,
                                      read_thresholds, report, run, scores as baseline)
from output_mixture import bounded_change
from strong_double import simulate as blocks

simulate = partial(blocks, with_blocks=True, with_estimate=True)
TEST = range(468400, 476592)
METRICS = ('free_minus_normalized', 'free', 'shuffle', 'normalized',
           'free_minus_shuffle', 'rank_changed')


def scores(record, indices, *, high):
    gate, prior, _ = baseline(record, indices, high=high)
    _, _, w, u, d, power, _, _, estimate = record[1]
    j = indices[1]
    raw, bounded, _ = bounded_change(high, u[j], d[j])
    clipped = raw != bounded
    # Subtract excluded terms so rows without clipping retain the exact score.
    p, c, _, _ = fractions(w[j]*clipped, u[j], d[j], power[indices], estimate[indices])
    weight = (w[j]*~clipped).sum(-1)
    restricted = prior+(p+2*high*c)/weight
    return np.stack((gate, restricted, prior))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out):
    if sum(n for n, _ in records) != len(TEST):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, TEST,
                             evaluate=policies, score_fn=partial(scores, high=high), include_draw=True))
    report(out, pairs_out, rows, len(TEST), METRICS, 183)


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
