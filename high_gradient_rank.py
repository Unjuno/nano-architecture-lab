"""Compare predicted slope order at the high endpoint and the selection scale."""
import sys
from functools import partial

import numpy as np

from gradient_rank import (BLOCK, observations, read_high, read_policy, read_thresholds,
                           report, run, scores as gradient_scores, simulate)
from reverse_rank import fractions, reverse_moments

TEST = range(443200, 451392)
METRICS = ('high_minus_shuffle', 'high', 'shuffle', 'base', 'high_minus_base',
           'rank_changed', 'linear_gap', 'quadratic_gap')


def scores(record, indices, *, scale, high):
    gate, base = gradient_scores(record, indices, scale=scale)
    _, endpoint = gradient_scores(record, indices, scale=high)
    return np.stack((gate, endpoint, base))


def policies(values, threshold, linear, quadratic):
    gate, endpoint, base = values
    if not np.isfinite(values).all():
        raise ValueError('need finite scores')
    widths, _ = fractions(gate, threshold)
    first, second = reverse_moments(endpoint, widths)
    a, b = reverse_moments(base, widths)
    ranked = np.mean(first*linear+second*quadratic)
    prior = np.mean(a*linear+b*quadratic)
    shuffled = widths.mean()*linear.mean()+np.mean(widths**2)*quadratic.mean()
    changed = np.any(np.sign(endpoint[:, None]-endpoint) != np.sign(base[:, None]-base))
    return (ranked-shuffled, ranked, shuffled, prior, ranked-prior, int(changed),
            np.mean((first-widths.mean())*linear),
            np.mean((second-np.mean(widths**2))*quadratic))


def experiment(out, records, scale, *, high, policy, thresholds, pairs_out,
               seeds=TEST, rng_seed=180):
    if len(seeds) != 8192 or sum(n for n, _ in records) != len(seeds):
        raise ValueError('expected exactly 8192 evaluation seeds')
    rows = list(observations(records, scale, high, policy, thresholds, seeds,
                             evaluate=policies, score_fn=partial(scores, scale=scale, high=high),
                             include_draw=True))
    report(out, pairs_out, rows, len(seeds), METRICS, rng_seed)


def main(seeds, rng_seed):
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6]) as stream:
        thresholds = read_thresholds(stream)
    with open(sys.argv[7], 'w', newline='') as pairs_out:
        reporter = partial(experiment, high=high, policy=policy, thresholds=thresholds,
                           pairs_out=pairs_out, seeds=seeds, rng_seed=rng_seed)
        run(seeds, reporter, batch_size=BLOCK, evaluator=simulate)


if __name__ == '__main__':
    main(TEST, 180)
