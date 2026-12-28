"""Experiment 206. Intervene on only the transition immediately after marking."""
import sys

import numpy as np

from innovation_trace import METHODS, replay
from marked_gate import LAGS, MARK, sample, schedules
from seed_report import report

TEST = range(690700, 707084)
KEYS = (.93, .40, 0.)
VALUES = (-.60, -.15, 0., .60)
CASES = tuple((a, c) for a in KEYS for c in VALUES)


def condition(seeds, a, c):
    key, corr, alpha, beta = schedules()
    key[MARK+1], corr[MARK+1] = a, c
    losses, stats = replay(*sample(seeds, key, corr), corr, alpha, beta)
    return losses, stats[:, 1, 0]


def trial(seeds):
    samples = [condition(seeds, *case) for case in CASES]
    return tuple(np.stack(items, 1) for items in zip(*samples, strict=True))


def metrics(losses, mae):
    if (losses.shape[1:] != (len(CASES), len(LAGS), len(METHODS))
            or mae.shape != losses.shape[:2]):
        raise ValueError('expected all transition conditions with one diagnostic per seed')
    primary, descriptive, gains = {}, {}, {}
    for i, (a, c) in enumerate(CASES):
        name = f'a={a:.2f} c={c:.2f}'
        by_time = losses[:, i]
        mean = by_time.mean(1)
        f, h, r, x = mean.T
        primary[name+' write_minus_given'] = f-h
        gains[a, c] = primary[name+' write_minus_predicted'] = f-r
        primary[name+' swap_minus_predicted'] = x-r
        for lag, panel in [('all', mean), *zip(LAGS, by_time.transpose(1, 0, 2), strict=True)]:
            for method, col in zip(METHODS, panel.T, strict=True):
                descriptive[f'{name} lag={lag}', method] = col
        descriptive[name, 'next_mae'] = mae[:, i]
    base = gains[.93, -.60]
    f, h = losses[:, 0].mean(1).T[:2]
    primary['base_gain_minus_80pct'] = base-.8*(f-h)
    primary['base_minus_orthogonal_key'] = base-gains[0., -.60]
    primary['base_minus_orthogonal_value'] = base-gains[.93, 0.]
    primary['base_minus_positive_value'] = base-gains[.93, .60]
    return primary, descriptive


if __name__ == '__main__':
    batches = [trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)]
    data = [np.concatenate(part) for part in zip(*batches, strict=True)]
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(*data), rng_seed=206)
