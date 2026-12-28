"""Replicate vector trace reads and vary post-mark retention and writing separately."""
import sys

import numpy as np

from marked_gate import LAGS, MARK, sample, schedules, stream
from seed_report import report
from trace_compare import Directions, FIELDS, measure, metrics as baseline_metrics

TEST = range(661200, 669392)
CASES = (('base', .995, .5), ('decay', .98, .5), ('write', .995, 1.), ('both', .98, 1.))


def gate_schedule(retention, writing):
    _, _, alpha, beta = schedules()
    alpha[MARK+1:] = retention
    beta[MARK+1:] = writing
    return alpha, beta


def trial(seeds):
    key, value, _, _ = schedules()
    inputs = sample(seeds, key, value)
    return np.stack([stream(*inputs, value, *gate_schedule(a, b), measure, tracker=Directions)
                     for _, a, b in CASES], axis=1)


def metrics(data):
    if data.shape[1:] != (len(CASES), len(LAGS), len(FIELDS)):
        raise ValueError('expected four gate pairs at all delays')
    primary, descriptive = {}, {}
    for i, (label, _, _) in enumerate(CASES):
        contrasts, rows = baseline_metrics(data[:, i])
        for name, column in contrasts.items():
            primary[f'{label}_{name}'] = column
        for (lag, name), column in rows.items():
            descriptive[f'{label} lag={lag}', name] = column
    base, decay, write, both = [primary[label+'_key_minus_write'] for label, _, _ in CASES]
    primary['decay_effect'] = ((decay-base)+(both-write))/2
    primary['writing_effect'] = ((write-base)+(both-decay))/2
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=202)
