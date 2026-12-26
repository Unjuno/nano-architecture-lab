"""Use the RMS of short correlations to distinguish weak signal from cancellation."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_fallback import FIELDS, policies, score, terms
from block_transfer import schedules
from tail_scale import read_scales

RULES = ('short', 'long', 'fallback', 'local_rms', 'global_rms', 'local_neutral')
CASES = ((.1, .1), (.2, .2), (.4, .4), (.1, .4), (.4, .1))
METRICS = (*FIELDS, 'vs_fallback', 'wrong_vs_fallback')


def weak_blocks(short):
    # Four 24-write blocks contribute equally, including the shorter first one.
    energy = (short**2).reshape(*short.shape[:2], -1, 4).mean(-1).repeat(4, axis=-1)
    return energy <= .15**2


def guarded(short, long, other):
    local, parent, fallback = policies(short, long, other)[:3]
    weak = weak_blocks(short)
    global_weak = (short**2).mean(-1, keepdims=True) <= .15**2
    return np.stack([local, parent, fallback, np.where(weak, fallback, local),
                     np.where(global_weak, fallback, local), np.where(weak, 0, local)])


def paired_schedules(seed, batch, cases):
    # Use the same keys, reversal positions and innovations across cases.
    schedule = schedules(seed, batch, 3)[0]
    final = np.arange(schedule.shape[1]) >= np.max(
        np.where(np.diff(schedule) != 0, np.arange(1, schedule.shape[1]), 0), axis=1)[:, None]
    means = []
    for before, after in cases:
        mean = np.sign(schedule)*np.where(final, after, before)
        means.extend([mean, -mean])
    return means


def trial(seed, scales, rho=.98, batch=8):
    means = paired_schedules(seed, batch, CASES)
    inputs, a, b, expected = terms(seed, rho, means, batch)
    y = score(guarded(*inputs), scales, a, b, expected)[:, :-1]
    y = y.reshape(len(RULES), len(CASES), 2, len(FIELDS)).mean(2)
    loss = y[..., FIELDS.index('vs_native')]
    wrong = y[..., FIELDS.index('wrong')]
    return np.concatenate([y, (loss-loss[2])[..., None], (wrong-wrong[2])[..., None]], axis=-1)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'rule', *METRICS, *[f+'_se' for f in METRICS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for rho in (.98, .93):
            x = np.array(pool.starmap(trial, [(seed, scales, rho) for seed in range(41800, 41848)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for rule, table in zip(RULES, stats, strict=True):
                for case, row in zip(CASES, table, strict=True):
                    writer.writerow([rho, *case, rule, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
