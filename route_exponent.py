"""Adjust only the immediate projection factor used to classify output-gate paths."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from route_duration import (KEEP, LENGTH, MID, ONSETS, RHOS, decisions, dimensions, sums,
                            trajectories)

TEST = range(52700, 52828)
RULES = ((28, 1.), (14, 1.), (14, .5), (14, .25), (14, 0.))
PATTERNS = (('step', LENGTH, ONSETS), ('pulse', 48, ONSETS[ONSETS >= 48]))
FIELDS = ('opposite', 'vs_28', 'vs_14', 'changed', 'share')


def classify(squared, dim):
    """Use the same suffix for every exponent, including at unit overlap."""
    immediate = 1-squared
    decay = 1-immediate/(dim-1)
    suffix = np.cumprod(decay[:, ::-1], axis=1)[:, ::-1]
    n = LENGTH-1-KEEP
    later = suffix[:, 1:n+1]**2
    results = []
    for width, exponent in RULES:
        power = immediate[:, :n]**(2*exponent)*later
        results.append(decisions(sums(power[None])[0], width))
    return tuple(np.stack(items) for items in zip(*results))


def trial(seed, before, after, batch=8):
    rows = []
    for _, duration, ages in PATTERNS:
        keys = trajectories(seed, before, after, batch, ages, durations=(duration,))
        keys = keys.reshape(-1, LENGTH, 16)
        squared = np.clip((keys[:, 1:]*keys[:, :-1]).sum(-1)**2, 0., 1.)
        flags, shares = classify(squared, dimensions(keys)[0])
        flags = flags.reshape(len(RULES), len(ages), batch)
        if duration == LENGTH:
            constant = flags[:, :1]
        opposite = (flags == (after > MID)).astype(float)
        y = np.stack([opposite, opposite-opposite[:1], opposite-opposite[1:2],
                      flags != constant, shares.reshape(flags.shape)], axis=-1)
        rows.append(y.mean(2))
    return np.concatenate(rows, axis=1)


def report(out, seeds=TEST):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'width', 'exponent', 'pattern', 'age',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    labels = [(name, age) for name, _, ages in PATTERNS for age in ages]
    with Pool(4) as pool:
        for before, after in (RHOS, RHOS[::-1]):
            y = np.array(pool.starmap(trial, [(s, before, after) for s in seeds]))
            stats = np.concatenate([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))], axis=-1)
            for rule, rows in zip(RULES, stats, strict=True):
                for label, row in zip(labels, rows, strict=True):
                    writer.writerow([before, after, *rule, *label, *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    report(sys.stdout)
