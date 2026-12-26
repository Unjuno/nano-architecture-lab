"""Measure sensitivity to finite key-correlation pulses at the frozen 14-block window."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from route_window import (AGES, KEEP, LENGTH, MID, RHOS, decisions, dimensions, path_gate,
                          sums, trajectories)

TEST = range(52400, 52528)
DURATIONS = (12, 24, 48, 96)
# Include both edges of the retained window and its midpoint.
ONSETS = np.unique(np.r_[AGES, np.arange(294, 433, 12), 456, 480])
FIELDS = ('opposite', 'vs_28', 'changed', 'share')


def trial(seed, before, after, batch=8):
    rows = []
    for duration in (LENGTH, *DURATIONS):
        ages = ONSETS if duration == LENGTH else ONSETS[ONSETS >= duration]
        keys = trajectories(seed, before, after, batch, ages, durations=(duration,))
        keys = keys.reshape(-1, LENGTH, 16)
        squared = (keys[:, 1:]*keys[:, :-1]).sum(-1)**2
        gate = path_gate(squared, dimensions(keys)[0])[:, :LENGTH-1-KEEP]
        energy = sums(gate[None]**2).reshape(len(ages), batch, 28)
        flag, share = decisions(energy, 14)
        ref = decisions(energy, 28)[0]
        if duration == LENGTH:
            constant = flag[0]
        opposite = (flag == (after > MID)).astype(float)
        y = np.stack([opposite, opposite-(ref == (after > MID)), flag != constant, share], axis=-1)
        rows.append(y.mean(1))
    return np.concatenate(rows)


def labels():
    for duration in (LENGTH, *DURATIONS):
        for age in ONSETS:
            if duration == LENGTH:
                yield 'step', age, ''
            elif age >= duration:
                yield duration, age, age-duration


def report(out, seeds=TEST):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['before', 'after', 'duration', 'age', 'since_return',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for before, after in (RHOS, RHOS[::-1]):
            y = np.array(pool.starmap(trial, [(s, before, after) for s in seeds]))
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for label, row in zip(labels(), stats, strict=True):
                writer.writerow([before, after, *label, *[f'{v:.12g}' for v in row]])


if __name__ == '__main__':
    report(sys.stdout)
