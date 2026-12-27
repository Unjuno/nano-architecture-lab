"""Test first-window gate selection against full and second-window controls."""
import csv
import sys
from functools import partial

import numpy as np

import gate_shrink as full
from gate_shrink import BLOCK, TRAIN, calibration, read_high, read_policy, run

TEST = range(159100, 163196)
WINDOWS = ('full', 'first', 'second')
PRIMARY = full.PRIMARY
METRICS = (*full.METRICS, 'vs_full', 'vs_second', 'full_selected', 'second_selected',
           'changed', 'added', 'removed', 'added_loss', 'removed_loss', 'second_changed',
           'full_second_changed')


def train(out, records, scale, cutoff):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['window', 'seeds', 'steep', 'minimum', 'q25', 'median', 'q75', 'maximum'])
    thresholds = []
    for index, window in enumerate(WINDOWS):
        count, q = calibration(records, scale, cutoff, window=index)
        writer.writerow([window, len(TRAIN), count, *q])
        thresholds.append(q[2])
    return np.array(thresholds)


def compare(dest, terms, scale, high, policy, thresholds, *, select_low=False):
    *args, gates = terms
    if gates.shape != (3, len(dest)) or not np.isfinite(gates).all():
        raise ValueError('expected three finite gate statistics per pair')
    whole, first, second = gates > thresholds[:, None]
    if select_low:
        first = ~first
    base = full.compare(dest, (*args, gates[1]), scale, high, policy, thresholds[1],
                        select_low=select_low)
    fields = dict(zip(full.METRICS, base.T, strict=True))
    steep = fields['steep']
    delta = fields['vs_129']-fields['vs_131']
    added = first & ~whole
    removed = ~first & whole
    diff = (first.astype(float)-whole)*delta
    late = (first.astype(float)-second)*delta
    return np.column_stack([base, diff, late, whole*steep, second*steep,
                            (first != whole)*steep, added*steep, removed*steep,
                            added*delta, -delta*removed, (first != second)*steep,
                            (whole != second)*steep])


def experiment(out, records, scale, *, high, policy, fit_out):
    full.experiment(out, records, scale, high=high, policy=policy, fit_out=fit_out, test=TEST,
                    calibrate=train, evaluate=compare, metrics=METRICS)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6], 'w') as stream:
        report = partial(experiment, high=high, policy=policy, fit_out=stream)
        run([*TRAIN, *TEST], report, batch_size=BLOCK, with_windows=True)
