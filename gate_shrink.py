"""Restrict steep-group shrinkage to trajectories with high mean squared output gate."""
import csv
import sys
from functools import partial

import numpy as np

from shrink_slope import AGES, BLOCK, COUNT, PATTERNS, RHOS, read_high, read_policy, run, summarize
from slope_mixture import fixed_gain
from steep_only import METRICS as FIELDS, compare as steep_compare

TRAIN = range(153800, 154824)
TEST = range(154824, 158920)
PRIMARY = ('vs_129', 'vs_131')
METRICS = (*PRIMARY, 'active', 'top', 'steep', 'selected', 'vs_reverse', 'vs_shuffle',
           'benefit', 'cost', 'gate_sum', 'ties')


def calibration(records, scale, cutoff, *, window=None):
    if sum(n for n, _ in records) != len(TRAIN):
        raise ValueError('incomplete calibration sample')
    scores = []
    for _, record in records:
        if record is None:
            continue
        p, c, *_, gate = record[1]
        if window is not None:
            gate = gate[window]
        steep = (fixed_gain(p, c, scale) == scale) & (-(p+2*scale*c) > cutoff)
        scores.extend(np.broadcast_to(gate, p.shape)[steep])
    if not scores or not np.isfinite(scores).all() or np.ptp(scores) == 0:
        raise ValueError('need variation in mean squared gate')
    return len(scores), np.quantile(scores, [0., .25, .5, .75, 1.])


def train(out, records, scale, cutoff):
    count, q = calibration(records, scale, cutoff)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['seeds', 'steep', 'minimum', 'q25', 'median', 'q75', 'maximum'])
    writer.writerow([len(TRAIN), count, *q])
    return q[2]


def compare(dest, terms, scale, high, policy, threshold, *, select_low=False):
    *args, gate = terms
    if gate.shape != (len(dest),) or not np.isfinite(gate).all():
        raise ValueError('expected one finite gate statistic per pair')
    # Both redraws share the gate. Masking the paired mean is therefore exact.
    values = steep_compare(*args, scale=scale, high=high, policy=policy)
    fields = dict(zip(FIELDS, values.T, strict=True))
    delta, steep = fields['vs_129'], fields['steep']
    selected = gate <= threshold if select_low else gate > threshold
    rate = selection_rate(dest, steep, selected)
    a = selected*delta
    b = -1.*(~selected)*delta
    return np.stack([a, b, fields['active'], fields['top'], steep, selected*steep, a+b, a-rate*delta,
                     selected*fields['benefit_vs_129'], selected*fields['cost_vs_129'], gate*steep,
                     (gate == threshold)*steep], axis=-1)


def selection_rate(dest, steep, selected):
    # Permute the gate decision among steep trajectories within seed and pattern.
    groups = dest[:, 0]*len(PATTERNS)+dest[:, 2]
    n = np.bincount(groups, weights=steep)
    k = np.bincount(groups, weights=selected*steep)
    return np.divide(k, n, out=np.zeros_like(k), where=n > 0)[groups]


def experiment(out, records, scale, *, high, policy, fit_out, test=TEST,
               calibrate=train, evaluate=compare, metrics=METRICS):
    ends = np.cumsum([n for n, _ in records])
    cut, = np.flatnonzero(ends == len(TRAIN))
    if ends[-1] != len(TRAIN)+len(test):
        raise ValueError('incomplete evaluation sample')
    threshold = calibrate(fit_out, records[:cut+1], scale, policy[0])
    evaluate_records(out, records[cut+1:], scale, high, policy, threshold, test, evaluate, metrics)


def evaluate_records(out, records, scale, high, policy, threshold, test, evaluate, metrics, *,
                     primary=PRIMARY, primary_patterns=PATTERNS):
    if sum(n for n, _ in records) != len(test):
        raise ValueError('incomplete evaluation sample')
    data = np.zeros((len(test), len(PATTERNS), len(metrics)))
    start = 0
    for n, record in records:
        if record is not None:
            dest, terms = record
            values = evaluate(dest, terms, scale, high, policy, threshold)
            np.add.at(data[start:start+n], (dest[:, 0], dest[:, 2]), values)
        start += n
    summarize(out, data/(COUNT*len(RHOS)*len(AGES)), metrics=metrics, primary_metrics=primary,
              primary_patterns=primary_patterns)


if __name__ == '__main__':
    with open(sys.argv[4]) as stream:
        high = read_high(stream)
    with open(sys.argv[5]) as stream:
        policy = read_policy(stream)
    with open(sys.argv[6], 'w') as stream:
        report = partial(experiment, high=high, policy=policy, fit_out=stream)
        run([*TRAIN, *TEST], report, batch_size=BLOCK, with_gate=True)
