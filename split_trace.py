"""Measure pre-mark and post-mark correlations with one-vector read directions."""
import sys

import numpy as np

from marked_gate import LAGS, SIGMA, sample, schedules, stream
from seed_report import report
from single_trace import SingleTrace
from trace_read import CorrelatedDirection, dot, read, reorient

TEST = range(669600, 677792)
FIELDS = ('neither', 'before_only', 'after_only', 'both', 'before_gain', 'after_gain',
          'interaction', 'reference_error', 'additivity_error', 'fallback')
PARTS = ((False, False), (True, False), (False, True), (True, True))


class SplitTrace:
    """Parallel measurements of four variants and a two-vector reference."""
    def __init__(self, batch, dim):
        self.variants = [SingleTrace(batch, dim, before=a, after=b) for a, b in PARTS]
        self.full = CorrelatedDirection(batch, dim)
        self.key = None
        self.max_error = np.zeros((batch, 2))

    def push(self, key, *, corr, alpha, beta, mark):
        if mark:
            self.key = key.copy()
        for tracker in (*self.variants, self.full):
            tracker.push(key, corr=corr, alpha=alpha, beta=beta, mark=mark)
        if self.key is not None:
            a, b, c, d = (v.direction for v in self.variants)
            error = np.stack((np.max(np.abs(d-self.full.direction), axis=1),
                              np.max(np.abs((a+d)-(b+c)), axis=1)), 1)
            self.max_error = np.maximum(error, self.max_error)
            if not (self.max_error <= 1e-12).all():
                raise ArithmeticError('trace or additivity discrepancy above tolerance')


def measure(traces, state, noise, target):
    observed = state+SIGMA*noise
    raw = read(observed, traces.key)
    errors = []
    fallbacks = np.zeros(raw.shape[:-1], dtype=bool)
    for variant in traces.variants:
        y, missing = reorient(observed, variant.direction, raw)
        errors.append(dot(y-target, y-target).mean(0))
        fallbacks |= missing
    a, b, c, d = errors
    return np.column_stack([a, b, c, d, ((a-b)+(c-d))/2, ((a-c)+(b-d))/2,
                            (d-b)-(c-a), traces.max_error, fallbacks.mean(0)])


def trial(seeds):
    key, value, alpha, beta = schedules()
    inputs = sample(seeds, key, value)
    return stream(*inputs, value, alpha, beta, measure, tracker=SplitTrace)


def metrics(data):
    mean = data.mean(1)
    _, b, c, d, p, q = mean.T[:6]
    primary = {
        'before_gain': p,
        'after_gain': q,
        'after_minus_before': q-p,
        'before_only_minus_both': b-d,
        'after_only_minus_both': c-d,
    }
    descriptive = {}
    for lag, values in [('all', mean), *zip(LAGS, data.transpose(1, 0, 2), strict=True)]:
        for name, column in zip(FIELDS, values.T, strict=True):
            descriptive[lag, name] = column
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    print('maximum discrepancies', data[:, -1, 7:9].max(0), file=sys.stderr)
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=203)
