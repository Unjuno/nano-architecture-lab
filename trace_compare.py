"""Experiment 201. Compare two vector traces against keys and the full linear read."""
import sys

import numpy as np

from marked_gate import LAGS, SIGMA, sample, schedules, stream
from marked_read import MarkedMoments
from seed_report import report
from trace_read import CorrelatedDirection, WriteDirection, dot, read, reorient

TEST = range(644600, 660984)
FIELDS = ('key', 'write', 'correlated', 'linear', 'key_write_distance', 'write_corr_distance',
          'corr_linear_distance', 'write_null', 'corr_null', 'linear_null')


class Directions:
    """Run three independent trackers side by side, only for comparison."""
    def __init__(self, batch, dim):
        self.write = WriteDirection()
        self.correlated = CorrelatedDirection(batch, dim)
        self.moments = MarkedMoments(batch, dim)

    def push(self, key, *, corr, alpha, beta, mark):
        self.write.push(key, alpha=alpha, beta=beta, mark=mark)
        self.correlated.push(key, corr=corr, alpha=alpha, beta=beta, mark=mark)
        self.moments.push(key, corr=corr, alpha=alpha, beta=beta, mark=mark)


def measure(traces, state, noise, target):
    plan = traces.moments.plan(SIGMA)
    observed = state+SIGMA*noise
    raw = read(observed, plan.key)
    directions = (traces.write.direction, traces.correlated.direction, plan.direction)
    np.testing.assert_allclose(directions[1], traces.moments.cross, atol=1e-13, rtol=0)
    outputs = [raw]
    fallback = []
    for q in directions:
        output, missing = reorient(observed, q, raw)
        np.testing.assert_allclose(dot(output, output), dot(raw, raw), atol=1e-14, rtol=1e-14)
        outputs.append(output)
        fallback.append(missing)
    losses = [dot(y-target, y-target) for y in outputs]
    distances = [np.linalg.norm(x-y, axis=-1) for x, y in zip(outputs[:-1], outputs[1:], strict=True)]
    return np.stack([*losses, *distances, *fallback], -1).mean(0)


def trial(seeds):
    key, value, alpha, beta = schedules()
    return stream(*sample(seeds, key, value), value, alpha, beta, measure, tracker=Directions)


def metrics(data):
    mean = data.mean(1)
    k, f, h, c = mean.T[:4]
    primary = {
        'key_minus_write': k-f,
        'write_minus_correlated': f-h,
        'key_minus_linear': k-c,
        'correlated_gain_minus_80pct': (k-h)-.8*(k-c),
    }
    descriptive = {}
    for lag, values in [('all', mean), *zip(LAGS, data.transpose(1, 0, 2), strict=True)]:
        for name, column in zip(FIELDS, values.T, strict=True):
            descriptive[lag, name] = column
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[start:start+128]) for start in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=201)
