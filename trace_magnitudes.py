"""Post hoc check for near-zero directions before normalizing experiments 201 and 202."""
import csv
import sys

import numpy as np

from marked_gate import LAGS, SIGMA, sample, schedules, stream
from trace_compare import Directions, TEST as ORIGINAL
from trace_gates import CASES, TEST, gate_schedule
from trace_read import read

LABELS = ('key', 'write', 'correlated', 'linear')


def magnitudes(traces, state, noise, _target):
    plan = traces.moments.plan(SIGMA)
    observed = state+SIGMA*noise
    proposals = (plan.key, traces.write.direction, traces.correlated.direction, plan.direction)
    norms = []
    for q in proposals:
        before = np.linalg.norm(q, axis=-1)
        raw = np.linalg.norm(read(observed, q), axis=-1)
        norms.append(np.column_stack([before, raw.T]))
    return np.stack(norms, 1)


def trial(seeds, cases):
    key, value, _, _ = schedules()
    inputs = sample(seeds, key, value)
    return np.stack([stream(*inputs, value, *gate_schedule(a, b), magnitudes, tracker=Directions)
                     for _, a, b in cases], axis=1)


def report(writer, number, cases, data):
    if (data.shape[1:] != (len(cases), len(LAGS), len(LABELS), 3)
            or not np.isfinite(data).all() or data.min() < 0):
        raise ValueError('expected finite nonnegative direction and read lengths')
    for case, samples in zip(cases, data.transpose(1, 0, 2, 3, 4), strict=True):
        for j, lag in enumerate(LAGS):
            for k, method in enumerate(LABELS):
                q = samples[:, j, k, 0]
                x = samples[:, j, k, 1:]
                writer.writerow([number, case[0], lag, method, len(q), x.size, q.min(), x.min(),
                                 (q <= 1e-12).sum(), (x <= 1e-12).sum()])


def main(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['experiment', 'condition', 'lag', 'method', 'seeds', 'observations',
                     'min_query_norm', 'min_read_norm', 'tiny_queries', 'tiny_reads'])
    for number, seeds, cases in [(201, ORIGINAL, CASES[:1]), (202, TEST, CASES)]:
        values = np.concatenate([trial(seeds[i:i+128], cases) for i in range(0, len(seeds), 128)])
        report(writer, number, cases, values)
        out.flush()


if __name__ == '__main__':
    main(sys.stdout)
