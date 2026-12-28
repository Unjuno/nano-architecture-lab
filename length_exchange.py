"""Experiment 212. Separate amplitude swaps and calibrate on independent unlabeled reads."""
import csv
import sys
from typing import NamedTuple

import numpy as np

from energy_read import unit_and_norm
from marked_gate import LAGS, MARK, sample, schedules
from predicted_memory import CompactMemory
from projection_limit import SIGMAS
from seed_report import report
from trace_gates import CASES, gate_schedule
from trace_read import dot, read

REFERENCE = range(860400, 864496)
TEST = range(864800, 881184)
CELLS = [f'{label} sigma={s:.2f}' for label, _, _ in CASES for s in SIGMAS]
METHODS = ('E', 'A', 'R', 'X', 'F', 'P')
FIELDS = (*METHODS, 'signal', 'size', 'target_component',
          *(m+'_length' for m in METHODS), *(m+'_clipped' for m in METHODS),
          'missing', 'identity_error')
REFERENCE_HEADER = ['condition', 'lag', 'seeds', 'mean_squared_size', 'se']


class Components(NamedTuple):
    unit: np.ndarray
    signal: np.ndarray
    size: np.ndarray
    missing: np.ndarray


def components(observed, trace):
    """Extract (d, a, r) without looking at the marked key or target."""
    u, signal = unit_and_norm(trace)
    unit, size = unit_and_norm(read(observed, u))
    return Components(unit, signal, size, (signal == 0.) | (size == 0.))


def amplitudes(features, reference):
    """Swap only the scalar numerator and denominator, retaining the recipient's direction."""
    if not np.isfinite(reference) or reference <= 0.:
        raise ValueError('expected a positive calibration moment')
    a, r = features.signal, features.size
    if len(a) != 2:
        raise ValueError('expected two redraws')

    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x), where=y > 0.)

    raw = np.stack([ratio(a, r), ratio(a[::-1], r), ratio(a, r[::-1]), ratio(a[::-1], r[::-1]),
                    a/np.sqrt(reference), a*r/reference], -1)
    raw = np.where(features.missing[..., None], 0., raw)
    return np.minimum(1., raw), raw > 1.


def score(features, target, reference):
    lengths, capped = amplitudes(features, reference)
    diff = lengths[..., None]*features.unit[..., None, :]-target[..., None, :]
    loss = dot(diff, diff).mean(0)
    component = dot(features.unit, target)
    identity = (lengths[0, :, 0]-lengths[1, :, 0])*(component[0]-component[1])
    discrepancy = np.where(features.missing.any(0), 0., np.abs(loss[:, 3]-loss[:, 0]-identity))
    if not (discrepancy <= 1e-12).all():
        raise ArithmeticError('exchange identity failed')
    return np.column_stack([loss, features.signal.mean(0), features.size.mean(0), component.mean(0),
                            lengths.mean(0), capped.mean(0), features.missing.mean(0), discrepancy])


def replay(keys, values, noise, alpha, beta, reference):
    """No branch in the reference stage scores against a target."""
    n, length, dim = keys.shape
    width = values.shape[-1]
    memory = CompactMemory(2*n, dim, width)
    panels = []
    for t in range(length):
        memory.write(np.tile(keys[:, t], (2, 1)), values[:, :, t].reshape(2*n, width),
                     alpha=alpha[t], beta=beta[t], mark=t == MARK)
        if t-MARK in LAGS:
            j = len(panels)
            readings = []
            for k, sigma in enumerate(SIGMAS):
                observed = memory.state.reshape(2, n, dim, width)+sigma*noise[:, :, j]
                features = components(observed, memory.trace.direction.reshape(2, n, dim))
                if reference is None:
                    readings.append((features.size**2).mean(0))
                else:
                    readings.append(score(features, values[:, :, MARK], reference[k, j]))
            panels.append(np.stack(readings, 1))
    return np.stack(panels, 2)


def trial(seeds, reference=None):
    key, corr, _, _ = schedules()
    inputs = sample(seeds, key, corr)
    return np.stack([replay(*inputs, *gate_schedule(a, b), None if reference is None else reference[i])
                     for i, (_, a, b) in enumerate(CASES)], 1)


def grid():
    return [(case, lag) for case in CELLS for lag in LAGS]


def calibrate(out, data):
    if data.shape != (len(REFERENCE), len(CASES), len(SIGMAS), len(LAGS)):
        raise ValueError('incomplete calibration data')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(REFERENCE_HEADER)
    for (key, lag), column in zip(grid(), data.reshape(len(data), -1).T, strict=True):
        writer.writerow([key, lag, len(data), column.mean(), column.std(ddof=1)/np.sqrt(len(data))])


def load_reference(source):
    reader = csv.DictReader(source)
    rows = list(reader)
    if (reader.fieldnames != REFERENCE_HEADER
            or [(r['condition'], int(r['lag'])) for r in rows] != grid()
            or any(int(r['seeds']) != len(REFERENCE) for r in rows)):
        raise ValueError('unexpected calibration conditions, lags or sample size')
    means = np.array([float(r['mean_squared_size']) for r in rows])
    if not np.all((means > 0.) & np.isfinite(means)):
        raise ValueError('invalid reference energy')
    return means.reshape(len(CASES), len(SIGMAS), len(LAGS))


def metrics(data):
    if data.shape[1:] != (len(CASES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete evaluation data')
    primary, descriptive = {}, {}
    panels = data.reshape(len(data), len(CELLS), len(LAGS), len(FIELDS))
    for name, panel in zip(CELLS, panels.swapaxes(0, 1), strict=True):
        mean = panel.mean(1)
        e, a, r, x, f, p = mean.T[:6]
        numerator, denominator = .5*((a-e)+(x-r)), .5*((r-e)+(x-a))
        for key, col in [('X_minus_E', x-e), ('numerator', numerator), ('denominator', denominator),
                         ('numerator_minus_denominator', numerator-denominator),
                         ('E_minus_F', e-f), ('E_minus_P', e-p), ('F_minus_P', f-p)]:
            primary[f'{name} {key}'] = col
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, col in zip(FIELDS, rows.T, strict=True):
                descriptive[f'{name} lag={lag}', field] = col
    return primary, descriptive


def run(seeds, reference=None):
    return np.concatenate([trial(seeds[i:i+128], reference) for i in range(0, len(seeds), 128)])


if __name__ == '__main__':
    if sys.argv[1:] == ['--calibrate']:
        calibrate(sys.stdout, run(REFERENCE))
    elif len(sys.argv) == 2:
        data = run(TEST, load_reference(sys.stdin))
        print('maximum identity discrepancy', data[..., -1].max(), file=sys.stderr)
        with open(sys.argv[1], 'w', newline='') as pairs_out:
            report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=212)
    else:
        raise SystemExit('use --calibrate or provide a pairs file and the calibration CSV on stdin')
