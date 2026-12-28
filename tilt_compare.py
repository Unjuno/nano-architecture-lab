"""Experiment 211. Tune a common step on one sample, then test it on a fresh one."""
import csv
from functools import partial
import sys

import numpy as np

from energy_gate import replay
from energy_read import unit_and_norm
from marked_gate import LAGS, sample, schedules
from projection_limit import SIGMAS
from seed_report import report
from tilt_read import basis, moment_step, observation_step, turn
from trace_gates import CASES, gate_schedule
from trace_read import dot, read

TUNE = range(839400, 843496)
TEST = range(843800, 860184)
GRID = (0., 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 1., 3/2)
FIELDS = ('E', 'T', 'X', 'V', 'N', 'M', 'C', 'query_cosine', 'output_cosine', 'original_length',
          'adjusted_length', 'E_absent', 'T_absent', 'X_absent', 'V_absent', 'N_absent',
          'M_absent', 'C_absent')
CELLS = tuple(f'{case} sigma={sigma:.2f}' for case, _, _ in CASES for sigma in SIGMAS)
TUNING_HEADER = ('coefficient', 'seeds', 'mean', *CELLS, 'selected')


def paired_loss(output, target):
    diff = output-target
    return dot(diff, diff).mean(0)


def measure(moments, direction, state, noise, target, *, coefficient=None):
    """None selects the tuning panel. A fixed positive coefficient selects the test panel."""
    panels = []
    for sigma in SIGMAS:
        y = state+sigma*noise
        first = basis(y, direction)
        step = observation_step(y, first.unit, first.projected)
        baseline = paired_loss(first.output, target)
        if coefficient is None:
            tilted = [turn(y, direction, first, step, x).fixed for x in GRID[1:]]
            panels.append(np.column_stack([baseline, *(paired_loss(z, target) for z in tilted)]))
            continue
        cov = .5*(moments.cov+moments.cov.swapaxes(1, 2))+sigma**2*np.eye(y.shape[-2])
        own = turn(y, direction, first, step, coefficient)
        other = turn(y, direction, first, observation_step(y[::-1], first.unit), coefficient)
        expected = turn(y, direction, first, moment_step(cov, first.unit), coefficient)
        negative = turn(y, direction, first, step, -coefficient)
        linear = read(y, moments.plan(sigma).direction)
        outputs = [own.fixed, other.fixed, expected.fixed, negative.fixed, own.adjusted, linear]
        cosine = dot(unit_and_norm(first.output)[0], unit_and_norm(own.fixed)[0])
        info = [own.cosine, cosine, first.length, own.adjusted_length,
                *((z == 0.).all(-1) for z in [first.output, *outputs])]
        panels.append(np.column_stack([baseline, *(paired_loss(z, target) for z in outputs),
                                      *(x.mean(0) for x in info)]))
    return np.stack(panels, 1)


def trial(seeds, coefficient=None):
    if coefficient is not None and coefficient not in GRID[1:]:
        raise ValueError('test requires a prespecified positive coefficient')
    key, corr, _, _ = schedules()
    inputs = sample(seeds, key, corr)
    panels = [replay(*inputs, corr, *gate_schedule(a, b),
                     measure=partial(measure, coefficient=coefficient)) for _, a, b in CASES]
    return np.stack(panels, 1).swapaxes(2, 3)


def tune(out, data):
    if data.shape[1:] != (len(CASES), len(SIGMAS), len(LAGS), len(GRID)):
        raise ValueError('incomplete tuning panel')
    per_cell = data.mean((0, 3)).reshape(len(CELLS), len(GRID))
    mean = per_cell.mean(0)
    if not np.isfinite(mean).all():
        raise ValueError('invalid tuning losses')
    index = 1+np.argmin(mean[1:])
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(TUNING_HEADER)
    for i, coefficient in enumerate(GRID):
        writer.writerow([coefficient, len(data), mean[i], *per_cell[:, i], int(i == index)])
    return GRID[index]


def selected(source):
    table = list(csv.DictReader(source))
    if (len(table) != len(GRID) or tuple(table[0]) != TUNING_HEADER
            or tuple(float(r['coefficient']) for r in table) != GRID
            or any(int(r['seeds']) != len(TUNE) for r in table)):
        raise ValueError('unexpected tuning sample or grid')
    means = np.array([float(r['mean']) for r in table])
    cells = np.array([[float(r[c]) for c in CELLS] for r in table])
    index = 1+np.argmin(means[1:])
    if (not np.isfinite(cells).all() or not np.allclose(means, cells.mean(1), rtol=0., atol=1e-14)
            or any(int(r['selected']) != int(i == index) for i, r in enumerate(table))):
        raise ValueError('inconsistent tuning results')
    return GRID[index]


def metrics(data):
    if data.shape[1:] != (len(CASES), len(SIGMAS), len(LAGS), len(FIELDS)):
        raise ValueError('incomplete evaluation panel')
    primary, descriptive = {}, {}
    panels = data.reshape(len(data), len(CELLS), len(LAGS), len(FIELDS))
    for name, panel in zip(CELLS, panels.swapaxes(0, 1), strict=True):
        mean = panel.mean(1)
        e, t, x, v, n, m, c = mean.T[:7]
        for key, col in [('E_minus_T', e-t), ('X_minus_T', x-t), ('V_minus_T', v-t),
                         ('N_minus_T', n-t), ('T_minus_M', t-m), ('E_minus_M', e-m),
                         ('T_minus_C', t-c)]:
            primary[f'{name} {key}'] = col
        for lag, rows in [('all', mean), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]:
            for field, col in zip(FIELDS, rows.T, strict=True):
                descriptive[f'{name} lag={lag}', field] = col
    return primary, descriptive


def run(seeds, coefficient=None):
    return np.concatenate([trial(seeds[i:i+128], coefficient) for i in range(0, len(seeds), 128)])


if __name__ == '__main__':
    if sys.argv[1:] == ['--tune']:
        tune(sys.stdout, run(TUNE))
    elif len(sys.argv) == 2:
        coefficient = selected(sys.stdin)
        data = run(TEST, coefficient)
        with open(sys.argv[1], 'w', newline='') as pairs_out:
            report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=211)
    else:
        raise SystemExit('use --tune or provide a pairs file and the tuning CSV on stdin')
