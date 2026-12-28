"""Experiment 213. Factor the first post-mark write and subsequent writes."""
import sys

import numpy as np

from lab import write_with_prediction
from marked_gate import LAGS, MARK, SIGMA
from route_trace import decisions, sample, select
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from trace_read import WriteDirection, dot, read, reorient

TEST = range(881500, 914268)
CELLS = ((.5, .5), (.5, 1.), (1., .5), (1., 1.))
FIELDS = ('F', 'R', 'T', 'J')


def first_direction(original, key, alpha, beta):
    """Compute f1 on demand using only the keys at the mark and the next write."""
    return alpha*(original-beta*key*dot(key, original)[..., None])


def replay(keys, values, noise, first, later):
    """Keep F and R separately only to score the two fixed controls."""
    n, steps, dim = keys.shape
    width = values.shape[-1]
    anchor = keys[:, MARK]
    schedule = np.full(steps, later, dtype=float)
    schedule[:MARK] = .5
    schedule[MARK:MARK+2] = 1., first
    state = np.zeros((2*n, dim, width))
    prediction, selected = [SingleTrace(2*n, dim) for _ in range(2)]
    write = WriteDirection()
    observations = []
    for t in range(steps):
        lag = t-MARK
        beta = schedule[t]
        k = keys[:, t]
        duplicated = np.tile(k, (2, 1))
        value = values[:, :, t].reshape(2*n, width)
        state, x = write_with_prediction(state, duplicated, value, alpha=.995, beta=beta)
        estimate = prediction_cosine(value, x)
        if lag == 1:
            _, choose = decisions(dot(anchor, k), estimate.reshape(2, n))
            select(selected, np.tile(anchor, (2, 1)), choose.ravel())
        controls = dict(alpha=.995, beta=beta, mark=lag == 0)
        write.push(k, **controls)
        for tracker in (prediction, selected):
            tracker.push(duplicated, corr=estimate, **controls)
        if lag not in LAGS:
            continue
        y = state.reshape(2, n, dim, width)+SIGMA*noise[:, :, len(observations)]
        ordinary = read(y, anchor)
        f = reorient(y, write.direction, ordinary)[0]
        r, t_choice = [reorient(y, a.direction.reshape(2, n, dim), ordinary)[0]
                       for a in (prediction, selected)]
        if lag == 1 and beta == 1.:
            direction = first_direction(anchor, k, .995, beta)
            special = reorient(y, direction, ordinary)[0]
            np.testing.assert_array_equal(special, f)
            if np.any(np.abs(dot(direction, k)) > 1e-12):
                raise ArithmeticError('first full write failed to remove the new key component')
        else:
            special = t_choice
        if lag == 1:
            immediate = np.stack([f, r, t_choice, special])
        truth = values[:, :, MARK]
        losses = [dot(p-truth, p-truth) for p in (f, r, t_choice, special)]
        observations.append(np.stack(losses, -1).mean(0))
    return np.stack(observations, 1), immediate


def trial(seeds):
    inputs = sample(seeds)
    panels = []
    for b, c in CELLS:
        data, outputs = replay(*inputs, b, c)
        if c == .5:
            first = outputs
        else:
            np.testing.assert_array_equal(outputs, first)
        if b == .5:
            np.testing.assert_array_equal(data[..., 2], data[..., 3])
        panels.append(data)
    return np.stack(panels, 1)


def metrics(data):
    if data.shape[1:] != (len(CELLS), len(LAGS), len(FIELDS)):
        raise ValueError('expected four crossed schedules and four lags')
    primary, descriptive, late = {}, {}, []
    for i, (b, c) in enumerate(CELLS):
        label = f'b={b:.1f} c={c:.1f}'
        panel = data[:, i]
        mean = panel.mean(1)
        delayed = panel[:, 1:].mean(1)
        f, r, t, j = mean.T
        primary[label+' F_minus_T'] = f-t
        primary[label+' R_minus_T'] = r-t
        if c == .5:
            primary[f'b={b:.1f} first_F_minus_T'] = panel[:, 0, 0]-panel[:, 0, 2]
        late.append(delayed[:, 0]-delayed[:, 2])
        primary[label+' late_F_minus_T'] = late[-1]
        if b == 1.:
            for key, value in [('F_minus_J', f-j), ('T_minus_J', t-j), ('R_minus_J', r-j)]:
                primary[f'{label} {key}'] = value
        parts = [('all', mean), ('late', delayed), *zip(LAGS, panel.transpose(1, 0, 2), strict=True)]
        for lag, rows in parts:
            for field, values in zip(FIELDS, rows.T, strict=True):
                descriptive[f'{label} lag={lag}', field] = values
    ll, lh, hl, hh = late
    primary['late_first_write_effect'] = ((hl-ll)+(hh-lh))/2
    primary['late_later_write_effect'] = ((lh-ll)+(hh-hl))/2
    primary['late_interaction'] = (hh-hl)-(lh-ll)
    return primary, descriptive


if __name__ == '__main__':
    data = np.concatenate([trial(TEST[i:i+128]) for i in range(0, len(TEST), 128)])
    with open(sys.argv[1], 'w', newline='') as pairs_out:
        report(sys.stdout, pairs_out, TEST, *metrics(data), rng_seed=213, count_repeats=True)
