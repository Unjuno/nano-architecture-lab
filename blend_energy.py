"""Experiment 230. Fit a convex readout on separate sequences and transfer the weights."""
import csv
import sys

import numpy as np

from blended_read import coefficients, convex, fit, lookup
from conditional_write import coins, signs
from energy_read import compact_read
from lab import write_with_prediction
from marked_gate import MARK
from projection_energy import SIGMAS
from route_trace import decisions, select
from routed_memory import orthogonal
from seed_report import report
from single_trace import SingleTrace, prediction_cosine
from term_retention import inputs, LAGS
from trace_read import dot, read
from variable_write import RATES, schedule

TRAIN = range(1115200, 1119296)
TEST = range(1119500, 1127692)
LAWS = ('five', 'coin75', 'below75', 'above75', 'coin100', 'below100', 'above100')
OBSERVATIONS = {'all': tuple(range(10)), 'dense': tuple(range(8)), 'sparse': (0, 7, 8, 9)}
FIELDS = ('T', 'P', 'B', 'F', 'G', 'H', 'I', 'weight_G', 'weight_H', 'distance')
PAIRS = ('B_H', 'B_G', 'G_H', 'F_H', 'T_H', 'P_H', 'I_H')


def rate(law, lag, fixed, bit, previous, value, prediction):
    if law == 'five':
        return np.tile(fixed[:, lag-1], 2)
    below = signs(previous, value, prediction, bit)
    high = bit if law.startswith('coin') else below if law.startswith('below') else ~below
    return np.where(high, .75 if law.endswith('75') else 1., .5)


def stream(data, fixed, bits, law):
    """Yield both original and projected readouts before any mixing."""
    keys, values, noise = data
    n, _, d = keys.shape
    p = values.shape[-1]
    anchor = np.tile(keys[:, MARK], (2, 1))
    target = values[:, :, MARK].reshape(2*n, p)
    state = np.zeros((2*n, d, p))
    trace = SingleTrace(2*n, d)
    for time in range(keys.shape[1]):
        lag = time-MARK
        k = np.tile(keys[:, time], (2, 1))
        v = values[:, :, time].reshape(2*n, p)
        if lag > 0:
            b = rate(law, lag, fixed, bits[:, lag-1], prev, v, read(.995*state, k))
        else:
            b = np.full(2*n, .5 if lag else 1.)
        state, prediction = write_with_prediction(state, k, v, alpha=.995, beta=b[:, None, None])
        r = prediction_cosine(v, prediction)
        if lag == 1:
            select(trace, anchor, decisions(dot(k, anchor), r)[1])
        trace.push(k, alpha=.995, beta=b, corr=r, mark=lag == 0)
        prev = v
        if lag not in LAGS:
            continue
        t = trace.direction
        proj = orthogonal(t, k)
        eps = noise[:, :, LAGS.index(lag)].reshape(2*n, d, p)
        for sigma in SIGMAS:
            y = state+sigma*eps
            u, z = compact_read(y, t), compact_read(y, proj)
            if u.absent.any() or z.absent.any():
                raise ArithmeticError('missing calibration or evaluation direction')
            yield lag, sigma, b, y, t, proj, u.output, z.output, target


def calibration(seeds):
    data = inputs(seeds)
    result = np.empty((len(seeds), 2, 10, 2, 3))
    for lag, s, b, _, _, _, u, z, target in stream(data, schedule(seeds, 'five'), coins(seeds), 'five'):
        r, d = coefficients(u, z, target)
        records = np.column_stack([b, r, d])
        result[:, SIGMAS.index(s), LAGS.index(lag)] = records.reshape(2, len(seeds), 3).swapaxes(0, 1)
    return result


def reference(data, out=None):
    table = {}
    if out is not None:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['sigma', 'beta', 'lag', 'draws', 'mean_r', 'mean_d', 'weight'])
    for j, sigma in enumerate(SIGMAS):
        for b in RATES:
            for i, lag in enumerate((*LAGS, 'all')):
                rows = data[:, j] if lag == 'all' else data[:, j, i]
                chosen = rows[rows[..., 0] == b]
                if not len(chosen):
                    raise ArithmeticError('empty calibration group')
                r, d = chosen[:, 1:].mean(axis=0)
                weight = fit(r, d)
                table[sigma, b, str(lag)] = weight
                if out is not None:
                    writer.writerow([sigma, b, lag, len(chosen), r, d, weight])
    return table


def evaluate(part, table):
    lag, s, b, y, t, projected, u, z, target = part
    common, timed = [lookup(table, s, b, point) for point in ('all', lag)]
    hard = np.where((b >= .75)[:, None], z, u)
    g, h = [convex(u, z, weight) for weight in (common, timed)]
    inside = compact_read(y, convex(t, projected, timed))
    if inside.absent.any():
        raise ArithmeticError('zero interpolated direction')
    methods = (u, z, hard, .5*(u+z), g, h, inside.output)
    losses = [dot(out-target, out-target) for out in methods]
    r, d = coefficients(u, z, target)
    for weight, actual in zip((1., (b >= .75).astype(float), .5, common, timed), losses[1:6], strict=True):
        if not (abs(losses[0]-2.*r*weight+d*weight**2-actual) <= 1.e-12).all():
            raise ArithmeticError('quadratic mixture identity')
    return np.column_stack([*losses, common, timed, d])


def trial(seeds, table):
    data = inputs(seeds)
    fixed, bits = schedule(seeds, 'five'), coins(seeds)
    panel = np.empty((len(seeds), len(LAWS), 2, 10, len(FIELDS)))
    for i, law in enumerate(LAWS):
        for part in stream(data, fixed, bits, law):
            lag, sigma = part[:2]
            panel[:, i, SIGMAS.index(sigma), LAGS.index(lag)] = evaluate(part, table).reshape(
                2, len(seeds), len(FIELDS)).mean(0)
    return panel


def metrics(data):
    if data.shape[1:] != (7, 2, 10, 10):
        raise ValueError('incomplete mixing panel')
    primary, desc = {}, {}
    for i, law in enumerate(LAWS):
        for j, sigma in enumerate(SIGMAS):
            for window, indices in OBSERVATIONS.items():
                panel = np.take(data[:, i, j], indices, axis=1).mean(1)
                label = f'{law} sigma={sigma:.2f} {window}'
                values = dict(zip(FIELDS, panel.T, strict=True))
                for key, x in values.items():
                    desc[label, key] = x
                if window in ('all', 'sparse'):
                    for pair in PAIRS:
                        left, right = pair.split('_')
                        primary[label+' '+left+'_minus_'+right] = values[left]-values[right]
    return primary, desc


def collect(seeds, func):
    chunks = []
    for start in range(0, len(seeds), 128):
        chunks.append(func(seeds[start:start+128]))
        if len(chunks) % 4 == 0:
            print(start+128, 'training' if seeds == TRAIN else 'test', 'seeds', file=sys.stderr, flush=True)
    return np.concatenate(chunks)


if __name__ == '__main__':
    with open(sys.argv[1], 'w', newline='') as out:
        fitted = reference(collect(TRAIN, calibration), out)
    results = collect(TEST, lambda seeds: trial(seeds, fitted))
    with open(sys.argv[2], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(results), rng_seed=230, count_repeats=True)
