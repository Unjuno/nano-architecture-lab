"""Rebuild 230 from triangular histories, separate losses and output distances."""
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_conditional_write import residuals
    from .verify_innovation import correlation_column
    from .verify_panels import verify
    from .verify_variable_write import rates, sequences, solve
else:
    from verify_conditional_write import residuals
    from verify_innovation import correlation_column
    from verify_panels import verify
    from verify_variable_write import rates, sequences, solve

ROOT = Path(__file__).resolve().parents[1]
TRAIN = range(1115200, 1119296)
TEST = range(1119500, 1127692)
NAMES = 'five coin75 below75 above75 coin100 below100 above100'.split()
LAGS = [1, 2, 3, 4, 5, 6, 7, 8, 32, 128]
LEVELS = [.03, .3]
RATES = [.5, .75, .9, .99, 1.]
FIELDS = 'T P B F G H I weight_G weight_H distance'.split()


def norm2(x):
    return (x*x).sum(-1)


def output(reading, q):
    size = np.linalg.norm(reading, axis=-1)
    if not (size > 0.).all():
        raise ArithmeticError('undefined direction')
    return reading*np.minimum(1./size, norm2(q)/size**2)[:, None]


def path(keys, values, noise, alignment, coin, kernel, decay, mixed, name, table):
    n = len(keys)
    if name == 'five':
        gates = mixed
        residual = solve(kernel, gates, values[None])[0]
    else:
        law = name[:-2] if name.endswith('75') else name[:-3]
        high = .75 if name.endswith('75') else 1.
        residual, gates, _ = residuals(values, kernel, coin, high, law)
    forecast = kernel @ residual
    power = np.linalg.norm(forecast, axis=2)
    corr = (forecast*values).sum(-1)/np.where(power > 0., power, 1.)
    use = (alignment >= .665) | ((alignment >= .2) & (corr[:, 64] < 0.))
    column = correlation_column(corr.clip(-1., 1.), 63)
    column = np.where(use[:, None, None], column, np.arange(192)[:, None] == 63)
    factor = solve(kernel, gates, column[None])[0]
    truth = values[:, 63]
    results = []
    for j, lag in enumerate(LAGS):
        t = 63+lag
        weights = keys[:, :t+1].swapaxes(1, 2)*decay[t, :t+1]
        state = weights @ residual[:, :t+1]
        q = (weights @ factor[:, :t+1])[:, :, 0]
        key = keys[:, t]
        p = q-(key*q).sum(1, keepdims=True)*key
        b = gates[:, t]
        rows = []
        for s in LEVELS:
            obs = state+(s/.03)*noise[:, j]
            t_read = (q[:, None] @ obs)[:, 0]
            p_read = (p[:, None] @ obs)[:, 0]
            original = output(t_read, q)
            projected = output(p_read, p)
            left = norm2(original-truth)
            right = norm2(projected-truth)
            d = norm2(original-projected)
            if table is None:
                rows.append(np.column_stack([b, .5*(left-right+d), d]))
                continue

            def interpolate(w):
                return (1.-w)*left+w*right-w*(1.-w)*d

            g, h = [np.array([table[s, x, k] for x in b]) for k in ('all', str(lag))]
            mixed_q = q+h[:, None]*(p-q)
            image = t_read+h[:, None]*(p_read-t_read)
            inside = output(image, mixed_q)
            rows.append(np.column_stack([left, right, np.where(b > .5, right, left),
                                         interpolate(.5), interpolate(g), interpolate(h),
                                         norm2(inside-truth), g, h, d]))
        results.append(np.stack(rows, 1))
    batch = np.stack(results, 2).reshape(2, n//2, 2, 10, -1)
    return batch.mean(0) if table is not None else batch.transpose(1, 2, 3, 0, 4)


def trial(seeds, table=None):
    n = len(seeds)
    keys, values, noise, alignment = sequences(seeds)
    t = np.arange(192)
    delay = t[:, None]-t
    decay = np.where(delay >= 0, .995**delay, 0.)
    kernel = np.tril((keys @ keys.swapaxes(1, 2))*decay, -1)
    coin = np.array([np.random.default_rng([s, 229, i]).choice([False, True], 128)
                     for i in (1, 2) for s in seeds])
    args = (np.tile(keys, (2, 1, 1)), values.reshape(2*n, 192, 16), noise.reshape(2*n, 10, 16, 16),
            np.tile(alignment, 2), coin, np.tile(kernel, (2, 1, 1)), decay,
            np.tile(rates(seeds, 1, 0), (2, 1)))
    if table is None:
        return path(*args, 'five', None)
    return np.stack([path(*args, name, table) for name in NAMES], 1)


def fit_table(data):
    weights, summary = {}, {}
    for i, level in enumerate(LEVELS):
        for gate in RATES:
            for j, lag in enumerate([*LAGS, 'all']):
                x = data[:, i] if lag == 'all' else data[:, i, j]
                selected = x[x[..., 0] == gate]
                r, d = selected[:, 1:].T
                if not len(r):
                    raise ArithmeticError('no training samples')
                # Compare the unconstrained solution with the two endpoints.
                if d.mean() <= 1.e-12:
                    weight = .5
                else:
                    weight = min(max(0., r.sum()/d.sum()), 1.)
                key = level, gate, str(lag)
                weights[key] = weight
                summary[key] = [len(selected), r.mean(), d.mean(), weight]
                change = d.mean()*weight**2-2*r.mean()*weight
                bound = 4.e-6 if d.mean() <= 1.e-12 else 1.e-13
                if change > bound or change > d.mean()-2*r.mean()+bound:
                    raise ArithmeticError('worse than an endpoint on the training sample')
    return weights, summary


def summaries(data):
    primary, desc = {}, {}
    pairs = [(2, 5), (2, 4), (4, 5), (3, 5), (0, 5), (1, 5), (6, 5)]
    for i, name in enumerate(NAMES):
        for j, s in enumerate(('0.03', '0.30')):
            cell = data[:, i, j]
            for window, rows in [('all', cell), ('dense', cell[:, :8]), ('sparse', cell[:, [0, 7, 8, 9]])]:
                label = f'{name} sigma={s} {window}'
                for col, field in enumerate(FIELDS):
                    desc[label, field] = rows[..., col].mean(1)
                if window != 'dense':
                    for l, r in pairs:
                        primary[f'{label} {FIELDS[l]}_minus_{FIELDS[r]}'] = (rows[..., l]-rows[..., r]).mean(1)
    return primary, desc


def collect(seeds, table=None):
    batches = []
    for start in range(0, len(seeds), 32):
        batches.append(trial(seeds[start:start+32], table))
        if len(batches) % 16 == 0:
            print(start+32, 'calibration' if table is None else 'reference', 'seeds', flush=True)
    return np.concatenate(batches)


def check(directory):
    table, estimates = fit_table(collect(TRAIN))
    with (directory/'blend_reference.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(float(r['sigma']), float(r['beta']), r['lag']) for r in rows]
    if keys != list(table):
        raise ValueError('wrong calibration cells')
    recorded = np.array([[float(r[k]) for k in ('draws', 'mean_r', 'mean_d', 'weight')] for r in rows])
    discrepancy = abs(np.array(list(estimates.values()))-recorded)
    if not (discrepancy <= [0., 1.e-12, 1.e-12, 1.e-9]).all():
        raise ArithmeticError(discrepancy.max(0))
    print(f'230 — {len(rows)} calibration cells, maximum weight discrepancy {discrepancy[:, 3].max():.3g}.',
          flush=True)
    verify(directory/'blend_energy.csv', 230, TEST, *summaries(collect(TEST, table)), tolerance=1.e-9)


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
