"""Reconstruct the pre-write predictions for 204 by solving for all residuals."""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

if __package__:
    from .verify_marked_gate import directions, full_history
    from .verify_seed_report import verify as intervals
else:
    from verify_marked_gate import directions, full_history
    from verify_seed_report import verify as intervals

ROOT = Path(__file__).resolve().parents[1]
LAGS = (1, 8, 32, 128)


def forecasts(keys, values, alpha, beta):
    """B maps previous residuals to predictions. Solve (I+diag(beta) B)D=diag(beta)V."""
    count, length, _ = keys.shape
    draws, _, _, width = values.shape
    decay = np.eye(length)
    for j in range(1, length):
        decay[j, :j] = np.cumprod(alpha[j:0:-1])[::-1]
    b = (keys @ keys.transpose(0, 2, 1))*np.tril(decay, -1)
    system = np.eye(length)+beta[:, None]*b
    rhs = beta[:, None]*values.transpose(1, 2, 0, 3).reshape(count, length, draws*width)
    innovations = np.stack([solve_triangular(a, v, lower=True)
                            for a, v in zip(system, rhs, strict=True)])
    return (b @ innovations).reshape(count, length, draws, width).transpose(2, 0, 1, 3)


def correlation_column(adjacent, mark):
    """Products to the left and right, excluding the correlation before the series."""
    left = np.cumprod(adjacent[..., mark:0:-1], -1)[..., ::-1]
    center = np.ones_like(adjacent[..., :1])
    right = np.cumprod(adjacent[..., mark+1:], -1)
    return np.concatenate([left, center, right], axis=-1)[..., None]


def trial(seeds, *, incoming_key=.93, incoming_value=-.6):
    n, mark = 192, 63
    t = np.arange(n)
    pulse = (t >= 64) & (t < 124)
    corr = np.where(pulse, -.6, .6)
    key_corr = np.where(pulse, .93, .98)
    key_corr[64], corr[64] = incoming_key, incoming_value
    alpha = np.full(n, .995)
    beta = np.where(t == mark, 1., .5)

    def normal(stream, shape):
        return np.stack([np.random.default_rng([s, 197, stream]).standard_normal(shape)
                         for s in seeds])

    key = directions(normal(0, (n, 16)), key_corr)
    values = np.stack([directions(normal(i, (n, 16)), corr) for i in (1, 2)])
    noise = np.stack([normal(i, (4, 16, 16)) for i in (3, 4)])/4
    predicted = forecasts(key, values, alpha, beta)
    norm = np.linalg.norm(predicted, axis=-1)
    estimated = np.clip((predicted*values).sum(-1)/np.where(norm == 0, 1., norm), -1., 1.)

    wrong_sign = np.signbit(estimated) != np.signbit(corr)
    wrong_sign |= (estimated == 0) != (corr == 0)
    deviation = np.stack([np.abs(estimated-corr), wrong_sign], -1).mean(0)
    stats = np.stack([deviation[:, mark], deviation[:, mark+1], deviation[:, 1:].mean(1)], 1)

    columns = full_history(key, beta, alpha, [mark+lag for lag in LAGS])
    exact = correlation_column(corr, mark)
    own = correlation_column(estimated, mark)
    results = []
    for j, w in enumerate(columns):
        observed = w @ values+.03*noise[:, :, j]
        raw = key[:, None, mark] @ observed
        size = np.linalg.norm(raw, axis=-1)
        losses = []
        for q in (w[:, :, mark:mark+1], w @ exact, w @ own, w @ own[::-1]):
            candidate = (q.swapaxes(-1, -2) @ observed)[..., 0, :]
            candidate_size = np.linalg.norm(candidate, axis=-1, keepdims=True)
            if np.any(candidate_size == 0):
                raise ValueError('unexpected zero proposal')
            error = candidate/candidate_size*size-values[:, :, mark]
            losses.append((error**2).sum(-1).mean(0))
        results.append(np.column_stack(losses))
    return np.stack(results, 1), stats


def verify(folder=ROOT):
    seeds = range(678000, 686192)
    batches = [trial(seeds[i:i+64]) for i in range(0, len(seeds), 64)]
    losses, stats = [np.concatenate(blocks) for blocks in zip(*batches, strict=True)]
    f, h, r, x = losses.mean(1).T
    expected = np.column_stack((f-h, f-r, .2*f+.8*h-r, x-r))
    with (folder / 'innovation_trace_pairs.csv').open() as stream:
        records = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row['seed']) for row in records], seeds)
    np.testing.assert_allclose(expected, [[float(x) for x in list(row.values())[1:]]
                                          for row in records], atol=5e-12, rtol=0)
    columns = np.column_stack([losses.mean(1), losses.reshape(len(seeds), -1),
                               stats.reshape(len(seeds), -1)])
    path = folder / 'innovation_trace.csv'
    with path.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row['scope'] != 'primary']
    np.testing.assert_allclose([columns.mean(0), columns.std(0, ddof=1)/np.sqrt(len(seeds))],
                               [[float(row[k]) for row in rows] for k in ('mean', 'se')],
                               atol=1e-12, rtol=0)
    print(f'204 — verified all {len(seeds)} seeds and {len(rows)} descriptive rows.')
    intervals(path, 204)


if __name__ == '__main__':
    verify()
