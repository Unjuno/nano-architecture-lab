"""Verify 207 by solving for the whole history and scaling the unnormalized projection."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_innovation import correlation_column, forecasts
    from .verify_marked_gate import directions, full_history
    from .verify_seed_report import verify as intervals
else:
    from verify_innovation import correlation_column, forecasts
    from verify_marked_gate import directions, full_history
    from verify_seed_report import verify as intervals

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(707300, 723684)
CONDITIONS = (('base', .995, .5), ('decay', .98, .5), ('write', .995, 1.), ('both', .98, 1.))
LAGS = (1, 8, 32, 128)


def scoring(y, key, truth, h, proxy, cov):
    x = (key[:, None, :] @ y)[..., 0, :]
    c = (np.linalg.solve(cov, h).swapaxes(1, 2) @ y)[..., 0, :]
    weight = np.clip((c*x).sum(-1)/(x*x).sum(-1), 0., 1.)
    outputs = [weight[..., None]*x, c]
    info = []
    ordinary = np.linalg.norm(x, axis=-1)
    for q in (proxy, h):
        projection = (q.swapaxes(-1, -2) @ y)[..., 0, :]
        length = np.linalg.norm(projection, axis=-1)
        if np.any(length == 0) or np.any(ordinary == 0):
            raise ArithmeticError('reference needs nonzero reads')
        desired = (q*q).sum(-2)[..., 0]/length
        capped = np.minimum(1., desired)
        size = np.minimum(capped, ordinary)
        gate = size/ordinary
        matched = projection*(ordinary/length)[..., None]
        outputs.extend([matched, projection, projection*(capped/length)[..., None],
                        projection*(size/length)[..., None], matched*gate[::-1, :, None]])
        info.extend([gate, desired > 1., capped > ordinary, np.zeros_like(gate)])
    loss = [np.linalg.norm(x-truth, axis=-1)**2 for x in outputs]
    return np.stack(loss+info, axis=-1).mean(0)


def observed(state, noise, key, truth, h, proxy, base):
    cov = base+.03**2*np.eye(16)
    return scoring(state+.03*noise, key, truth, h, proxy, cov)


def trial(seeds, *, measure=observed):
    time = np.arange(192)
    pulse = (time >= 64) & (time < 124)
    corr = np.where(pulse, -.6, .6)

    def noise(stream, shape):
        return np.stack([np.random.default_rng([seed, 197, stream]).standard_normal(shape)
                         for seed in seeds])

    keys = directions(noise(0, (192, 16)), np.where(pulse, .93, .98))
    values = np.stack([directions(noise(i, (192, 16)), corr) for i in (1, 2)])
    errors = np.stack([noise(i, (4, 16, 16)) for i in (3, 4)])/4
    gram = np.eye(192)
    for i in range(1, 192):
        gram[:i, i] = gram[i, :i] = np.cumprod(corr[i:0:-1])[::-1]
    panels = []
    for _, a, b in CONDITIONS:
        alpha = np.where(time >= 64, a, .995)
        beta = np.where(time >= 64, b, np.where(time == 63, 1., .5))
        predictions = forecasts(keys, values, alpha, beta)
        norm = np.linalg.norm(predictions, axis=-1)
        estimated = np.clip((values*predictions).sum(-1)/np.where(norm > 0., norm, 1.), -1., 1.)
        products = correlation_column(estimated, 63)
        terms = []
        for t, w in enumerate(full_history(keys, beta, alpha, [64, 71, 95, 191])):
            terms.append(measure(w @ values, errors[:, :, t], keys[:, 63], values[:, :, 63],
                                 w @ gram[:, 63:64], w @ products, w @ gram @ w.swapaxes(1, 2)))
        panels.append(np.stack(terms, 1))
    return np.stack(panels, 1)


def contrasts(data):
    average = data.mean(2)
    indices = [(2, 5), (6, 5), (0, 5), (3, 5), (5, 4), (7, 10), (11, 10), (0, 1)]
    gaps = [average[..., i]-average[..., j] for i, j in indices]
    gaps += [gaps[2]-.8*gaps[7], average[..., 5]-average[..., 10]]
    return np.stack(gaps, -1).reshape(len(data), -1)


def collect():
    return np.concatenate([trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)])


def verify(folder=ROOT, data=None):
    if data is None:
        data = collect()
    with (folder / 'energy_gate_pairs.csv').open() as handle:
        pairs = list(csv.DictReader(handle))
    np.testing.assert_array_equal([int(r['seed']) for r in pairs], SEEDS)
    expected = contrasts(data)
    stored = np.array([[float(v) for v in list(row.values())[1:]] for row in pairs])
    np.testing.assert_allclose(stored, expected, rtol=0., atol=5e-12)
    path = folder / 'energy_gate.csv'
    with path.open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['scope'] != 'primary']
    panel = np.concatenate([data.mean(2, keepdims=True), data], 2).reshape(len(data), -1)
    np.testing.assert_allclose([panel.mean(0), panel.std(0, ddof=1)/np.sqrt(len(SEEDS))],
                               [[float(r[k]) for r in rows] for k in ('mean', 'se')],
                               rtol=0., atol=1e-12)
    print(f'207 — verified {len(SEEDS)} seeds and {len(rows)} descriptive rows, '
          f'maximum paired discrepancy {abs(stored-expected).max():.3g}.')
    intervals(path, 207)


if __name__ == '__main__':
    verify()
