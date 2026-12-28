"""Reconstruct 210 by selecting between full-history columns at evaluation time."""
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
SEEDS = range(806400, 839168)


def trial(seeds, *, writes=((.5, .5), (1., 1.))):
    n = len(seeds)
    time = np.arange(192)
    pulse = (time > 63) & (time <= 123)
    parameters = np.array([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
    key_rates = np.repeat(np.where(pulse, .93, .98)[:, None, None], n, axis=1)
    value_rates = np.repeat(np.where(pulse, -.6, .6)[:, None, None], n, axis=1)
    key_rates[64, :, 0] = parameters[:, 0]
    value_rates[64, :, 0] = 1.6*parameters[:, 1]-.8

    def draw(index, shape):
        return np.stack([np.random.default_rng([s, 197, index]).normal(size=shape) for s in seeds])

    k = directions(draw(0, (192, 16)), key_rates)
    v = np.stack([directions(draw(i, (192, 16)), value_rates) for i in (1, 2)])
    noise = np.stack([draw(i, (4, 16, 16)) for i in (3, 4)])/4
    a = parameters[:, 0]
    np.testing.assert_allclose(a, (k[:, 63]*k[:, 64]).sum(1), rtol=0., atol=1e-12)
    panels = []
    for b, c in writes:
        alpha = np.full(192, .995)
        beta = np.where(time > 64, c, np.where(time == 63, 1., .5))
        beta[64] = b
        prediction = forecasts(k, v, alpha, beta)
        size = np.linalg.norm(prediction, axis=-1)
        proxy = np.clip((v*prediction).sum(-1)/np.where(size > 0, size, 1.), -1., 1.)
        column = correlation_column(proxy, 63)
        high = np.broadcast_to(a >= .665, (2, n))
        choice = np.where(a < .2, False, np.where(a < .665, proxy[:, :, 64] < 0., True))
        indicators = [high, choice, choice ^ high, choice ^ choice[::-1]]
        observations = []
        for j, w in enumerate(full_history(k, beta, alpha, [64, 71, 95, 191])):
            y = w @ v+.03*noise[:, :, j]
            raw = k[:, None, 63] @ y
            norm = np.linalg.norm(raw, axis=-1)

            def loss(direction):
                z = (direction.swapaxes(-1, -2) @ y)[..., 0, :]
                length = np.linalg.norm(z, axis=2, keepdims=True)
                if not (length > 0).all():
                    raise ValueError('unexpected zero read')
                return np.linalg.norm(norm*z/length-v[:, :, 63], axis=-1)**2

            f, r = loss(w[:, :, 63:64]), loss(w @ column)
            scores = [f, r, np.where(high, r, f), np.where(choice, r, f),
                      np.where(choice[::-1], r, f)]
            observations.append(np.column_stack([*(x.mean(0) for x in scores+indicators),
                                                 np.zeros(n)]))
        panels.append(np.stack(observations, 1))
    return np.stack(panels, 1), a


def contrasts(data):
    means = data.mean(2)
    order = [(0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (4, 3)]
    return np.column_stack([means[:, i, l]-means[:, i, r] for i in (0, 1) for l, r in order])


def verify(folder=ROOT):
    blocks = [trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)]
    data, a = [np.concatenate(parts) for parts in zip(*blocks, strict=True)]
    with (folder / 'route_trace_pairs.csv').open() as source:
        pairs = list(csv.DictReader(source))
    np.testing.assert_array_equal([int(r['seed']) for r in pairs], SEEDS)
    expected = contrasts(data)
    actual = np.array([[float(x) for x in list(r.values())[1:]] for r in pairs])
    np.testing.assert_allclose(expected, actual, atol=5e-12, rtol=0.)
    summary = folder / 'route_trace.csv'
    with summary.open() as source:
        rows = [r for r in csv.DictReader(source) if r['scope'] != 'primary']
    columns = np.concatenate([data.mean(2, keepdims=True), data], axis=2).reshape(len(SEEDS), -1)
    np.testing.assert_allclose([columns.mean(0), columns.std(0, ddof=1)/np.sqrt(len(data))],
                               [[float(r[k]) for r in rows] for k in ('mean', 'se')],
                               atol=1e-12, rtol=0.)
    with (folder / 'route_trace_ranges.csv').open() as source:
        ranges = np.array([[float(x) for x in row] for row in list(csv.reader(source))[1:]])
    binned = []
    for i, beta in enumerate((.5, 1.)):
        for left, right in ((0., .2), (.2, .665), (.665, 1.)):
            mask = (a >= left) & (a < right)
            binned.append([beta, left, right, mask.sum(), *data[mask, i, :, :-1].mean((0, 1))])
    np.testing.assert_allclose(ranges, binned, atol=5e-12, rtol=0.)
    print(f'210 — {len(SEEDS)} seeds, {len(rows)} descriptions, six conditional means, '
          f'maximum paired discrepancy {abs(expected-actual).max():.3g}.')
    intervals(summary, 210)


if __name__ == '__main__':
    verify()
