"""Reconstruct 219 from dense write coefficients, polynomial reads and group matrices."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_innovation import correlation_column, forecasts
    from .verify_marked_gate import directions, full_history
    from .verify_panels import verify as compare
    from .verify_timed_compare import measure
else:
    from verify_innovation import correlation_column, forecasts
    from verify_marked_gate import directions, full_history
    from verify_panels import verify as compare
    from verify_timed_compare import measure

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(969300, 1002068)
LAGS = (1, 8, 32, 128)
CELLS = [f'{law} beta={b} sigma={s}' for law in ('pulse', 'edge', 'smooth')
         for b in ('0.5', '1.0') for s in ('0.03', '0.30')]
FIELDS = ('E S Q B4 B16 L15 X16 A16 signal squared_size s_length q_length pooled_length '
          'component length_gap_squared cross_term absent identity_error').split()


def features(seeds):
    def noise(i, shape):
        return np.stack([np.random.default_rng([s, 197, i]).standard_normal(shape) for s in seeds])

    n = len(seeds)
    t = np.arange(192)
    alpha = np.full(192, .995)
    transitions = np.stack([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
    errors = np.stack([noise(i, (4, 16, 16)) for i in (3, 4)])/4.
    panels = []
    for law in range(3):
        pulse = (t >= 64) & (t < 124) & (law < 2)
        a = np.tile(np.where(pulse, .93, .98)[:, None, None], (1, n, 1))
        b = np.tile(np.where(pulse, -.6, .6)[:, None, None], (1, n, 1))
        if law == 1:
            a[64, :, 0] = transitions[:, 0]
            b[64, :, 0] = transitions[:, 1]*1.6-.8
        keys = directions(noise(0, (192, 16)), a)
        values = np.stack([directions(noise(i, (192, 16)), b) for i in (1, 2)])
        for beta in (np.where(t == 63, 1., .5), np.where(t < 63, .5, 1.)):
            forecasts_all = forecasts(keys, values, alpha, beta)
            norm = np.linalg.norm(forecasts_all, axis=-1)
            similarity = (values*forecasts_all).sum(-1)/np.where(norm > 0., norm, 1.)
            products = correlation_column(np.clip(similarity, -1., 1.), 63)
            terms = []
            for j, w in enumerate(full_history(keys, beta, alpha, [64, 71, 95, 191])):
                terms.append(measure(w @ values, errors[:, :, j], None, values[:, :, 63],
                                     None, w @ products, None))
            panels.append(np.stack(terms, 2))
    return np.concatenate(panels, 1)


def calibration(folder):
    with (folder / 'length_reference.csv').open() as handle:
        energy = {(x['condition'], int(x['lag'])): float(x['mean_squared_size'])
                  for x in csv.DictReader(handle)}
    return np.array([[energy[f'{label} sigma={s}', t] for t in LAGS]
                     for label in ('base', 'write') for s in ('0.03', '0.30')]*3)


def scores(data, folder=ROOT):
    """Use a matrix of 32 × 32 weights per rule, then scalar loss formulas."""
    index = np.arange(32)
    same4, same16 = [np.equal.outer(index//k, index//k) for k in (4, 16)]
    partitions = [same4, same16, same16 & ~np.eye(32, dtype=bool), ~same16]
    weights = [mask/mask.sum(axis=1, keepdims=True) for mask in partitions]
    a, r, p, turn = np.moveaxis(data.reshape(-1, 32, 12, 4, 2, 4), -1, 0)
    own = np.clip(a/r, 0., 1.)
    fixed = np.clip(a/np.sqrt(calibration(folder)[..., None]), 0., 1.)

    def pooled(w):
        size2 = np.einsum('ij,bjcld->bicld', w, r**2)
        return np.minimum(a/np.sqrt(size2), 1.)

    small, live, other15, exchange = [pooled(w) for w in weights]
    selected = turn.copy()
    selected[..., -1, :] = p[..., -1, :]
    selected[:, :, 1::4, 1:3, :] = p[:, :, 1::4, 1:3, :]

    def loss(length, component):
        return 1.+length*(length-2.*component)

    methods = [loss(own, p), *[loss(x, selected) for x in
               (own, fixed, small, live, other15, exchange)], loss(live, p)]
    squared_gap = (fixed-live)**2
    diag = [a, r**2, own, fixed, live, selected, squared_gap, methods[2]-methods[4]-squared_gap,
            np.zeros_like(a), np.zeros_like(a)]
    return np.stack([*methods, *diag], -1).mean((1, 4))


def summaries(data):
    primary, desc = {}, {}
    for i, name in enumerate(CELLS):
        panel = data[:, i]
        average = panel.mean(1)
        for l, r in ((0, 2), (1, 2), (1, 4), (2, 4), (3, 4), (5, 4), (6, 4), (7, 4)):
            primary[f'{name} {FIELDS[l]}_minus_{FIELDS[r]}'] = average[:, l]-average[:, r]
        if i >= 4:
            change = data[:, i]-data[:, i % 4]
            primary[name+' shift'] = (change[..., 2]-change[..., 4]).mean(1)
        for j, lag in enumerate(('all', *LAGS)):
            for k, key in enumerate(FIELDS):
                desc[f'{name} lag={lag}', key] = (average if j == 0 else panel[:, j-1])[:, k]
    return primary, desc


def collect(folder=ROOT):
    return np.concatenate([scores(features(SEEDS[i:i+64]), folder)
                           for i in range(0, len(SEEDS), 64)])


def verify(folder=ROOT, data=None):
    compare(folder / 'pooled_compare.csv', 219, SEEDS[::32],
            *summaries(collect(folder) if data is None else data))


if __name__ == '__main__':
    verify()
