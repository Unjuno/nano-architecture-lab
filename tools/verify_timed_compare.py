"""Rebuild experiment 216 from the full history, a dense polynomial and scalar losses."""
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .verify_energy import trial as solve
    from .verify_panels import verify as compare
else:
    from verify_energy import trial as solve
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
TEST = range(931500, 947884)
LAGS = (1, 8, 32, 128)
CELLS = [f'{a} sigma={b}' for a in ('base', 'decay', 'write', 'both') for b in ('0.03', '0.30')]
FIELDS = ('E T F B S Q K L s f k initial_component tilted_component absent identity_error').split()


def measure(state, noise, key, truth, h, proxy, base):
    reads = []
    for sigma in (.03, .30):
        y = state+sigma*noise
        d = y @ y.swapaxes(-1, -2)
        q = proxy.swapaxes(-1, -2)
        sq = q @ proxy
        e = (q @ d @ proxy)/sq
        m = np.trace(d, axis1=-2, axis2=-1)[..., None, None]/16
        operator = (m+1.25*e)*np.eye(16)-.25*d
        first, second = [(x @ y)[..., 0, :] for x in (q, q @ operator)]
        norm = lambda x: np.linalg.norm(x, axis=-1)
        if np.any(np.minimum(norm(first), norm(second)) == 0.):
            raise ArithmeticError('unexpected zero projection')
        a = np.sqrt(sq[..., 0, 0])
        r = norm(first)/a
        p, turned = [(x*truth).sum(-1)/norm(x) for x in (first, second)]
        reads.append(np.stack([a, r, p, turned], -1).transpose(1, 0, 2))
    return np.stack(reads, 1)


def features(seeds):
    return solve(seeds, measure=measure).swapaxes(2, 3)


def collect():
    return np.concatenate([features(TEST[i:i+64]) for i in range(0, len(TEST), 64)])


def calibration(folder):
    with (folder / 'length_reference.csv').open() as handle:
        energy = {(x['condition'], int(x['lag'])): float(x['mean_squared_size'])
                  for x in csv.DictReader(handle)}
    with (folder / 'length_exchange.csv').open() as handle:
        means = {x['scope']: float(x['mean']) for x in csv.DictReader(handle)
                 if x['metric'] == 'F_length'}
    b = [[energy[c, t] for t in LAGS] for c in CELLS]
    k = [[means[f'{c} lag={t}'] for t in LAGS] for c in CELLS]
    return np.array(b), np.array(k)


def scores(data, folder=ROOT):
    b, fixed = calibration(folder)
    a, r, p, turn = np.moveaxis(data.reshape(len(data), 8, 4, 2, 4), -1, 0)
    s = np.clip(a/r, 0., 1.)
    f = np.clip(a/np.sqrt(b[..., None]), 0., 1.)
    k = np.broadcast_to(fixed[..., None], s.shape)
    # One post-mark read for noisy half writes, three for all other schedules.
    selected = turn.copy()
    selected[..., 3, :] = p[..., 3, :]
    selected[:, [1, 3], 1:3, :] = p[:, [1, 3], 1:3, :]

    def loss(length, component):
        return 1.+length*(length-2.*component)

    estimates = [loss(s, p), loss(s, turn), loss(f, p), loss(f, turn),
                 loss(s, selected), loss(f, selected), loss(k, p), loss(k, selected)]
    table = np.stack([*estimates, s, f, k, p, turn, np.zeros_like(s), np.zeros_like(s)], -1)
    return table.mean(-2), (2*(f-s)*(turn-p)).mean(-1)


def summaries(data, folder=ROOT):
    table, difference = scores(data, folder)
    primary, descriptive = {}, {}
    for i, name in enumerate(CELLS):
        panel = table[:, i]
        for pair in ('ET', 'EF', 'FB', 'TB', 'EQ', 'FQ', 'SQ', 'BQ', 'KF', 'LQ'):
            j, k = [FIELDS.index(x) for x in pair]
            primary[f'{name} {pair[0]}_minus_{pair[1]}'] = (panel[..., j]-panel[..., k]).mean(1)
        primary[name+' interaction'] = difference[:, i].mean(1)
        for lag in ('all', *LAGS):
            rows = panel.mean(1) if lag == 'all' else panel[:, LAGS.index(lag)]
            for j, field in enumerate(FIELDS):
                descriptive[f'{name} lag={lag}', field] = rows[:, j]
    return primary, descriptive


def verify(folder=ROOT, data=None):
    compare(folder / 'timed_compare.csv', 216, TEST,
            *summaries(collect() if data is None else data, folder))


if __name__ == '__main__':
    verify()
