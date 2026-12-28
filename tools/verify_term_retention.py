"""Check 220 by masking columns of the full write history at each evaluation time."""
from pathlib import Path

import numpy as np

if __package__:
    from .verify_innovation import correlation_column, forecasts
    from .verify_marked_gate import directions, full_history
    from .verify_panels import verify as compare
else:
    from verify_innovation import correlation_column, forecasts
    from verify_marked_gate import directions, full_history
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1002500, 1035268)
TIMES = [64, 65, 66, 67, 68, 69, 70, 71, 95, 191]
FIELDS = 'F H D K T O J1 J5 M'.split()


def trial(seeds):
    n = len(seeds)
    time = np.arange(192)
    pulse = (time >= 64) & (time < 124)
    choice = np.stack([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
    a = np.tile(np.where(pulse, .93, .98)[:, None, None], (1, n, 1))
    b = np.tile(np.where(pulse, -.6, .6)[:, None, None], (1, n, 1))
    a[64, :, 0] = choice[:, 0]
    b[64, :, 0] = choice[:, 1]*1.6-.8

    def raw(i, shape):
        return np.stack([np.random.default_rng([s, 197, i]).normal(size=shape) for s in seeds])

    keys = directions(raw(0, (192, 16)), a)
    values = np.stack([directions(raw(i, (192, 16)), b) for i in (1, 2)])
    noise = np.empty((2, n, 10, 16, 16))
    for i in range(2):
        noise[i][:, [0, 7, 8, 9]] = raw(i+3, (4, 16, 16))
        noise[i, :, 1:7] = raw(i+5, (6, 16, 16))
    truth = values[:, :, 63]
    panels = []
    for c in (.5, 1.):
        alpha = np.full(192, .995)
        beta = np.where(time >= 65, c, np.where(time >= 63, 1., .5))
        predictions = forecasts(keys, values, alpha, beta)
        size = np.linalg.norm(predictions, axis=-1)
        r = (predictions*values).sum(-1)/np.where(size == 0., 1., size)
        mask = np.where(choice[:, 0] < .2, False,
                        np.where(choice[:, 0] >= .665, True, r[..., 64] < 0))
        column = correlation_column(r.clip(-1., 1.), 63)[..., 0]
        col = np.where(mask[..., None], column, time == 63)
        readings = []
        for j, w in enumerate(full_history(keys, beta, alpha, TIMES)):
            y = w @ values+(.03/4.)*noise[:, :, j]
            ordinary = np.linalg.norm(keys[:, None, 63] @ y, axis=-1)
            keep = np.array([time == 63, time <= 63, time <= 64, time != 64,
                             time >= 0, time != TIMES[j]])
            query = (col[..., None, :]*keep) @ w.swapaxes(1, 2)
            projection = query @ y
            norm = np.linalg.norm(projection, axis=-1)
            if (norm == 0.).any():
                raise ValueError('undefined direction')
            out = projection*(ordinary/norm)[..., None]
            readings.append(np.linalg.norm(out-truth[:, :, None], axis=-1)**2)
        panel = np.stack(readings, 2).mean(0)
        f, h, t = [panel[..., i] for i in (0, 1, 4)]
        one, five = np.array(TIMES) <= 64, np.array(TIMES) <= 68
        rules = np.stack([np.where(one, f, t), np.where(five, f, t), np.where(one, h, t)], -1)
        panels.append(np.concatenate([panel, rules], -1))
    return np.stack(panels, 1)


def summaries(data):
    primary, desc = {}, {}
    first = data[:, 0, 0]
    primary['first F_minus_H'] = first[:, 0]-first[:, 1]
    primary['first H_minus_T'] = first[:, 1]-first[:, 4]
    for i, c in enumerate(('0.5', '1.0')):
        panel = data[:, i]
        windows = [('middle', panel[:, 1:7]), ('late', panel[:, 7:]),
                   ('dense', panel[:, :8]), ('sparse', panel[:, [0, 7, 8, 9]])]
        for j, (name, values) in enumerate(windows):
            tag = f'c={c} {name}'
            if j < 2:
                pairs = [(1, 4), (1, 2), (1, 3), (3, 4), (2, 4), (4, 5)]
            else:
                pairs = [(6, 1), (8, 1), (8, 2), (8, 3), (8, 5)]
                if j == 2:
                    pairs.extend([(7, 1), (7, 3), (7, 6)])
            for l, r in pairs:
                primary[f'{tag} {FIELDS[l]}_minus_{FIELDS[r]}'] = (values[..., l]-values[..., r]).mean(1)
            if j < 2:
                primary[tag+' interaction'] = ((values[..., 2]-values[..., 4])
                                               -(values[..., 1]-values[..., 3])).mean(1)
            for k, label in enumerate(FIELDS):
                desc[tag, label] = values[..., k].mean(1)
        for k, time in enumerate(TIMES):
            for j, method in enumerate(FIELDS):
                desc[f'c={c} lag={time-63}', method] = panel[:, k, j]
    return primary, desc


def collect():
    return np.concatenate([trial(SEEDS[i:i+32]) for i in range(0, len(SEEDS), 32)])


def verify(folder=ROOT, data=None):
    compare(folder / 'term_retention.csv', 220, SEEDS,
            *summaries(collect() if data is None else data))


if __name__ == '__main__':
    verify()
