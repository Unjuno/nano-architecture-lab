"""Verify 213 using full-history coefficients, without a sequential route or a special key."""
from pathlib import Path

import numpy as np

if __package__:
    from .verify_route_trace import trial as dense
    from .verify_panels import verify as compare
else:
    from verify_route_trace import trial as dense
    from verify_panels import verify as compare

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(881500, 914268)
WRITES = ((.5, .5), (.5, 1.), (1., .5), (1., 1.))


def trial(seeds):
    data, _ = dense(seeds, writes=WRITES)
    f, r, t = [data[..., j] for j in (0, 1, 3)]
    special = t.copy()
    special[:, 2:, 0] = f[:, 2:, 0]
    return np.stack([f, r, t, special], axis=-1)


def summaries(data):
    contrasts, descriptive = {}, {}
    for i, (first, later) in enumerate(WRITES):
        name = f'b={first:.1f} c={later:.1f}'
        panel = data[:, i]
        f, r, t, j = np.moveaxis(panel, -1, 0)
        contrasts[name+' F_minus_T'] = (f-t).mean(1)
        contrasts[name+' R_minus_T'] = (r-t).mean(1)
        if i % 2 == 0:
            contrasts[f'b={first:.1f} first_F_minus_T'] = (f-t)[:, 0]
        contrasts[name+' late_F_minus_T'] = (f-t)[:, 1:].mean(1)
        if i >= 2:
            # J's first observation is F's. The other three are identical to T's.
            contrasts[name+' F_minus_J'] = (f-t)[:, 1:].sum(1)/4
            contrasts[name+' T_minus_J'] = (t-f)[:, 0]/4
            contrasts[name+' R_minus_J'] = (r-j).mean(1)
        for k, lag in enumerate(('all', 'late', 1, 8, 32, 128)):
            if k < 2:
                row = panel[:, k:].mean(1)
            else:
                row = panel[:, k-2]
            for col, label in enumerate('FRTJ'):
                descriptive[f'{name} lag={lag}', label] = row[:, col]
    late = (data[:, :, 1:, 0]-data[:, :, 1:, 2]).mean(-1)
    contrasts['late_first_write_effect'] = late @ np.array([-.5, -.5, .5, .5])
    contrasts['late_later_write_effect'] = late @ np.array([-.5, .5, -.5, .5])
    contrasts['late_interaction'] = late @ np.array([1., -1., -1., 1.])
    return contrasts, descriptive


def collect():
    return np.concatenate([trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)])


def verify(folder=ROOT, data=None):
    compare(folder / 'route_timing.csv', 213, SEEDS, *summaries(collect() if data is None else data))


if __name__ == '__main__':
    verify()
