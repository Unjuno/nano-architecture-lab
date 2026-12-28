"""Use dense pre-mark, marked and post-mark coefficient blocks to check experiment 218."""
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
SEEDS = range(952600, 968984)
RATES = (.50, .75, .90, .99, 1.)


def trial(seeds):
    n = len(seeds)
    time = np.arange(72)
    choice = np.stack([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
    key = np.tile(np.where(time > 63, .93, .98)[:, None, None], (1, n, 1))
    value = np.tile(np.where(time > 63, -.6, .6)[:, None, None], (1, n, 1))
    key[64, :, 0] = choice[:, 0]
    value[64, :, 0] = choice[:, 1]*1.6-.8

    def raw(i, shape):
        return np.stack([np.random.default_rng([s, 197, i]).normal(size=shape) for s in seeds])

    keys = directions(raw(0, (72, 16)), key)
    values = np.stack([directions(raw(i, (72, 16)), value) for i in (1, 2)])
    noise = np.empty((2, n, 8, 16, 16))
    for j in range(2):
        noise[j, :, 0::7] = raw(j+3, (2, 16, 16))
        noise[j, :, 1:7] = raw(j+5, (6, 16, 16))
    target = values[:, :, 63]
    first, later = [], []
    for b, c in [*((x, .5) for x in RATES), (1., 1.)]:
        alpha = np.full(72, .995)
        beta = np.where(time < 63, .5, np.where(time == 63, 1., c))
        beta[64] = b
        predicted = forecasts(keys, values, alpha, beta)
        scale = np.linalg.norm(predicted, axis=-1)
        proxy = (predicted*values).sum(-1)/np.where(scale > 0., scale, 1.)
        proxy = np.clip(proxy, -1., 1.)
        column = correlation_column(proxy, 63)
        active = np.where(choice[:, 0] < .2, False, np.where(choice[:, 0] < .665,
                                                               proxy[:, :, 64] < 0., True))
        end = 72 if b == 1. else 65
        follow = []
        for lag, w in enumerate(full_history(keys, beta, alpha, list(range(64, end)))):
            state = w @ values+(.03/4)*noise[:, :, lag]
            ordinary = keys[:, None, 63] @ state
            magnitude = np.linalg.norm(ordinary[..., 0, :], axis=-1)
            f = np.broadcast_to(w[..., 63], (2, n, 16))
            t = np.where(active[..., None], (w @ column)[..., 0], f)

            def error(direction, unit=False):
                out = (direction[..., None, :] @ state)[..., 0, :]
                norm = np.linalg.norm(out, axis=-1)
                if np.any(norm == 0.):
                    raise ArithmeticError('unexpected zero proposal')
                factor = (1. if unit else magnitude)/norm
                return np.linalg.norm(factor[..., None]*out-target, axis=-1)**2

            if lag == 0:
                pre = (w[..., :63] @ column[..., :63, :])[..., 0]
                latest = (w[..., 64:] @ column[..., 64:, :])[..., 0]
                old = np.where(active[..., None], f+pre, f)
                new = np.where(active[..., None], f+latest, f)
                rows = [error(v) for v in (f, old, new, t)]
                rows.extend((error(f, True), error(t, True), np.zeros_like(magnitude), active))
                table = np.stack(rows, -1).mean(0)
                if c == .5:
                    first.append(table)
                else:
                    np.testing.assert_allclose(first[-1], table, rtol=0., atol=1.e-13)
            else:
                follow.append(np.stack((error(f), error(t)), -1).mean(0))
        if b == 1.:
            later.append(np.stack(follow, 1))
    return np.stack(first, 1), np.stack(later, 1)


def summaries(first, rest):
    primary, desc = {}, {}
    for i, b in enumerate(RATES):
        name = f'b={b:.2f}'
        f, h, n, t, uf, ut, absent, active = first[:, i].T
        old = (f+n-h-t)/2
        new = (f+h-n-t)/2
        effects = [f-t, uf-ut, old, new, old-new, h+n-f-t]
        labels = ('F_minus_T', 'unit_F_minus_T', 'prior', 'latest', 'prior_minus_latest', 'interaction')
        for field, x in zip(labels, effects, strict=True):
            primary[name+' '+field] = x
        fields = ('F', 'H', 'N', 'T', 'unit_F', 'unit_T', 'absent', 'selected')
        for k, x in zip(fields, (f, h, n, t, uf, ut, absent, active), strict=True):
            desc[name+' lag=1', k] = x
    for j, rate in enumerate((.5, 1.)):
        name = f'b=1.00 c={rate:.1f}'
        f = np.column_stack([first[:, -1, 0], rest[:, j, :, 0]])
        t = np.column_stack([first[:, -1, 3], rest[:, j, :, 1]])
        rules = [np.where(np.arange(8) < end, f, t).mean(1) for end in range(9)]
        for i in range(1, 8):
            primary[f'{name} lag={i+1} F_minus_T'] = f[:, i]-t[:, i]
        for i in range(2, 9):
            primary[f'{name} J{i}_minus_J1'] = rules[i]-rules[1]
        for i in range(8):
            desc[f'{name} lag={i+1}', 'F'] = f[:, i]
            desc[f'{name} lag={i+1}', 'T'] = t[:, i]
        for i, rule in enumerate(rules):
            desc[name+' average', f'J{i}'] = rule
    return primary, desc


def collect():
    blocks = [trial(SEEDS[i:i+64]) for i in range(0, len(SEEDS), 64)]
    return tuple(np.concatenate(a) for a in zip(*blocks, strict=True))


def verify(folder=ROOT, data=None):
    compare(folder / 'first_components.csv', 218, SEEDS,
            *summaries(*(collect() if data is None else data)))


if __name__ == '__main__':
    verify()
