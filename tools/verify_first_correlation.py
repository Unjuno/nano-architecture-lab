"""Verify 221 with dense history coefficients and the supplied generative cosine."""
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
SEEDS = range(1035600, 1051984)
RATES = (.5, .75, .90, .99, 1.)
KEYS = ('F H T X P blank_H blank_X unit_F unit_H unit_T unit_X unit_P unit_blank_H '
        'unit_blank_X selected proxy_error').split()


def trial(seeds):
    n = len(seeds)
    param = np.stack([np.random.default_rng([s, 210, 0]).random(2) for s in seeds])
    a, true = param[:, 0], param[:, 1]*1.6-.8
    left, right = [np.full((65, n, 1), base) for base in (.98, .6)]
    left[-1, :, 0], right[-1, :, 0] = a, true

    def raw(i, shape):
        return np.stack([np.random.default_rng([s, 197, i]).standard_normal(shape) for s in seeds])

    k = directions(raw(0, (65, 16)), left)
    v = np.stack([directions(raw(i, (65, 16)), right) for i in (1, 2)])
    noise = np.stack([raw(i, (16, 16)) for i in (3, 4)])/4.
    alpha = np.full(65, .995)
    beta = np.where(np.arange(65) < 63, .5, 1.)
    x = forecasts(k, v, alpha, beta)
    norm = np.linalg.norm(x, axis=-1)
    proxy = np.clip((x*v).sum(-1)/np.where(norm == 0., 1., norm), -1., 1.)
    chosen = np.where(a < .2, False, np.where(a >= .665, True, proxy[..., 64] < 0.))
    weights = correlation_column(proxy, 63)[..., 0]
    weights = np.where(chosen[..., None], weights, np.arange(65) == 63)
    key = k[:, 63:64]
    target = v[:, :, 63]
    all_full = full_history(k, beta, alpha, [64])[0]
    p = (weights[:, :, None, :64] @ all_full.swapaxes(1, 2)[:, :64])[..., 0, :]

    def scores(y, queries):
        # Loss uses unit target plus squared length minus twice their inner product.
        out = queries @ y
        component = (out*target[..., None, :]).sum(-1)/np.linalg.norm(out, axis=-1)
        magnitude = np.linalg.norm(key @ y, axis=-1)
        return 1.+magnitude*(magnitude-2.*component), 2.*(1.-component)

    panels = []
    for rate in RATES:
        beta[64] = rate
        w = full_history(k, beta, alpha, [64])[0].swapaxes(1, 2)
        f = np.broadcast_to(w[:, 63], p.shape)
        h = (weights[:, :, None, :64] @ w[:, :64])[..., 0, :]
        t = (weights[:, :, None, :] @ w)[..., 0, :]
        contribution = (chosen*true)[..., None]*w[:, 64]
        full = np.stack([f, h, t, h+contribution, p], -2)
        blank = np.stack([f, f+contribution], -2)
        panel = []
        for sigma in (0., .03):
            old = scores(w.swapaxes(1, 2) @ v + sigma*noise, full)
            empty = scores(w[:, 63:].swapaxes(1, 2) @ v[:, :, 63:] + sigma*noise, blank)
            proxy_error = (proxy[..., 64]-true)**2
            row = np.concatenate([old[0], empty[0], old[1], empty[1],
                                  chosen[..., None], proxy_error[..., None]], -1)
            panel.append(row.mean(0))
        panels.append(np.stack(panel, 1))
    return np.stack(panels, 2)


def summaries(data):
    primary, desc = {}, {}
    for i, sigma in enumerate(('0.00', '0.03')):
        for j, b in enumerate(('0.50', '0.75', '0.90', '0.99', '1.00')):
            name = f'sigma={sigma} b={b}'
            block = data[:, i, j]
            for left, right, key in [(1, 2, 'H_minus_T'), (1, 3, 'H_minus_X'), (2, 3, 'T_minus_X'),
                                     (5, 6, 'blank_H_minus_X')]:
                primary[name+' '+key] = block[:, left]-block[:, right]
            primary[name+' history'] = (block[:, 1]-block[:, 5])-(block[:, 3]-block[:, 6])
            if j != 4:
                primary[name+' H_minus_P'] = block[:, 1]-block[:, 4]
                primary[name+' T_minus_P'] = block[:, 2]-block[:, 4]
            for k, field in enumerate(KEYS):
                desc[name, field] = block[:, k]
    return primary, desc


def collect():
    return np.concatenate([trial(SEEDS[i:i+128]) for i in range(0, len(SEEDS), 128)])


def verify(folder=ROOT, data=None):
    compare(folder / 'first_correlation.csv', 221, SEEDS,
            *summaries(collect() if data is None else data), tolerance=1.e-10)


if __name__ == '__main__':
    verify()
