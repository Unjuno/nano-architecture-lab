"""Check 243 by reconstructing S and projecting only the initial candidate."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_marked_gate import full_history
    from .verify_panels import verify
    from .verify_value_dimension import unit_chain
else:
    from verify_marked_gate import full_history
    from verify_panels import verify
    from verify_value_dimension import unit_chain

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1243800, 1247896)
LAGS = np.array([1, 8, 14, 20])


def transpose(a):
    return a.swapaxes(-2, -1)


def outputs(state, noise, sigma, moment, prior, u, null, exact, rank, target):
    v = moment+np.eye(16)*sigma**2
    raw = np.linalg.solve(v, u)
    keep = np.linalg.solve(v, u-null)
    soft = np.linalg.solve(v, moment @ raw)
    q = np.linalg.solve(v, exact)
    old = np.linalg.solve(prior+np.eye(16)*sigma**2, u)
    w = np.concatenate([raw, keep, soft, q, np.broadcast_to(old, q.shape)], axis=-1)
    y = transpose(state+noise*sigma) @ w
    length = np.sqrt(np.sum(y*y, axis=-2))
    unit = np.divide(y, length[..., None, :], out=np.zeros_like(y), where=length[..., None, :] > 0.)
    # Swap only the required columns after normalizing directions.
    predicted = unit[..., [0, 1, 1, 0, 2, 3, 4]]*np.minimum(length, 1.)[..., None, [0, 1, 0, 1, 2, 3, 4]]
    losses = np.sum((predicted-target[..., None])**2, axis=-2)
    cost = np.sum(null**2, axis=-2)/sigma**2
    return np.concatenate([losses, rank[..., None], cost], axis=-1).mean(0)


def evaluate(k, values, noise, rate, pair):
    count = len(k)
    beta = np.r_[np.full(63, .5), 1., np.tile(pair, 10)]
    mapping = full_history(k, beta, np.full(84, .995), [63, *(63+LAGS)])
    initial = mapping[0, :, :, :64] @ values[:, :, :64]
    u0 = mapping[0, :, :, :64] @ (.6**np.arange(63, -1, -1))[:, None]
    # The only data for the null term are S at the mark, u at the mark,
    # and the list of post-mark keys that were actually written.
    omitted = []
    ranks = []
    for lag in LAGS:
        keys = k[:, 64:64+lag][:, beta[64:64+lag] > 0.]
        dirs = np.broadcast_to(transpose(keys), (2, count, 16, keys.shape[1]))
        span = np.concatenate([initial, dirs], axis=-1)
        basis, diagonal = np.linalg.qr(span, mode='reduced')
        if np.min(abs(np.diagonal(diagonal, axis1=-2, axis2=-1))) < 1.e-12:
            raise ArithmeticError('unexpected rank deficiency')
        omitted.append((u0-basis @ (transpose(basis) @ u0))*.995**lag)
        ranks.append(basis.shape[-1])
    null = np.stack(omitted, 2)
    rank = np.broadcast_to(ranks, null.shape[:3])
    weights = mapping[1:].transpose(1, 0, 2, 3)
    gram = np.eye(84)
    corr = np.r_[np.full(64, .6), np.full(20, rate)]
    for t in range(1, 84):
        gram[:t, t] = gram[t, :t] = np.cumprod(corr[t:0:-1])[::-1]
    after = weights[..., 63:] @ np.linalg.cholesky(gram[63:, 63:])
    fixed = weights[..., :63] @ values[:, :, None, :63]+after[..., :1] @ values[:, :, None, 63:64]
    measured = fixed @ transpose(fixed)+after[..., 1:] @ transpose(after[..., 1:])
    prior = weights @ gram @ transpose(weights)
    mean = weights @ gram[:, 63:64]
    target = values[:, :, None, 63]
    cross = fixed @ target[..., None]
    state = weights @ values[:, :, None]
    return np.stack([outputs(state, noise, sigma, measured, prior, mean, null, cross, rank, target)
                     for sigma in (.03, .30)], 1)


def trial(seeds):
    time = np.arange(192)
    k = unit_chain(seeds, 0, 16, np.where((time >= 64) & (time < 124), .93, .98))[:, :84]
    noise = np.stack([[np.random.default_rng([s, 197, j, 4]).standard_normal((4, 16, 4))
                       for s in seeds] for j in (3, 4)])/2.
    result = []
    for r in (-.6, .6):
        values = np.stack([unit_chain(seeds, j, 4, np.where(time >= 64, r, .6))
                           for j in (1, 2)])[:, :, :84]
        result.append(np.stack([evaluate(k, values, noise, r, pair)
                                for pair in ((0., .9), (.01, .89), (.3, .6), (.6, .3))], 1))
    return np.stack(result, 1)


def summaries(data):
    fields = 'U N A B W X O rank null_cost'.split()
    tests = ((0, 1), (0, 2), (2, 1), (0, 3), (3, 1), (1, 4), (4, 5), (0, 4), (4, 6))
    primary, desc = {}, {}
    for i, corr in enumerate(('-0.6', '+0.6')):
        for h, s in enumerate(('0.03', '0.30')):
            tag = f'r={corr} sigma={s}'
            grid = data[:, i, :, h]
            for j, mode in enumerate('ZELR'):
                part = grid[:, j]
                label = tag+' '+mode
                windows = np.stack([part[:, :2].mean(1), part[:, 2:].mean(1)], 1)
                blocks = np.concatenate([windows, part], 1)
                for t, lag in enumerate(('early', 'late', *LAGS)):
                    for m, name in enumerate(fields):
                        desc[label+f' lag={lag}', name] = blocks[:, t, m]
                for a, b in tests:
                    primary[f'{label} {fields[a]}_minus_{fields[b]}'] = (part[:, :2, a]-part[:, :2, b]).mean(1)
            shift = grid[:, 1]-grid[:, 0]
            for time, start in [('early', 0), ('late', 2)]:
                change = shift[:, start:start+2].mean(1)
                for m in (0, 1, 4):
                    primary[f'{tag} {time} {fields[m]}_E_minus_Z'] = change[:, m]
                primary[f'{tag} {time} N_minus_W_change'] = change[:, 1]-change[:, 4]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    chunks = []
    for i in range(0, len(TEST), 32):
        chunks.append(trial(TEST[i:i+32]))
        if len(chunks) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'null_routes.csv', 243, TEST, *summaries(np.concatenate(chunks)), tolerance=1.e-8)
