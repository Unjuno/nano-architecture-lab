"""One-sided limit via a full history, projected raw query and constrained KKT solve."""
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
SEEDS = range(1252200, 1256296)
LAGS = (1, 8, 14, 20)


def rev(x):
    return x.swapaxes(-1, -2)


def omitted(mark, keys):
    q, r = np.linalg.qr(np.concatenate([mark, np.broadcast_to(rev(keys), (2, *rev(keys).shape))], -1),
                       mode='complete')
    if np.min(abs(np.diagonal(r, axis1=-2, axis2=-1))) < 1.e-12:
        raise ArithmeticError('dependent mark or subsequent columns')
    return q[..., (4+keys.shape[1]):]


def assess(h, past, u, q, m, even, all_keys, state, truth, noise, sigma):
    reg = np.eye(16)*sigma**2
    v = m+reg
    base = np.linalg.solve(v, u)
    active = base-all_keys @ (rev(all_keys) @ base)
    # The equation for C restricts its coefficients with an orthogonal
    # complement. It is not in general the orthogonal projection F.
    filtered = base-even @ (rev(even) @ base)
    z = np.zeros((*v.shape[:-2], even.shape[-1], even.shape[-1]))
    system = np.concatenate([np.concatenate([v, even], -1),
                             np.concatenate([rev(even), z], -1)], -2)
    rhs = np.zeros((*system.shape[:-1], 1))
    rhs[..., :16, :] = u
    limited = np.linalg.solve(system, rhs)[..., :16, :]
    soft = base-sigma**2*np.linalg.solve(v, base)
    exact = np.linalg.solve(v, q)
    old = np.broadcast_to(np.linalg.solve(past+reg, u), q.shape)
    weights = np.concatenate([base, active, limited, filtered, soft, exact, old], -1)
    raw = rev(state+sigma*noise) @ weights
    output = raw/np.maximum(1., np.linalg.norm(raw, axis=-2, keepdims=True))
    losses = np.sum((output-truth[..., None])**2, -2)
    # Accumulate expected errors by separate sums over signal and observation noise.
    deviations = rev(h) @ weights[..., 1:3]
    deviations[..., :4, :] -= truth[..., None]
    risk = np.sum(deviations**2, -2)+sigma**2*np.sum(weights[..., 1:3]**2, -2)
    return np.concatenate([losses, risk[..., :1]-risk[..., 1:]], -1).mean(0)


def evaluate(keys, values, noise, r, rate):
    gate = np.r_[np.full(63, .5), 1., np.tile([rate, .9], 10)]
    weights = full_history(keys, gate, np.full(84, .995), [63, *[63+l for l in LAGS]])
    mark = weights[0, :, :, :64] @ values[:, :, :64]
    corr = np.r_[np.full(64, .6), np.full(20, r)]
    gram = np.eye(84)
    for j in range(1, 84):
        gram[:j, j] = gram[j, :j] = np.cumprod(corr[j:0:-1])[::-1]
    directions = np.linalg.cholesky(gram[63:, 63:])
    truth = values[:, :, 63]
    items = []
    for i, lag in enumerate(LAGS):
        current = weights[i+1]
        future = current[..., 63:] @ directions
        inherited = current[..., :63] @ values[:, :, :63]+future[..., :1] @ truth[..., None, :]
        h = np.concatenate([inherited, np.broadcast_to(future[..., 1:], (*inherited.shape[:-1], 20))], -1)
        moment = h @ rev(h)
        q = inherited @ truth[..., None]
        prior = current @ gram @ rev(current)
        u = current @ gram[:, 63:64]
        even = omitted(mark, keys[:, 65:64+lag:2])
        all_keys = omitted(mark, keys[:, 64:64+lag])
        state = current @ values
        parts = [assess(h, prior, u, q, moment, even, all_keys, state, truth, noise[:, :, i], s)
                 for s in (.03, .3)]
        items.append(np.stack(parts, 1))
    return np.stack(items, 2)


def trial(seeds):
    t = np.arange(192)
    k = unit_chain(seeds, 0, 16, np.where(t > 63, .93, .98))[:, :84]
    noise = np.stack([[np.random.default_rng([s, 197, j, 4]).standard_normal((4, 16, 4))
                       for s in seeds] for j in (3, 4)])/2.
    rows = []
    for r in (-.6, .6):
        v = np.stack([unit_chain(seeds, j, 4, np.where(t > 63, r, .6))
                      for j in (1, 2)])[:, :, :84]
        rows.append(np.stack([evaluate(k, v, noise, r, a) for a in (0., 1.e-5, .01, .3)], 1))
    return np.stack(rows, 1)


def summaries(x):
    primary, desc = {}, {}
    names = ['U', 'N', 'C', 'F', 'W', 'X', 'O', 'raw_delta']
    for i, r in enumerate(('-0.6', '+0.6')):
        for j, s in enumerate(('0.03', '0.30')):
            tag = f'r={r} sigma={s}'
            panel = x[:, i, :, j]
            for k, label in enumerate(('zero', 'tiny', 'weak', 'regular')):
                values = panel[:, k]
                groups = [values[:, :2].mean(1), values[:, 2:].mean(1), *values.transpose(1, 0, 2)]
                for block, t in zip(groups, ['early', 'late', 1, 8, 14, 20], strict=True):
                    for col, field in enumerate(names):
                        desc[f'{tag} {label} lag={t}', field] = block[:, col]
            for offset, window in [(0, 'early'), (2, 'late')]:
                title = tag+' '+window
                table = panel[:, :, offset:offset+2]
                primary[title+' raw_jump'] = table[:, 0, :, -1].mean(1)
                for m, name in enumerate(('jump', 'tiny_minus_skip')):
                    primary[title+' '+name] = (table[:, m, :, 1]-table[:, 0, :, 2]).mean(1)
                for m in (1, 2, 4, 0):
                    primary[title+' tiny_minus_limit_'+names[m]] = (table[:, 1, :, m]-table[:, 0, :, m]).mean(1)
                for m, name in [(2, 'weak'), (3, 'regular')]:
                    for a, b in ((1, 2), (3, 2), (4, 2), (2, 5), (2, 6), (0, 2)):
                        primary[f'{title} {name} {names[a]}_minus_{names[b]}'] = (
                            table[:, m, :, a]-table[:, m, :, b]).mean(1)
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    data = []
    for i in range(0, len(SEEDS), 32):
        data.append(trial(SEEDS[i:i+32]))
        if len(data) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'support_limit.csv', 245, SEEDS, *summaries(np.concatenate(data)), tolerance=1.e-8)
