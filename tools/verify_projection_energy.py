"""Check experiment 226 by solving all residuals and scoring scalar angular components."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_innovation import correlation_column
    from .verify_variable_write import rates, sequences, solve
    from .verify_panels import verify
else:
    from verify_innovation import correlation_column
    from verify_variable_write import rates, sequences, solve
    from verify_panels import verify

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1086000, 1094192)
TIMES = [64, 65, 66, 67, 68, 69, 70, 71, 95, 191]
MODELS = ('binary', 'five', 'alternate', 'weak', 'full')
GATES = [.5, .75, .9, .99, 1.]
FIELDS = 'T P A L B C length_T length_P length_B ordinary'.split()
PARTS = 'T P angle length length_T length_P cos_T cos_P'.split()


def components(y, q, truth):
    output = (q[..., None, :] @ y)[..., 0, :]
    norm = np.linalg.norm(output, axis=-1)
    cosine = (output*truth).sum(-1)/norm
    size = np.minimum(1., (q**2).sum(-1)/norm)
    return size, cosine


def loss(s, p):
    return 1.+s*s-2.*s*p


def path(keys, v, jitter, alignment, kernel, decay, gates, intervene):
    time = np.arange(192)
    residual = solve(kernel, gates, v)
    x = kernel @ residual
    norm = np.linalg.norm(x, axis=-1)
    r = (x*v).sum(-1)/np.where(norm > 0., norm, 1.)
    active = (alignment >= .665) | ((alignment >= .2) & (r[..., 64] < 0.))
    column = correlation_column(r.clip(-1., 1.), 63)[..., 0]
    column = np.where(active[..., None], column, time == 63)
    updates = solve(kernel, gates, column[..., None])
    target = v[:, :, 63]
    extra, measured = [], []
    for idx, t in enumerate(TIMES):
        key = keys[:, t]
        weights = keys.swapaxes(1, 2)*(decay[t]*(time < t))
        previous = (weights @ updates)[..., 0]
        base = weights @ residual
        delta = key[..., None]*(v[:, :, t]-x[:, :, t])[:, :, None, :]
        beta = gates[:, t]
        high = beta > .5
        point = (key*previous).sum(-1, keepdims=True)
        diff = (column[..., t, None]-point)*key
        q = previous+beta[:, None]*diff
        projected = previous-point*key
        ordinary = []
        intervention = []
        for mult in (1., 10.):
            noise = mult*jitter[:, :, idx]
            observed = base+beta[:, None, None]*delta+noise
            raw = np.linalg.norm((keys[:, 63, None, :] @ observed)[..., 0, :], axis=-1)
            s, u = components(observed, q, target)
            # Projection removes the current update before either norm is computed.
            l, w = components(base+noise, projected, target)
            size, cosine = np.where(high, l, s), np.where(high, w, u)
            scores = np.stack([loss(s, u), loss(l, w), loss(s, cosine), loss(size, u),
                               loss(size, cosine), loss(raw, cosine), s, l, size, raw], -1)
            ordinary.append(scores.mean(0))
            if intervene:
                policies = []
                for gate in GATES:
                    sl, co = components(base+noise+gate*delta, previous+gate*diff, target)
                    angle = (sl+l)*(w-co)
                    length = (sl-l)*(sl+l-co-w)
                    effects = np.stack([loss(sl, co), loss(l, w), angle, length, sl, l, co, w], -1)
                    policies.append(effects.mean(0))
                intervention.append(np.stack(policies, 1))
        measured.append(np.stack(ordinary, 1))
        if intervene:
            extra.append(np.stack(intervention, 1))
    return np.stack(measured, 2), np.stack(extra, 2) if intervene else None


def trial(seeds):
    k, v, noise, alignment = sequences(seeds)
    time = np.arange(192)
    decay = np.tril(.995**(time[:, None]-time))
    kernel = (k @ k.swapaxes(1, 2))*np.tril(decay, -1)
    data = [path(k, v, noise, alignment, kernel, decay, rates(seeds, i, 0), i == 1)
            for i in range(5)]
    return np.stack([x[0] for x in data], 1), data[1][1]


def summaries(regular, changed):
    primary, desc = {}, {}
    for i, model in enumerate(MODELS):
        for j, s in enumerate(('0.03', '0.30')):
            key = f'{model} sigma={s}'
            data = regular[:, i, j]
            for label, indices in [('dense', list(range(8))), ('sparse', [0, 7, 8, 9])]:
                prefix = key+' '+label
                x = data[:, indices]
                pairs = [(0, 1), (5, 4)] if i >= 3 else [(m, 4) for m in (5, 0, 1, 2, 3)]
                for h, k in pairs:
                    field = FIELDS[h]+'_minus_'+FIELDS[k]
                    primary[prefix+' '+field] = (x[..., h]-x[..., k]).mean(-1)
                for k, field in enumerate(FIELDS):
                    desc[prefix, field] = x[..., k].mean(1)
            for k, t in enumerate(TIMES):
                for m, name in enumerate(FIELDS):
                    desc[f'{key} lag={t-63}', name] = data[:, k, m]
    for j, s in enumerate(('0.03', '0.30')):
        for group, ids in [('first', [0]), ('middle', range(1, 7)), ('late', [7, 8, 9])]:
            for k, b in enumerate(GATES):
                prefix = f'intervene sigma={s} {group} b={b:.2f}'
                block = changed[:, j][:, ids, k, :]
                primary[prefix+' T_minus_P'] = (block[..., 0]-block[..., 1]).mean(1)
                for index, name in enumerate(PARTS):
                    val = block[..., index].mean(1)
                    desc[prefix, name] = val
                    if index in (2, 3):
                        primary[prefix+' '+name] = val
    return primary, desc


def collect():
    chunks = []
    for i in range(0, len(SEEDS), 32):
        chunks.append(trial(SEEDS[i:i+32]))
        if len(chunks) % 16 == 0:
            print(i+32, 'reference seeds', flush=True)
    return tuple(np.concatenate(parts) for parts in zip(*chunks, strict=True))


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    verify(folder/'projection_energy.csv', 226, SEEDS, *summaries(*collect()), tolerance=1e-10)
