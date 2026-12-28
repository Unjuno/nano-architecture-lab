"""Experiment 229 from a dynamic history kernel, conditional signs, scalar products and norms."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_innovation import correlation_column
    from .verify_panels import verify
    from .verify_variable_write import sequences, solve
else:
    from verify_innovation import correlation_column
    from verify_panels import verify
    from verify_variable_write import sequences, solve

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1106900, 1115092)
TIMES = [64, 65, 66, 67, 68, 69, 70, 71, 95, 191]
NAMES = 'B T P C weak mid switch strong'.split()
LAWS = 'below above coin'.split()
DIFFS = 'below_minus_above current past below_minus_coin above_minus_coin'.split()
WINDOWS = {'first': [0], 'middle': list(range(1, 7)), 'late': [7, 8, 9],
           'dense': list(range(8)), 'sparse': [0, 7, 8, 9]}


def dot(a, b):
    return (a*b).sum(-1)


def residuals(values, kernel, coin, high, law):
    """Resolve the triangular dependence in time, recomputing actual value correlations."""
    n = len(values)
    residual = np.empty_like(values)
    beta = np.full((n, 192), .5)
    beta[:, 63] = 1.
    lower = np.zeros((n, 192), bool)
    for i in range(192):
        x = (kernel[:, i:i+1, :i] @ residual[:, :i])[:, 0]
        v = values[:, i]
        if i >= 64:
            previous = values[:, i-1]
            r = dot(previous, v)
            innovation = v-r[:, None]*previous
            current = dot(x, innovation)
            lower[:, i] = np.where(current == 0., coin[:, i-64], current < 0.)
            if law == 'coin':
                strong = coin[:, i-64]
            else:
                strong = lower[:, i] ^ (law == 'above')
            beta[:, i] = np.where(strong, high, .5)
        residual[:, i] = beta[:, i, None]*(v-x)
    return residual, beta, lower


def loss(observed, direction, h, length=None):
    out = (direction[:, None] @ observed)[:, 0]
    power = np.linalg.norm(out, axis=-1)
    cosine = dot(out, h)/power
    if length is None:
        length = np.minimum(1., dot(direction, direction)/power)
    return 1.+length**2-2*length*cosine


def path(keys, values, noise, alignment, coin, kernel, decay, high, law):
    residual, gates, lower = residuals(values, kernel, coin, high, law)
    x = kernel @ residual
    mag = np.linalg.norm(x, axis=-1)
    corr = dot(values, x)/np.where(mag == 0., 1., mag)
    active = (alignment >= .665) | ((alignment >= .2) & (corr[:, 64] < 0.))
    col = correlation_column(np.clip(corr, -1., 1.), 63)[..., 0]
    col = np.where(active[:, None], col, np.arange(192) == 63)
    updates = solve(kernel, gates, col[None, ..., None])[0]
    predicted = (kernel @ updates)[..., 0]
    strong = gates[:, 64:] > .5
    repeats = strong[:, 1:] == strong[:, :-1]
    stats = np.stack([strong.mean(1), repeats.mean(1)], axis=1)
    result = []
    actual = values[:, 63]
    for i, t in enumerate(TIMES):
        prior = keys[:, :t].swapaxes(1, 2)*decay[t, :t]
        base = prior @ residual[:, :t]
        old = (prior @ updates[:, :t])[..., 0]
        k = keys[:, t]
        changed = k[..., None]*(values[:, t]-x[:, t])[:, None]
        change_q = k*(col[:, t]-predicted[:, t])[:, None]
        projected = old-k*dot(old, k)[:, None]
        is_high = strong[:, t-64]
        statuses = []
        for factor in (1., 10.):
            y = base+factor*noise[:, i]
            w = loss(y+.5*changed, old+.5*change_q, actual)
            s = loss(y+high*changed, old+high*change_q, actual)
            p = loss(y, projected, actual)
            below = np.where(lower[:, t], p, w)
            above = np.where(lower[:, t], w, p)
            invariant = np.where(is_high[:, None], projected, old+.5*change_q)
            observed = y+gates[:, t, None, None]*changed
            norm = np.linalg.norm((keys[:, 63, None] @ observed)[:, 0], axis=-1)
            ordinary = loss(observed, invariant, actual, norm)
            statuses.append(np.column_stack([np.where(is_high, p, w), np.where(is_high, s, w),
                                             p, ordinary, w, .5*(below+above), below-above, is_high]))
        result.append(np.stack(statuses, axis=1))
    return np.stack(result, 2), stats


def trial(seeds):
    n = len(seeds)
    keys, values, noise, a = sequences(seeds)
    time = np.arange(192)
    delay = time[:, None]-time
    decay = np.where(delay > 0, .995**delay, 0.)
    kernel = decay*(keys @ keys.swapaxes(1, 2))
    coin = np.array([[np.random.default_rng([s, 229, i]).choice([False, True], 128) for s in seeds]
                     for i in (1, 2)])
    args = (np.tile(keys, (2, 1, 1)), values.reshape(2*n, 192, 16),
            noise.reshape(2*n, 10, 16, 16), np.tile(a, 2), coin.reshape(2*n, 128),
            np.tile(kernel, (2, 1, 1)), decay)
    panels, stats = [], []
    for high in (.75, 1.):
        observations, flags = zip(*(path(*args, high, law) for law in LAWS), strict=True)
        panels.append(np.stack(observations, 1).reshape(2, n, 3, 2, 10, 8).mean(0))
        stats.append(np.stack(flags, 1).reshape(2, n, 3, 2).mean(0))
    return np.stack(panels, 1), np.stack(stats, 1)


def summaries(data, stats):
    primary, desc = {}, {}
    for i, h in enumerate(('0.75', '1.00')):
        for j, law in enumerate(LAWS):
            key = f'high={h} {law}'
            for index, metric in enumerate(('fraction', 'repeat')):
                v = stats[:, i, j, index]
                desc[key, metric] = v
                if (i, j) != (1, 2):
                    primary[key+' '+metric+'_minus_half'] = v-.5
        for j, sigma in enumerate(('0.03', '0.30')):
            for window, indices in WINDOWS.items():
                block = np.take(data[:, i, :, j], indices, axis=2).mean(2)
                tag = f'high={h} sigma={sigma} {window}'
                main = window in ('dense', 'sparse')
                for m, law in enumerate(LAWS):
                    columns = block[:, m].T
                    for k, values in zip(NAMES, columns, strict=True):
                        desc[tag+' '+law, k] = values
                    if main:
                        for index in range(1, 4):
                            primary[f'{tag} {law} {NAMES[index]}_minus_B'] = columns[index]-columns[0]
                left, right, coin = block[:, :, 0].T
                # Subtract the historical difference from the total as an independent
                # check on the two current interventions used in the primary calculation.
                past = block[:, 0, 5]-block[:, 1, 5]
                values = [left-right, left-right-past, past, left-coin, right-coin]
                for index, name in enumerate(DIFFS):
                    desc[tag, name] = values[index]
                    if window == 'first':
                        if (i, index) == (0, 0):
                            primary[f'sigma={sigma} first below_minus_above'] = values[index]
                    elif main or index < 3:
                        primary[tag+' '+name] = values[index]
                if i and main:
                    for m, law in enumerate(LAWS):
                        both = np.take(data[:, :, m, j, :, 0], indices, axis=2)
                        primary[f'sigma={sigma} {window} {law} full_minus_partial'] = (
                            both[:, 1]-both[:, 0]).mean(1)
    return primary, desc


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(SEEDS), 32):
        batches.append(trial(SEEDS[i:i+32]))
        if len(batches) % 16 == 0:
            print(i+32, 'reference seeds', flush=True)
    arrays = [np.concatenate(batch) for batch in zip(*batches, strict=True)]
    verify(directory/'conditional_write.csv', 229, SEEDS, *summaries(*arrays), tolerance=1.e-10)
