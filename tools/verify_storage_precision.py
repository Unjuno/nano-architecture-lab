"""Experiment 238 via dense ridge solves, QR decoding, and rounded state arithmetic."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .verify_panels import verify
    from .verify_row_transport import cap, decode, inputs, length2, project, times, transpose
else:
    from verify_panels import verify
    from verify_row_transport import cap, decode, inputs, length2, project, times, transpose

ROOT = Path(__file__).resolve().parents[1]
TEST = range(1161300, 1165396)
WIDTHS = (15, 16, 17)


def half(x):
    return np.asarray(x, dtype='e').astype('d')


def queries(state, targets, penalty):
    gram = state @ transpose(state)+penalty[..., None]*np.eye(16)
    return np.linalg.solve(gram, (state @ targets[..., None]))[..., 0]


def observed(y, code, sigma, queries):
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    weights = times(transpose(u), code)
    naive = cap(times(transpose(vt), weights*s/(s*s+sigma*sigma)))
    dual = cap(times(transpose(y), queries))
    return np.concatenate([naive[None], dual], 0)


def apply(keys, values, noise, rate, reduced):
    n, p = len(keys), values.shape[-1]
    state = np.zeros((2, n, 16, p))
    sigma = np.array([.03, .30])[:, None, None, None]
    truth = values[:, :, 63]
    records = []
    for t in range(192):
        key = keys[:, t]
        v = values[:, :, t]
        gate = .5 if t < 63 else 1. if t == 63 else rate
        state *= .995
        prediction = (key[:, None] @ state)[..., 0, :]
        state += key[..., None]*(gate*(v-prediction))[..., None, :]
        if reduced:
            state = half(state)
        if t < 63:
            continue
        if t == 63:
            base = ongoing = cap(times(transpose(state), key))
            estimate = np.broadcast_to(base, (2 if reduced else 1, 2, 2, n, p))
            ever = np.zeros((2, 2, n), bool)
        original = queries(state, base, sigma**2)
        noisy = half(queries(state, estimate, sigma**2))
        q = times(state, ongoing)
        if reduced:
            q = half(q)
        if t in (64, 71, 95, 191):
            y = state+sigma[..., None]*noise[:, :, len(records)]
            codes = (np.stack([original, *noisy]) if reduced else
                     np.stack([original, half(original), noisy[0]]))
            outputs = observed(y, q, sigma, codes)
            parts = [length2(outputs-truth), length2(estimate-base)]
            if reduced:
                parts.append(ever[None])
            scores = np.concatenate(parts).mean(2)
            records.append(scores.transpose(2, 1, 0))
        if t == 191:
            break
        base = cap(project(state, base))
        ongoing = cap(decode(state, q[..., None])[..., 0])
        # Decode q + sigma^2 x directly, with a separate QR least squares solve.
        decoded = cap(times(transpose(state), noisy[0])+
                      sigma**2*decode(state, noisy[0, ..., None])[..., 0])
        if reduced:
            # Compute the same cap as a floor on the denominator of S^+.
            u, s, vt = np.linalg.svd(state, full_matrices=False)
            floor = sigma/np.sqrt(2048.)
            ever |= s[..., -1] < floor[..., 0]
            clipped = times(transpose(vt), times(transpose(u), noisy[1])/np.maximum(s, floor))
            second = cap(times(transpose(state), noisy[1])+sigma**2*clipped)
            estimate = np.stack([decoded, second])
        else:
            estimate = decoded[None]
    return np.stack(records, 2)


def trial(seeds, widths=WIDTHS):
    result = []
    for p in widths:
        k, v, noise = inputs(seeds, p)
        variants = []
        for rate in (.5, 1.):
            left = apply(k, v, noise, rate, False)
            right = apply(k, v, noise, rate, True)
            variants.append(np.concatenate([left, right], -1)[..., [0, 1, 2, 3, 5, 6, 7, 8,
                                                                      4, 9, 10, 11]])
        result.append(np.stack(variants, 1))
    return np.stack(result, 1)


def summaries(data):
    fields = 'N K J X D S B C dX dB dC limited'.split()
    pairs = [(0, 1), (4, 6), (4, 7), (3, 1), (5, 1), (6, 1), (3, 2), (6, 7), (9, 10)]
    primary, desc = {}, {}
    for i, p in enumerate(WIDTHS):
        for j, b in enumerate(['0.5', '1.0']):
            for h, s in enumerate(['0.03', '0.30']):
                tag = f'p={p} beta={b} sigma={s}'
                grid = data[:, i, j, h]
                average = grid.mean(1)
                for left, right in pairs:
                    primary[f'{tag} {fields[left]}_minus_{fields[right]}'] = (
                        grid[..., left]-grid[..., right]).mean(1)
                primary[tag+' interaction'] = ((average[:, 6]-average[:, 5])-
                                               (average[:, 3]-average[:, 1]))
                for t, lag in enumerate(['all', 1, 8, 32, 128]):
                    for k, name in enumerate(fields):
                        desc[f'{tag} lag={lag}', name] = grid[:, t-1, k] if t else average[:, k]
    return primary, desc


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'reference seeds', flush=True)
    verify(folder/'storage_precision.csv', 238, TEST, *summaries(np.concatenate(batches)),
           tolerance=1.e-6)
