"""First-value recall after sequential writes with controlled key overlap."""
import csv
import sys

import numpy as np

from lab import step

DIM = 16


def geometry(count, rho):
    """Rows are unit keys with common off-diagonal inner product rho."""
    gram = (1 - rho) * np.eye(count) + rho
    return np.linalg.cholesky(gram) @ np.eye(count, DIM)


def encode(keys, values, rates):
    batch, _, width = values.shape
    state = np.zeros((batch, keys.shape[1], width))
    for i, rate in enumerate(rates):
        key = np.broadcast_to(keys[i], (batch, keys.shape[1]))
        state, _ = step(state, key, values[:, i], key, beta=rate)
    return state


def dual(keys):
    """Minimum norm query with response 1 to the first key, 0 to others."""
    return np.linalg.lstsq(keys, np.eye(len(keys))[0], rcond=None)[0]


def transfer(keys, rates):
    # Write increments D satisfy D_i = beta_i (v_i - sum_j<i G_ij D_j).
    beta = np.diag(rates)
    system = np.eye(len(keys)) + beta @ np.tril(keys @ keys.T, -1)
    return keys.T @ np.linalg.solve(system, beta)


def optimal(matrix, sigma):
    target = np.eye(matrix.shape[1])[0]
    # Solve the augmented least squares problem even for skipped writes.
    design = np.vstack((matrix.T, sigma * np.eye(len(matrix))))
    return np.linalg.lstsq(design, np.r_[target, np.zeros(len(matrix))],
                           rcond=None)[0]


def queries(keys, matrix, sigma):
    blind = transfer(keys, np.ones(len(keys)))
    full = dual(keys)
    # Best scalar shrinkage of the exact full query (experiment 02).
    shrink = full / (1 + sigma**2 * (full @ full))
    return {'raw': keys[0], 'last': dual(keys[[0, -1]]),
            'all': full, 'shrink': shrink, 'blind': optimal(blind, sigma),
            'adaptive': optimal(matrix, sigma)}


def draws(seed, count, batch=256):
    rng = np.random.default_rng([seed, count])
    values = rng.normal(size=(batch, count, DIM))
    values /= np.linalg.norm(values, axis=-1, keepdims=True)
    noise = rng.normal(size=(batch, DIM, DIM)) / np.sqrt(DIM)
    return values, noise


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['count', 'rho', 'middle_beta', 'sigma', 'query', 'error',
                     'prediction', 'norm_sq', 'change_vs_last', 'paired_seed_se',
                     'change_vs_blind', 'blind_paired_se'])
    for count in (2, 3, 8, 16):
        samples = [draws(seed, count) for seed in range(24, 36)]
        for rho in (0., .9, .9999):
            keys = geometry(count, rho)
            for beta in ((1.,) if count == 2 else (0., .5, 1.)):
                rates = [1.] + [beta] * (count - 2) + [1.]
                matrix = transfer(keys, rates)
                states = [encode(keys, values, rates) for values, _ in samples]
                for sigma in (0., .03):
                    methods = queries(keys, matrix, sigma)
                    q = np.stack(list(methods.values()))
                    errors = []
                    for state, (values, noise) in zip(states, samples):
                        delta = q @ (state + sigma * noise) - values[:, :1]
                        errors.append((delta**2).sum(-1).mean(0))
                    errors = np.array(errors)
                    baseline = errors[:, list(methods).index('last')]
                    blind = errors[:, list(methods).index('blind')]
                    for name, query, scores in zip(methods, q, errors.T):
                        change = scores - baseline
                        residual = query @ matrix - np.eye(count)[0]
                        norm_sq = query @ query
                        prediction = residual @ residual + sigma**2 * norm_sq
                        stats = (scores.mean(), prediction, norm_sq, change.mean(),
                                 change.std(ddof=1) / np.sqrt(len(change)),
                                 (scores - blind).mean(),
                                 (scores - blind).std(ddof=1) / np.sqrt(len(scores)))
                        writer.writerow([count, rho, beta, sigma, name,
                                         *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
