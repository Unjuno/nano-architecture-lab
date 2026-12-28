"""Controlled, batched single-head Gated DeltaNet interventions."""
from itertools import product
import csv
import sys

import numpy as np


def write_with_prediction(state, key, value, *, alpha=1., beta=1.):
    """Return the updated state and the pre-write prediction used in its delta."""
    prior = alpha * state
    prediction = np.einsum('bi,bij->bj', key, prior)
    error = value - prediction
    updated = prior + beta * key[:, :, None] * error[:, None, :]
    return updated, prediction


def step(state, key, value, query, *, alpha=1., beta=1., gate=1.):
    """State [batch, key_dim, value_dim]. Scalar controls, post-update read."""
    updated, _ = write_with_prediction(state, key, value, alpha=alpha, beta=beta)
    return updated, gate * np.einsum('bi,bij->bj', query, updated)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sample(seed, rho, batch=512, dim=16):
    rng = np.random.default_rng(seed)
    a = unit(rng.normal(size=(batch, dim)))
    c = rng.normal(size=a.shape)
    c = unit(c - (a * c).sum(1, keepdims=True) * a)
    b = rho * a + np.sqrt(1 - rho**2) * c
    u, v, junk, noise = [unit(rng.normal(size=a.shape)) for _ in range(4)]
    return a, b, u, v, junk, noise


def trial(data, keep, reject, hide, dual, sigma=0., assumed_sigma=0.):
    a, b, u, v, junk, noise = data
    state = np.zeros((len(a), a.shape[1], u.shape[1]))
    state, _ = step(state, a, u, a)
    state, _ = step(state, b, v, b, alpha=float(keep))
    state, _ = step(state, a, junk, a, beta=float(not reject))
    state, hidden = step(state, b, junk, b, beta=0., gate=float(not hide))
    # Perturb the stored matrix along the unit direction of the A residual.
    r = (a * b).sum(1, keepdims=True)
    residual = a - r * b
    state = state + sigma * unit(residual)[:, :, None] * noise[:, None, :]
    query = residual / (1 - r**2 + assumed_sigma**2) if dual else a
    state, first = step(state, a, junk, query, beta=0.)
    _, second = step(state, b, junk, b, beta=0.)
    return np.stack([np.sum(x**2, axis=1)
                     for x in (first - u, second - v, hidden)], axis=1)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'sigma', 'keep', 'reject', 'hide', 'dual',
                     'A_error', 'B_error', 'leakage', 'A_seed_sd'])
    for rho in (0., .5, .9, .99, .9999):
        samples = [sample(seed, rho) for seed in range(8)]
        for flags in product((0, 1), repeat=4):
            for sigma in (0., .03):
                metrics = np.array([trial(x, *flags, sigma).mean(0) for x in samples])
                writer.writerow([rho, sigma, *flags, *[f'{x:.9g}' for x in
                                 (*metrics.mean(0), metrics[:, 0].std(ddof=1))]])


if __name__ == '__main__':
    run(sys.stdout)
