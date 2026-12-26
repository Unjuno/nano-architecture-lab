"""Position-wise expected error for unit writes in an isotropic subspace."""
import csv
import sys

import numpy as np

from attenuation import encode_selected


def prediction(dim, length, sigma=.03):
    """One independent unit key per write, same key at recall."""
    j = np.arange(1, length + 1)
    r = 1 - 1 / dim
    a = 1 - 2 / dim + 2 / (dim * (dim + 2))
    deficit = r**length - a**(length - j) * r**j
    return 2 - deficit - 2 * r**(length - j) + sigma**2


def simulate(dim, length, seed, batch=256, sigma=.03):
    rng = np.random.default_rng([seed, length, dim])
    keys = rng.normal(size=(batch, length, dim))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    residual = keys @ encode_selected(keys) - np.eye(length)
    return (residual**2).sum(-1).mean(0) + sigma**2


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'length', 'position', 'predicted', 'observed', 'se'])
    for dim in (15, 16):
        for length in (7, 15):
            theory = prediction(dim, length)
            measured = np.array([simulate(dim, length, seed) for seed in range(27300, 27428)])
            for pos in [*range(length), 'mean']:
                if pos == 'mean':
                    target, scores = theory.mean(), measured.mean(1)
                else:
                    target, scores = theory[pos], measured[:, pos]
                stats = target, scores.mean(), scores.std(ddof=1) / np.sqrt(len(scores))
                writer.writerow([dim, length, pos if pos == 'mean' else pos + 1,
                                 *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
