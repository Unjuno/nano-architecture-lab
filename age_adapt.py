"""Streaming estimate of inverse dimension from adjacent accepted keys."""
import csv
import sys

import numpy as np

from age_gate import LENGTHS, age_gate, prefixes


def estimates(keys, prior_pairs=4):
    """After the anchor, use only the preceding key, running sum and pair count."""
    total = np.full(len(keys), prior_pairs / 15.)
    for i in range(1, keys.shape[1]):
        if i > 1:
            total += np.einsum('bi,bi->b', keys[:, i], keys[:, i-1])**2
        yield i, np.clip((prior_pairs + i - 1) / total, 2., 15.)


def trial(dim, seed, batch=64):
    rng = np.random.default_rng([seed, dim])
    # Both ranks occupy the same 16-dimensional ambient space.
    basis, _ = np.linalg.qr(rng.normal(size=(batch, 16, dim+1)))
    coords = rng.normal(size=(batch, max(LENGTHS), dim))
    coords /= np.linalg.norm(coords, axis=-1, keepdims=True)
    keys = np.concatenate((basis[:, :, :1].transpose(0, 2, 1),
                           coords @ basis[:, :, 1:].transpose(0, 2, 1)), axis=1)
    stats = {}
    estimates_iter = estimates(keys)
    for length, power, signal in prefixes(keys):
        for i, estimate in estimates_iter:
            if i == length:
                break
        age = np.arange(length)[::-1]
        scores = [estimate.mean()]
        for d in (15, estimate[:, None], dim):
            gate = age_gate(age, d)
            risk = 1 + gate**2 * power[:, 1:] - 2 * gate * signal[:, 1:]
            scores.append(risk.mean())
        stats[length] = scores
    return stats


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'length', 'estimate', 'fixed', 'adaptive', 'matched',
                     'vs_fixed', 'vs_fixed_se', 'vs_matched', 'vs_matched_se'])
    for dim in (15, 10, 5):
        samples = [trial(dim, seed) for seed in range(28000, 28128)]
        for length in LENGTHS:
            data = np.array([s[length] for s in samples])
            stats = list(data.mean(0))
            for col in (1, 3):
                diff = data[:, 2] - data[:, col]
                stats.extend((diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff))))
            writer.writerow([dim, length, *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    run(sys.stdout)
