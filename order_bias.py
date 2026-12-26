"""Paired partial-order sweep for first-key recall with a fixed write budget."""
import argparse
import csv
import sys

import numpy as np

from online import percentile
from sequence import DIM


def sample(count, seeds):
    keys, priorities = [], []
    for seed in seeds:
        rng = np.random.default_rng([seed, count])
        keys.append(rng.normal(size=(count, DIM)))
        priorities.append(rng.permutation(count - 1))
    keys = np.array(keys)
    keys /= np.linalg.norm(keys, axis=2, keepdims=True)
    scores = percentile(np.einsum('btd,bd->bt', keys[:, 1:], keys[:, 0]))
    return keys, scores, np.array(priorities)


def reorder(scores, priorities, size, high_first):
    """Sort only the chosen positions. Larger sizes include all earlier positions."""
    rows = np.arange(len(scores))[:, None]
    positions = np.sort(priorities[:, :size], axis=1)
    ranking = np.argsort(scores[rows, positions], axis=1)
    if high_first:
        ranking = ranking[:, ::-1]
    indices = np.broadcast_to(np.arange(scores.shape[1]), scores.shape).copy()
    indices[rows, positions] = positions[rows, ranking]
    return indices


def choose(scores, budget, fixed_weight):
    """Batched causal decisions. Weight 0 is dynamic, 1 is fixed."""
    batch, slots = scores.shape
    left = np.full(batch, budget - 1)
    fixed = (budget - 1) / slots
    writes = np.empty(scores.shape, dtype=bool)
    for i in range(slots):
        threshold = fixed_weight * fixed + (1 - fixed_weight) * (left / (slots - i))
        writes[:, i] = (left > 0) & ((left == slots - i) | (scores[:, i] < threshold))
        left -= writes[:, i]
    return writes


def first_error(first, accepted, sigma=.03):
    """Propagate the query backwards through accepted writes after the first."""
    q = first.copy()
    error = np.full(len(q), sigma**2)
    for key in accepted.transpose(1, 0, 2)[::-1]:
        coefficient = np.einsum('bd,bd->b', q, key)
        error += coefficient**2
        q -= coefficient[:, None] * key
    return error + (np.einsum('bd,bd->b', q, first) - 1)**2


def sweep(count, seeds):
    keys, scores, priorities = sample(count, seeds)
    rows = np.arange(len(keys))[:, None]
    for direction in ('high_first', 'high_last'):
        for eighths in range(9):
            size = round((count - 1) * eighths / 8)
            order = reorder(scores, priorities, size, direction == 'high_first')
            ordered = scores[rows, order]
            for budget in (8, 16):
                errors = []
                for weight in (0., .5, 1.):
                    writes = choose(ordered, budget, weight)
                    indices = order[writes].reshape(len(keys), budget - 1)
                    errors.append(first_error(keys[:, 0], keys[rows, 1 + indices]))
                yield (count, budget, direction, size), np.array(errors)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['count', 'budget', 'direction', 'sorted_positions',
                     'dynamic', 'mid', 'fixed', 'fixed_dynamic', 'fd_se',
                     'mid_dynamic', 'md_se', 'mid_fixed', 'mf_se'])
    for count in (32, 64):
        for key, errors in sweep(count, seeds):
            dynamic, mid, fixed = errors
            stats = list(errors.mean(axis=1))
            for diff in (fixed - dynamic, mid - dynamic, mid - fixed):
                stats.extend((diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))))
            writer.writerow([*key, *[f'{x:.9g}' for x in stats]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    run(sys.stdout, range(2800, 6896) if args.holdout else range(700, 2748))
