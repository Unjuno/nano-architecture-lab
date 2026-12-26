"""Sequential write selection with an exact quota and known sequence length."""
import csv
import sys

import numpy as np

from capacity import risk
from lab import unit
from sequence import DIM, encode


def percentile(dot):
    """CDF of the absolute inner product of two independent uniform unit keys."""
    x = np.clip(np.abs(dot), 0., 1.)
    c = np.sqrt(1 - x*x)
    # Integrate cos(theta)^(DIM-2) between 0 and asin(x), for even DIM.
    area, total = np.arcsin(x), np.pi / 2
    for n in range(2, DIM, 2):
        area = (x * c**(n-1) + (n-1) * area) / n
        total *= (n-1) / n
    return np.clip(area / total, 0., 1.)


def select(scores, budget, *, fixed=False):
    """Scores arrive one at a time after the mandatory first write."""
    if not 1 <= budget <= len(scores) + 1:
        raise ValueError('budget must fit the sequence and include the first key')
    rates = np.zeros(len(scores) + 1)
    rates[0] = 1.
    remaining = budget - 1
    for i, score in enumerate(scores, 1):
        slots = len(rates) - i
        if not remaining:
            break
        threshold = (budget - 1) / len(scores) if fixed else remaining / slots
        if remaining == slots or score < threshold:
            rates[i] = 1.
            remaining -= 1
    return rates


def schedules(keys, budget, random_scores):
    overlap = np.abs(keys[1:] @ keys[0])
    yield 'random', select(random_scores, budget)
    scores = percentile(overlap)
    yield 'online', select(scores, budget)
    yield 'fixed', select(scores, budget, fixed=True)
    # Only this benchmark sees future scores when deciding to write.
    rates = np.zeros(len(keys))
    rates[0] = 1.
    rates[1 + np.argsort(overlap)[:budget-1]] = 1.
    yield 'offline', rates
    soft = np.full(len(keys), (budget - 1) / (len(keys) - 1))
    soft[0] = 1.
    yield 'soft', soft


def streams(count, seed):
    rng = np.random.default_rng([seed, count])
    keys = unit(rng.normal(size=(count, DIM)))
    scores = rng.random(count - 1)
    order = np.argsort(np.abs(keys[1:] @ keys[0])) + 1
    yield 'iid', keys, scores
    yield 'high_first', keys[np.r_[0, order[::-1]]], scores
    yield 'high_last', keys[np.r_[0, order]], scores


def trial(count, seed):
    results = {}
    for order, keys, scores in streams(count, seed):
        for budget in (8, 16):
            for name, rates in schedules(keys, budget, scores):
                matrix = encode(keys, np.eye(count)[None], rates)[0]
                errors = risk(keys, matrix, .03)
                # Zero output on an unwritten target incurs unit error.
                masked = np.where(rates > 0, errors, 1.)
                overlap = np.average((keys[1:] @ keys[0])**2, weights=rates[1:])
                results[order, budget, name] = [
                    errors[0], errors.mean(), masked.mean(), overlap]
    return results


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    fields = ['first', 'mean', 'masked_mean', 'overlap_sq']
    writer.writerow(['count', 'order', 'budget', 'policy', *fields,
                     *[f'{field}_{stat}' for field in fields
                       for stat in ('vs_random', 'se')],
                     'first_vs_online', 'first_vs_online_se'])
    for count in (32, 64):
        samples = [trial(count, seed) for seed in seeds]
        for key in samples[0]:
            order, budget, name = key
            scores = np.array([s[key] for s in samples])
            diff = scores - [s[order, budget, 'random'] for s in samples]
            paired = np.stack([diff.mean(0), diff.std(0, ddof=1) /
                               np.sqrt(len(samples))], axis=1)
            change = scores[:, 0] - [s[order, budget, 'online'][0] for s in samples]
            row = [*scores.mean(0), *paired.ravel(), change.mean(),
                   change.std(ddof=1) / np.sqrt(len(samples))]
            writer.writerow([count, *key, *[f'{x:.9g}' for x in row]])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    flags = parser.parse_args()
    run(sys.stdout, range(430, 686) if flags.holdout else range(170, 426))
