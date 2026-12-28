"""Recalculate joint intervals in a primary contrast table from published seed records."""
import argparse
import csv
from pathlib import Path

import numpy as np


def resampled_means(x, indices):
    """Count each sampled row once, avoiding a draws × seeds × metrics tensor."""
    counts = np.stack([np.bincount(row, minlength=len(x)) for row in indices])
    return (counts @ x)/len(x)


def verify(summary_path, rng_seed):
    pairs_path = summary_path.with_name(summary_path.stem+'_pairs.csv')
    with pairs_path.open() as stream:
        records = list(csv.DictReader(stream))
    with summary_path.open() as stream:
        rows = list(csv.DictReader(stream))
    primary = [r for r in rows if r['scope'] == 'primary']
    names = [r['metric'] for r in primary]
    if (not primary or len(records) < 2 or len(set(names)) != len(names)
            or list(records[0]) != ['seed', *names]):
        raise ValueError('primary metric names must match the paired file')
    seeds = [int(r['seed']) for r in records]
    if len(set(seeds)) != len(seeds) or any(int(r['seeds']) != len(seeds) for r in rows):
        raise ValueError('seed counts do not match')
    x = np.array([[float(r[k]) for k in names] for r in records])
    if not np.isfinite(x).all():
        raise ValueError('non-finite seed data')
    n = len(x)
    mean = np.array([column.mean() if np.ptp(column) else column[0] for column in x.T])
    se = np.sqrt(np.sum((x-mean)**2, axis=0)/((n-1)*n))
    rng = np.random.default_rng(rng_seed)
    maxima = []
    residuals = x-mean
    for _ in range(250):
        chosen = rng.choice(n, (80, n))
        diff = resampled_means(residuals, chosen)
        maxima.extend(np.max(np.abs(np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)), 1))
    multiplier = np.percentile(maxima, 95)
    result = np.column_stack([mean, se, mean-multiplier*se, mean+multiplier*se,
                              np.full(len(names), multiplier)])
    expected = [[float(r[k]) for k in ('mean', 'se', 'joint_lower', 'joint_upper', 'multiplier')]
                for r in primary]
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-14)
    print(f'{summary_path.name} — checked {n} seeds and {len(names)} joint intervals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('rng_seed', type=int)
    args = parser.parse_args()
    verify(args.summary, args.rng_seed)
