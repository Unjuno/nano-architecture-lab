"""Publish primary paired observations and simultaneous intervals separately from summaries."""
import csv

import numpy as np

from paired_intervals import simultaneous


def report(out, pairs_out, seeds, primary, descriptive, *, rng_seed, count_repeats=False):
    """Primary and descriptive entries must have one scalar per independent seed."""
    identifiers = np.asarray(seeds)
    if identifiers.ndim != 1 or len(identifiers) != len(np.unique(identifiers)):
        raise ValueError('expected distinct seed identifiers')

    def check(values):
        x = np.asarray(values, dtype=float)
        if x.shape != identifiers.shape or not np.isfinite(x).all():
            raise ValueError('expected one finite value per seed')
        return x

    if not primary:
        raise ValueError('declare at least one primary contrast')
    sample = np.stack([check(x) for x in primary.values()], axis=1)
    mean, se, lower, upper, factor = simultaneous(
        sample, rng_seed, count_repeats=count_repeats)
    pairs = csv.writer(pairs_out, lineterminator='\n')
    pairs.writerow(['seed', *primary])
    pairs.writerows([seed, *row] for seed, row in zip(identifiers, sample, strict=True))
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['scope', 'metric', 'seeds', 'mean', 'se', 'joint_lower', 'joint_upper',
                     'multiplier'])
    for j, name in enumerate(primary):
        writer.writerow(['primary', name, len(identifiers), mean[j], se[j], lower[j], upper[j],
                         factor])
    for (scope, name), values in descriptive.items():
        if scope == 'primary':
            raise ValueError('reserved scope')
        x = check(values)
        writer.writerow([scope, name, len(x), x.mean(), x.std(ddof=1)/np.sqrt(len(x)), '', '', ''])
