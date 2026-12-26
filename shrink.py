"""Held-out test of a fixed ridge parameter across noise levels."""
import csv
import sys

import numpy as np

from lab import sample, trial


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'sigma', 'assumed_sigma', 'A_error', 'prediction',
                     'paired_change', 'paired_seed_se'])
    for rho in (.9, .99, .9999):
        samples = [sample(seed, rho) for seed in range(8, 24)]
        d = 1 - rho**2
        for sigma in (0., .01, .03, .06):
            for assumed in (0., .03):
                errors = np.array([trial(x, True, True, True, True, sigma, assumed)
                                   [:, 0].mean() for x in samples])
                if assumed == 0:
                    baseline = errors
                change = errors - baseline
                expected = (assumed**4 + d * sigma**2) / (d + assumed**2)**2
                writer.writerow([rho, sigma, assumed, *[f'{x:.9g}' for x in
                                 (errors.mean(), expected, change.mean(),
                                  change.std(ddof=1) / np.sqrt(len(samples)))]])


if __name__ == '__main__':
    run(sys.stdout)
