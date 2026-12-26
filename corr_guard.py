"""Compare fixed and estimated-dimension safeguards for high-correlation bypass."""
import csv
import sys

import numpy as np

from corr_range import observations
from high_corr import decisions
from trend_gain import classify

FIELDS = ('relaxed', 'direct', 'conservative', 'adaptive', 'vs_direct',
          'vs_conservative', 'vs_relaxed', 'low_estimate')


def score(g, p, s, levels, overlap, pooled):
    masks, _, gain, _ = decisions(levels, overlap)
    flat = classify(overlap) == 0
    recent = overlap[:, -4:].mean(1)
    eligible = flat & (recent >= .9-1e-12)
    high = flat & (recent >= .94-1e-12)
    loose = (levels[0] >= .02**2) & (levels[1] >= .01**2)
    # Preserve the relaxed spectral test wherever the bypass is withheld.
    relaxed = masks[0] | (eligible & loose)
    direct = relaxed | eligible
    conservative = relaxed | high
    adaptive = conservative | (eligible & (pooled >= 7))
    up = np.minimum(1., gain[:, None]*g)
    change = ((up-g)*(p*(up+g)-2*s)).mean(1)
    a, b, c, d = [(mask*change).mean() for mask in
                  (relaxed, direct, conservative, adaptive)]
    return np.array([a, b, c, d, d-b, d-c, d-a, (pooled < 7).mean()])


def trial(dim, seed, rho, noise, batch=16):
    stream = observations(dim, seed, rho, noise, batch)
    return np.mean([score(*row) for row in stream], axis=0)


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'noise', 'rho', *FIELDS, *[k+'_se' for k in FIELDS]])
    for dim in (5, 6, 8, 10):
        for noise in (0., .1):
            for rho in (.9, .91, .925, .94, .95):
                x = np.array([trial(dim, seed, rho, noise) for seed in range(35300, 35332)])
                stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
                writer.writerow([dim, noise, rho, *[f'{v:.10g}' for v in stats]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
