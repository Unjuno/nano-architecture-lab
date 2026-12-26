"""Does a high-correlation readout need spectral screening at all?"""
import argparse
import csv
import sys

import numpy as np

from adaptive_gain import GAIN
from dual_rank import DIMS
from gain_interval import observations
from high_corr import decisions
from key_switch import OFFSETS

FIELDS = ('eligible', 'extra_active', 'base', 'relaxed', 'bypass', 'vs_relaxed',
          'fixed', 'relaxed_margin', 'bypass_margin')


def score(g, p, s, levels, overlap, dim):
    masks, _, gain, eligible = decisions(levels, overlap)
    bypass = masks[0] | eligible

    def delta(a):
        up = np.minimum(1., g*a)
        return ((up-g)*(p*(up+g)-2*s)).mean(1)

    fixed = delta(GAIN).mean()
    limit = .8*fixed if dim == 15 else .0001
    effect = delta(gain[:, None])
    base, relaxed, direct = [(m*effect).mean() for m in (masks[0], masks[-1], bypass)]
    return [eligible.mean(), (bypass & ~masks[-1]).mean(), base, relaxed,
            direct, direct-relaxed, fixed, relaxed-limit, direct-limit]


def trial(dim, seed, noise, lag, rotate_space, batch=32):
    # The second stream starts at .95. Lag 24 keeps it there through the last read.
    seq = observations(dim, seed, noise, batch, lag=lag, with_overlap=True,
                       rotate_space=rotate_space)
    rows = [score(*args, dim) for i, args in enumerate(seq) if i >= len(OFFSETS)]
    return np.mean(rows, axis=0)


def run(out, low=False):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['noise', 'dim', 'swapped', 'correlation', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    seeds = range(34900, 34932) if low else range(34800, 34832)
    for noise in (0., .1):
        for dim in ((8, 5) if low else DIMS):
            for rotate_space in ([False, True] if not low and dim < 15 else [False]):
                for lag, condition in [(8, 'late_drop'), (24, 'constant_high')]:
                    x = np.array([trial(dim, seed, noise, lag, rotate_space)
                                  for seed in seeds])
                    stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
                    writer.writerow([noise, dim, 15-dim if rotate_space else 0, condition,
                                     *[f'{v:.10g}' for v in stats]])
                    out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--low', action='store_true')
    run(sys.stdout, parser.parse_args().low)
