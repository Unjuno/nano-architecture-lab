"""Scale only the recent-only branch, leaving the full-history branch unchanged."""
import csv
import itertools
import sys

import numpy as np

from dimension_shift import shift_keys, trace_keys
from persistent_gain import PAIRS, RULES, permits
from rank_gain import perturb

GAINS = (1.08, 1.10, 1.11, 1.12, 1.13)
RUNS = (1, 2, 4)
FIELDS = ('vs_none', 'vs_full', 'vs_union', 'margin80', 'vs_same_run')


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    trace = trace_keys(keys, old, new, 12, extra_gains=GAINS)
    rows = []
    for evidence, (active, change, partial) in zip(permits(keys[:, 1:]), trace, strict=True):
        full = active[0]
        extra = active[2] & ~full
        base = (full*change).mean()
        improvement = (extra*change).mean()
        allowed = evidence[[RULES.index((0, k)) for k in RUNS]] & extra
        effect = (allowed[:, None, :]*partial).mean(2)
        same = (allowed*change).mean(1, keepdims=True)
        rows.append(np.stack([base+effect, effect, effect-improvement,
                              effect-.8*improvement, effect-same], axis=-1))
    return np.mean(rows, axis=0)


def run(out, seeds):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'run', 'gain', *FIELDS,
                     *[f+'_se' for f in FIELDS]])
    for old, new in PAIRS:
        cells = []
        for rho, noise in itertools.product((.91, .93), (0., .1)):
            x = np.array([trial(old, new, rho, noise, seed) for seed in seeds])
            cells.append((rho, noise, x))
        avg = np.mean([x for _, _, x in cells], axis=0)
        for rho, noise, x in [*cells, ('all', 'all', avg)]:
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], -1)
            for count, block in zip(RUNS, stats, strict=True):
                for gain, row in zip(GAINS, block, strict=True):
                    writer.writerow([old, new, rho, noise, count, gain,
                                     *[f'{v:.10g}' for v in row]])
        out.flush()


if __name__ == '__main__':
    run(sys.stdout, range(37500, 37532))
