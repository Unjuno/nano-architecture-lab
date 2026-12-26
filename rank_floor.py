"""Compare a spectral floor correction to raising the absolute threshold."""
import csv
import sys

import numpy as np

from rank_gain import FIELDS, trial


def paired(dim, seed):
    amounts = (.05, .1)
    raw = trial(dim, seed, amounts=amounts, thresholds=(.02, .03))
    gap = trial(dim, seed, amounts=amounts, thresholds=(.02,), subtract_floor=True)
    rows = {}
    for amount in amounts:
        baseline = raw[amount, .02]
        raised = raw[amount, .03]
        for name, row in [('raw', baseline), ('raised', raised), ('gap', gap[amount, .02])]:
            rows[amount, name] = np.r_[row, row[1]-baseline[1], row[1]-raised[1]]
    return rows


def run(out):
    fields = (*FIELDS, 'vs_raw', 'vs_raised')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'noise', 'method', *fields, *[k+'_se' for k in fields]])
    for dim in (15, 12, 10, 5, 13, 14):
        trials = [paired(dim, seed) for seed in range(32300, 32332)]
        for key in trials[0]:
            x = np.array([t[key] for t in trials])
            stats = [*x.mean(0), *(x.std(0, ddof=1)/np.sqrt(len(x)))]
            writer.writerow([dim, *key, *[f'{v:.10g}' for v in stats]])
        out.flush()


if __name__ == '__main__':
    run(sys.stdout)
