"""Freeze the 96-position buffer before changing adjacent key correlation."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from sign_buffer import FIELDS, LABELS, RULES, trial

RHOS = (.91, .93, .96, .98)
ENDPOINTS = (192, 384, 768)
SELECTED = ('exact', 'delta', 'last96', 'last192')


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'length', 'rule', 'corr', *FIELDS, *[f+'_se' for f in FIELDS]])
    with Pool(4) as pool:
        for rho in RHOS:
            x = np.array(pool.starmap(trial, [(seed, 8, ENDPOINTS, rho)
                                              for seed in range(40600, 40632)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for n, block in zip(ENDPOINTS, stats, strict=True):
                for name in SELECTED:
                    for label, row in zip(LABELS, block[RULES.index(name)], strict=True):
                        writer.writerow([rho, n, name, label, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout)
