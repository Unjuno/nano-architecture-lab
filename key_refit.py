"""Cross-fit endpoint decoders on disjoint groups of seeds using exact moments."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_codebook import sample
from block_quantize import encode, unpack
from key_codebook import ENDS
from key_levels import levels
from tail_scale import read_scales


def summary(seed, rho, scales, batch=8):
    x, target, a, b = sample(seed, rho, scales, batch)
    record, _ = encode(x, scales, 'gain', 2)
    code = unpack(record, 2, x.shape[-1])
    weights = np.ones_like(a)
    weights[-1] = 2
    weights /= (len(x)+1)*batch
    # Store exact excess-risk polynomials per code relative to linear interpolation.
    parts = [a, b, target*a, (2*b-target*a)*target]
    return np.array([np.bincount(code.ravel(), (v*weights).ravel(), minlength=4)
                     for v in parts])


def excess(stats, m):
    a, b, _, constant = np.moveaxis(stats, -2, 0)
    return (m*m*a-2*m*b+constant).sum(-1)


def evaluate(x, scales):
    uniform = np.linspace(scales[1], scales[-1], 4)
    for fold in range(len(x)):
        other = np.delete(x, fold, axis=0).reshape(-1, 4, 4)
        for train, test in ((x[fold], other), (other, x[fold])):
            _, fit = levels(train.mean(0)[:3], scales)
            for method, m in [('uniform2', uniform), ('risk', fit), ('quarter', .75*uniform+.25*fit)]:
                y = excess(test, m)
                diff = y-excess(test, uniform)
                yield [fold, len(train), len(test), method, *m, excess(train, m).mean(),
                       y.mean(), diff.mean(), diff.std(ddof=1)/np.sqrt(len(test))]


def run(out, selection):
    scales = read_scales(selection)
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'fold', 'train_n', 'test_n', 'method', 'm0', 'm1', 'm2', 'm3',
                     'train_vs_linear', 'test_vs_linear', 'test_vs_uniform2', 'test_vs_uniform2_se'])
    with Pool(4) as pool:
        for rho in ENDS:
            jobs = [(seed, rho, scales) for seed in range(42900, 42996)]
            x = np.array(pool.starmap(summary, jobs)).reshape(4, 24, 4, 4)
            for row in evaluate(x, scales):
                writer.writerow([rho, *row])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
