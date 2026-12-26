"""Calibrate four levels against multiplier error or downstream readout error."""
import argparse
import csv
import itertools
import sys
from multiprocessing import Pool

import numpy as np

from block_energy import paired_schedules
from block_fallback import terms
from block_quantize import CASES, LABELS, combine, decode_scales, pack, unpack
from tail_scale import read_scales

CUTS = np.arange(-15, 16)/40
OBJECTIVES = ('scale', 'risk')
FIELDS = ('vs_linear', 'vs_uniform2', 'vs_uniform3', 'scale_mae')


def sample(seed, rho, scales, batch=8):
    means = paired_schedules(seed, batch, CASES)
    (x, _, _), a, b, _ = terms(seed, rho, means, batch)
    return x, np.interp(x, [-.4, 0., .4], scales[1:]), a, b


def histogram(seed, rho, scales):
    x, target, a, b = sample(seed, rho, scales)
    index = np.searchsorted(CUTS, x).ravel()
    # One iid group versus two starting signs for each other case.
    weight = np.ones_like(x)
    weight[-1] = 2
    return np.stack([np.bincount(index, weights=(v*weight).ravel(), minlength=len(CUTS)+1)
                     for v in (np.ones_like(x), target, a, b)])


def fit(hist, scales):
    # Enumerate all partitions into four contiguous nonempty groups of bins.
    edges = np.array([(0, *c, len(CUTS)+1)
                      for c in itertools.combinations(range(1, len(CUTS)+1), 3)])
    cumulative = np.pad(hist.cumsum(1), ((0, 0), (1, 0)))
    a, b = np.diff(cumulative[:, edges], axis=2)
    levels = np.clip(np.divide(b, a, out=np.ones_like(b), where=a > 0), scales[1], scales[-1])
    costs = (a*levels**2-2*b*levels).sum(1)
    costs[(a <= 0).any(1)] = np.inf
    if not np.isfinite(costs).any():
        raise ValueError('insufficient support for four codes')
    best = costs.argmin()
    return CUTS[edges[best, 1:-1]-1], levels[best]


def quantize(x, cuts, levels):
    record = pack(np.searchsorted(cuts, x), 2)
    return levels[unpack(record, 2, x.shape[-1])]


def trial(seed, rho, scales, books):
    x, linear, a, b = sample(seed, rho, scales)
    m = np.stack([linear, *[decode_scales(x, scales, 'gain', bits) for bits in (2, 3)],
                  *[quantize(x, *book) for book in books]])
    loss = combine(((m-1)*((m+1)*a-2*b)).sum(-1).mean(-1))
    mae = combine(abs(m-linear).mean((-2, -1)))
    return np.stack([loss-loss[0], loss-loss[1], loss-loss[2], mae], axis=-1)


def run(out, selection, calibration):
    writer = csv.writer(out, lineterminator='\n')
    scales = read_scales(selection)
    with Pool(4) as pool:
        if calibration is None:
            jobs = [(seed, rho, scales) for seed in range(42400, 42424) for rho in (.93, .98)]
            hist = np.sum(pool.starmap(histogram, jobs), axis=0)
            writer.writerow(['objective', 'cut1', 'cut2', 'cut3', 'm0', 'm1', 'm2', 'm3'])
            for name, pair in zip(OBJECTIVES, np.split(hist, 2), strict=True):
                cuts, levels = fit(pair, scales)
                writer.writerow([name, *cuts, *levels])
            return
        records = {r['objective']: r for r in csv.DictReader(calibration)}
        books = []
        for name in OBJECTIVES:
            cuts = np.array([float(records[name][f'cut{i}']) for i in range(1, 4)])
            levels = np.array([float(records[name][f'm{i}']) for i in range(4)])
            if not ((np.diff(cuts) > 0).all() and ((levels >= 0) & (levels <= 2)).all()):
                raise ValueError('invalid codebook')
            books.append((cuts, levels))
        writer.writerow(['rho', 'before', 'after', 'method', *FIELDS, *[f+'_se' for f in FIELDS]])
        for rho in (.93, .98):
            jobs = [(seed, rho, scales, books) for seed in range(42500, 42548)]
            x = np.array(pool.starmap(trial, jobs))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for name, table in zip(('linear', 'uniform2', 'uniform3', *OBJECTIVES), stats, strict=True):
                for case, row in zip(LABELS, table, strict=True):
                    writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', type=argparse.FileType('r'))
    run(sys.stdout, sys.stdin, parser.parse_args().calibration)
