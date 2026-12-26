"""Test whether key-conditioned four-level readout tables transfer in rho."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_codebook import fit, histogram, quantize, sample
from block_quantize import LABELS, combine, decode_scales
from tail_scale import read_scales

ENDS = (.93, .98)
RHOS = (.93, .94, .95, .96, .97, .98)
RULES = ('uniform2', 'uniform3', 'shared', 'low', 'high', 'nearest', 'interpolate')
FIELDS = ('vs_linear', 'vs_uniform2', 'vs_uniform3', 'vs_shared')


def calibrate(pool, scales):
    hist = []
    for rho in ENDS:
        jobs = [(seed, rho, scales) for seed in range(42400, 42424)]
        hist.append(np.sum(pool.starmap(histogram, jobs), axis=0)[2:])
    return [fit(x, scales) for x in (sum(hist), *hist)]


def read_tables(stream):
    records = {r['name']: r for r in csv.DictReader(stream)}
    tables = []
    for name in ('shared', 'low', 'high'):
        row = records[name]
        cuts = np.array([float(row[f'cut{i}']) for i in range(1, 4)])
        levels = np.array([float(row[f'm{i}']) for i in range(4)])
        if not ((np.diff(cuts) > 0).all() and ((levels >= 0) & (levels <= 2)).all()):
            raise ValueError('invalid table')
        tables.append((cuts, levels))
    return tables


def weight(rho):
    return np.clip((rho-ENDS[0])/(ENDS[1]-ENDS[0]), 0., 1.)


def blend(low, high, w):
    return tuple((1-w)*x+w*y for x, y in zip(low, high, strict=True))


def estimates(x, scales, rho, tables):
    shared, low, high = tables
    w = weight(rho)
    nearest = low if w < .5 else high
    books = (shared, low, high, nearest, blend(low, high, w))
    return np.stack([*[decode_scales(x, scales, 'gain', bits) for bits in (2, 3)],
                     *[quantize(x, *book) for book in books]])


def trial(seed, rho, scales, tables, batch=8):
    x, linear, a, b = sample(seed, rho, scales, batch)
    m = estimates(x, scales, rho, tables)
    loss = combine(((m-linear)*((m+linear)*a-2*b)).sum(-1).mean(-1))
    return np.stack([loss, loss-loss[0], loss-loss[1], loss-loss[2]], axis=-1)


def run(out, selection, calibration):
    writer = csv.writer(out, lineterminator='\n')
    scales = read_scales(selection)
    with Pool(4) as pool:
        if calibration is None:
            writer.writerow(['name', 'cut1', 'cut2', 'cut3', 'm0', 'm1', 'm2', 'm3'])
            for name, (cuts, levels) in zip(RULES[2:5], calibrate(pool, scales), strict=True):
                writer.writerow([name, *cuts, *levels])
            return
        tables = read_tables(calibration)
        writer.writerow(['rho', 'before', 'after', 'method', *FIELDS, *[f+'_se' for f in FIELDS]])
        for rho in RHOS:
            jobs = [(seed, rho, scales, tables) for seed in range(42600, 42632)]
            x = np.array(pool.starmap(trial, jobs))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for name, table in zip(RULES, stats, strict=True):
                for case, row in zip(LABELS, table, strict=True):
                    writer.writerow([rho, *case, name, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', type=argparse.FileType('r'))
    run(sys.stdout, sys.stdin, parser.parse_args().calibration)
