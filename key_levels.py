"""Keep the same two-bit encoder at every rho; change only the decoding levels."""
import argparse
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_codebook import sample
from block_quantize import LABELS, combine, decode_scales, encode, unpack
from key_codebook import ENDS, weight
from tail_scale import read_scales

RULES = ('uniform2', 'uniform3', 'projection', 'risk', 'quarter', 'half', 'shared_quarter')
FIELDS = ('vs_linear', 'vs_uniform2', 'vs_uniform3', 'vs_shared_quarter')


def moments(seed, rho, scales):
    x, linear, a, b = sample(seed, rho, scales)
    record, _ = encode(x, scales, 'gain', 2)
    idx = unpack(record, 2, x.shape[-1]).ravel()
    weights = np.ones_like(a)
    weights[-1] = 2
    return np.stack([np.bincount(idx, (weights*v).ravel(), minlength=4)
                     for v in (a, b, a*linear)])


def levels(stats, scales):
    a, b, projected = stats
    if np.any(a <= 0):
        raise ValueError('unobserved level')
    return np.clip(np.stack([projected/a, b/a]), scales[1], scales[-1])


def read_tables(stream):
    rows = {(r['table'], r['objective']): r for r in csv.DictReader(stream)}
    result = np.array([[[float(rows[name, obj][f'm{i}']) for i in range(4)]
                        for obj in ('projection', 'risk')] for name in ('low', 'high', 'shared')])
    if not ((result >= 0) & (result <= 2)).all():
        raise ValueError('invalid level')
    return result


def estimates(x, rho, scales, tables):
    record, uniform = encode(x, scales, 'gain', 2)
    idx = unpack(record, 2, x.shape[-1])
    w = weight(rho)
    projected, risk = (1-w)*tables[0]+w*tables[1]
    shared = tables[2, 1]
    # All two-bit alternatives can decode the same packed record.
    return np.stack([uniform[idx], decode_scales(x, scales, 'gain', 3),
                     projected[idx], risk[idx], (.75*uniform+.25*risk)[idx],
                     (.5*uniform+.5*risk)[idx], (.75*uniform+.25*shared)[idx]])


def trial(seed, rho, scales, tables, batch=8):
    x, linear, a, b = sample(seed, rho, scales, batch)
    m = estimates(x, rho, scales, tables)
    loss = combine(((m-linear)*((m+linear)*a-2*b)).sum(-1).mean(-1))
    return np.stack([loss, loss-loss[0], loss-loss[1], loss-loss[-1]], axis=-1)


def run(out, selection, calibration):
    writer = csv.writer(out, lineterminator='\n')
    scales = read_scales(selection)
    with Pool(4) as pool:
        if calibration is None:
            stats = [np.sum(pool.starmap(moments, [(seed, rho, scales)
                                                    for seed in range(42400, 42424)]), axis=0)
                     for rho in ENDS]
            writer.writerow(['table', 'objective', 'm0', 'm1', 'm2', 'm3'])
            for name, block in zip(('low', 'high', 'shared'), (*stats, sum(stats)), strict=True):
                for obj, row in zip(('projection', 'risk'), levels(block, scales), strict=True):
                    writer.writerow([name, obj, *row])
            return
        tables = read_tables(calibration)
        writer.writerow(['rho', 'before', 'after', 'method', *FIELDS, *[f+'_se' for f in FIELDS]])
        for rho in (.93, .955, .98):
            jobs = [(seed, rho, scales, tables) for seed in range(42700, 42748)]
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
