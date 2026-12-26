"""Stress adjacent decoding with block-aligned sign reversals."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_fallback import WIDTH, terms
from block_quantize import encode, unpack
from block_scale import LENGTH
from neighbor_levels import ENDS, TRAIN, calibrate, collect, read_scales, scores

PERIODS = (1, 2, 4, 8, 32)
TEST = range(44100, 44164)


def schedules(batch):
    block = np.arange(LENGTH)//WIDTH
    return [np.broadcast_to(sign*.3*(-1.)**(block//period), (batch, LENGTH))
            for period in PERIODS for sign in (1, -1)]


def sample(seed, rho, scales, batch=8, paths=None):
    if paths is None:
        paths = schedules(batch)
    (x, _, _), a, b, _ = terms(seed, rho, paths, batch)
    record, _ = encode(x, scales, 'gain', 2)
    codes = unpack(record, 2, x.shape[-1])
    target = np.interp(x, [-.4, 0., .4], scales[1:])
    return np.stack([codes, a, b, target], axis=-1)


def trial(seed, rho, scales, params, batch=8):
    y = scores(sample(seed, rho, scales, batch), params)
    diff = y['quarter']-y['shared']
    z = np.column_stack([diff[:, 1], diff[:, 2], diff[:, 3],
                         y['older'][:, 1]-y['newer'][:, 1]])
    return np.vstack([z[:-1].reshape(len(PERIODS), 2, -1).mean(1), z[-1]])


def run(out, scales, params):
    writer = csv.writer(out, lineterminator='\n')
    fields = ('vs_shared', 'mse_vs_shared', 'vs_random', 'older_vs_newer')
    writer.writerow(['rho', 'blocks_per_sign', *fields, *[k+'_se' for k in fields]])
    with Pool(4) as pool:
        for rho in ENDS:
            jobs = [(seed, rho, scales, params) for seed in TEST]
            y = np.array(pool.starmap(trial, jobs))
            stats = np.column_stack([y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))])
            for period, row in zip((*PERIODS, 'iid'), stats, strict=True):
                writer.writerow([rho, period, *[f'{v:.10g}' for v in row]])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    run(sys.stdout, scales, calibrate(collect(ENDS, TRAIN, scales), scales))
