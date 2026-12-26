"""Quantize old-position readout multipliers, scoring only after bit packing."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_energy import paired_schedules
from block_fallback import terms
from block_interpolate import CASES
from tail_scale import read_scales
from value_switch import decide

DESIGNS = (('linear', 64), ('short', 2), ('gain', 1),
           *((name, bits) for bits in (2, 3, 4) for name in ('gain', 'corr', 'center')))
FIELDS = ('vs_native', 'vs_linear', 'vs_short', 'scale_mae')
LABELS = (*CASES, ('iid', 'iid'))


def pack(codes, bits):
    """Big-endian, one byte-aligned record per last axis."""
    if not 1 <= bits <= 8 or codes.dtype.kind not in 'iu' or np.any((codes < 0) | (codes >= 2**bits)):
        raise ValueError('invalid code or bit width')
    shifts = np.arange(bits-1, -1, -1)
    digits = (codes.astype(int)[..., None] >> shifts) & 1
    return np.packbits(digits.reshape(*codes.shape[:-1], -1), axis=-1, bitorder='big')


def unpack(record, bits, count):
    if not 1 <= bits <= 8 or count < 1 or record.shape[-1] != (bits*count+7)//8:
        raise ValueError('inconsistent record length')
    digits = np.unpackbits(record, axis=-1, count=bits*count, bitorder='big')
    return digits.reshape(*record.shape[:-1], count, bits) @ (1 << np.arange(bits-1, -1, -1))


def encode(x, scales, method, bits):
    """Return packed bytes and the shared decoding levels."""
    levels = np.asarray(scales[1:])
    if method == 'short':
        codes = decide(x)+1
    elif method in ('gain', 'corr', 'center'):
        n = 2**bits-int(method == 'center')
        if n < 2:
            raise ValueError('need at least two levels')
        if method == 'gain':
            target = np.interp(x, [-.4, 0., .4], levels)
            grid = levels = np.linspace(levels[0], levels[-1], n)
        else:
            target = x
            grid = np.linspace(-.4, .4, n)
            levels = np.interp(grid, [-.4, 0., .4], levels)
        codes = np.searchsorted((grid[:-1]+grid[1:])/2, target)
    else:
        raise ValueError(method)
    return pack(codes, bits), levels


def decode_scales(x, scales, method, bits):
    if method == 'linear':
        return np.interp(x, [-.4, 0., .4], scales[1:])
    record, levels = encode(x, scales, method, bits)
    return levels[unpack(record, bits, x.shape[-1])]


def combine(x):
    """Average the two starting signs per seed, counting iid once."""
    return np.concatenate([x[:, :-1].reshape(len(x), len(CASES), 2).mean(2), x[:, -1:]], axis=1)


def trial(seed, scales, rho, batch=8):
    means = paired_schedules(seed, batch, CASES)
    (short, _, _), a, b, _ = terms(seed, rho, means, batch)
    m = np.stack([decode_scales(short, scales, *d) for d in DESIGNS])
    loss = combine(((m-1)*((m+1)*a-2*b)).sum(-1).mean(-1))
    mae = combine(abs(m-m[0]).mean((-2, -1)))
    return np.stack([loss, loss-loss[0], loss-loss[1], mae], axis=-1)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'method', 'bits', 'bytes',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for rho in (.93, .98):
            x = np.array(pool.starmap(trial, [(seed, scales, rho) for seed in range(42100, 42148)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for (name, bits), table in zip(DESIGNS, stats, strict=True):
                for case, row in zip(LABELS, table, strict=True):
                    writer.writerow([rho, *case, name, bits, (bits*28+7)//8,
                                     *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
