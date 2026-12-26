"""Separate block length and precision at a matched 14-byte readout budget."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_energy import paired_schedules
from block_quantize import CASES, LABELS, combine, decode_scales
from block_scale import KEEP, LENGTH, block_terms
from tail_scale import read_scales

DESIGNS = ((24, 64), (24, 3), (12, 2), (24, 4), (48, 8), (12, 64), (48, 64))
FIELDS = ('vs_native', 'vs_linear24', 'vs_linear_same', 'vs_24bit4')


def reduce_blocks(x, width):
    padded = np.pad(x, ((0, 0), (0, 0), (1, 0)))
    return padded.reshape(*x.shape[:2], -1, width).sum(-1)


def grouped(seed, scales, rho, batch):
    means = paired_schedules(seed, batch, CASES)
    dots, native, p, s = block_terms(seed, rho, means, batch)
    if (2*native > 1).any():
        raise ValueError('gate clipping would invalidate quadratic')
    for width in (12, 24, 48):
        counts = np.full((LENGTH-KEEP)//width, width)
        counts[0] -= 1
        avg = reduce_blocks(dots[..., :-KEEP], width)/counts
        a = reduce_blocks(native**2*p, width)/LENGTH
        b = reduce_blocks(native*s, width)/LENGTH
        yield width, np.interp(avg, [-.4, 0., .4], scales[1:]), avg, a, b


def trial(seed, scales, rho, batch=8):
    results = {}
    for width, linear, avg, a, b in grouped(seed, scales, rho, batch):
        for w, bits in DESIGNS:
            if width == w:
                m = linear if bits == 64 else decode_scales(avg, scales, 'gain', bits)
                results[w, bits] = ((m-1)*((m+1)*a-2*b)).sum(-1).mean(-1)
    loss = combine(np.stack([results[d] for d in DESIGNS]))
    same = [DESIGNS.index((w, 64)) for w, _ in DESIGNS]
    return np.stack([loss, loss-loss[0], loss-loss[same], loss-loss[DESIGNS.index((24, 4))]], axis=-1)


def run(out, selection):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'width', 'bits', 'bytes',
                     *FIELDS, *[f+'_se' for f in FIELDS]])
    scales = read_scales(selection)
    with Pool(4) as pool:
        for rho in (.93, .98):
            x = np.array(pool.starmap(trial, [(seed, scales, rho) for seed in range(42300, 42364)]))
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for (w, bits), table in zip(DESIGNS, stats, strict=True):
                size = ((LENGTH-KEEP)//w*bits+7)//8
                for case, row in zip(LABELS, table, strict=True):
                    writer.writerow([rho, *case, w, bits, size, *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    run(sys.stdout, sys.stdin)
