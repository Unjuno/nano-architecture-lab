"""Compare streaming power with direct reads on the experiment 38c sequences."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from dimension_shift import BEFORE, shift_keys, trace_keys
from lag_gain import CELLS
from persistent_gain import PAIRS
from power_threshold import CUT
from rank_gain import perturb
from streaming_power import means

DTYPES = (np.float64, np.float32, np.float16)
FIELDS = ('count', 'eligible', 'max_power_error', 'cut_flips', 'action_flips',
          'max_loss_error', 'vs_direct', 'vs_none', 'vs_full', 'vs_union')


def trial(old, new, rho, noise, seed, batch=16):
    keys = perturb(shift_keys(old, new, seed, rho, batch), seed, noise)
    lengths = range(BEFORE+1, keys.shape[1])
    trace = trace_keys(keys, old, new, 12, extra_gains=(1.19,), with_power=True)
    streams = [means(keys, lengths, dtype) for dtype in DTYPES]
    rows = []
    for n, (row, *results) in enumerate(zip(trace, *streams, strict=True), BEFORE+1):
        active, change, effects, power, _ = row
        assert all(i == n for i, _ in results)
        direct = power[:, :-1].mean(1)
        estimates = np.stack([p for _, p in results])
        if not np.isfinite(estimates).all():
            raise ArithmeticError('non-finite streaming estimate')
        extra = active[2] & ~active[0]
        # Apply the same real-valued cutoff to each stored estimate.
        high = estimates < CUT
        flips = high != (direct < CUT)
        y = high*extra*effects[0]
        diff = y-(direct < CUT)*extra*effects[0]
        rows.append(np.column_stack([np.full(len(DTYPES), batch), np.full(len(DTYPES), extra.sum()),
                                     abs(estimates-direct).max(1), flips.sum(1), (flips & extra).sum(1),
                                     abs(diff).max(1), diff.mean(1), (y+active[0]*change).mean(1),
                                     y.mean(1), (y-extra*change).mean(1)]))
    return aggregate(np.array(rows))


def aggregate(x):
    result = x.mean(0)
    result[:, [0, 1, 3, 4]] = x.sum(0)[:, [0, 1, 3, 4]]
    result[:, [2, 5]] = x.max(0)[:, [2, 5]]
    return result


def run(out):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['old', 'new', 'rho', 'noise', 'dtype', *FIELDS])
    with Pool(4) as pool:
        for pair in PAIRS:
            for cell in CELLS:
                x = pool.starmap(trial, [(*pair, *cell, seed) for seed in range(38900, 38964)])
                for dtype, row in zip(DTYPES, aggregate(np.array(x)), strict=True):
                    writer.writerow([*pair, *cell, dtype.__name__, *[f'{v:.12g}' for v in row]])
                out.flush()


if __name__ == '__main__':
    run(sys.stdout)
