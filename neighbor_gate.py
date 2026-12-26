"""Test a two-bit distance gate on adjacent readout gains."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from neighbor_levels import CASES, ENDS, RHOS, collect, neighbors, read_scales
from neighbor_period import PERIODS, sample
from phase_levels import read_tables

TEST = range(44200, 44264)
STRESS = range(44300, 44364)


def periodic(scales):
    with Pool(4) as pool:
        return np.array([pool.starmap(sample, [(s, r, scales) for s in STRESS]) for r in ENDS])


def mask_variance(u, v, n, p):
    # Interior blocks have two distinct incident edges, sampled without replacement.
    # At endpoints both contributions use the same edge.
    var = u*u+v*v-2*u*v/np.maximum(n-1, 1)
    var[..., [0, -1]] = (u[..., [0, -1]]+v[..., [0, -1]])**2
    var *= p*(1-p)
    return var


def updates(codes, levels):
    """Return mean gain changes and their variances over randomized edge masks."""
    codes = codes.astype(int)
    m = levels[codes]
    left, right = neighbors(codes)
    u, v = (levels[left]-m)/8, (levels[right]-m)/8
    def gated(limit):
        return u*(abs(left-codes) <= limit)+v*(abs(right-codes) <= limit)

    # Match the number of nonzero corrections separately in each record.
    distance = abs(np.diff(codes, axis=-1))
    n = (distance > 0).sum(-1, keepdims=True)
    k = (distance == 1).sum(-1, keepdims=True)
    p = k/np.maximum(n, 1)
    var = mask_variance(u, v, n, p)
    return {'shared': (0., 0.), 'quarter': (u+v, 0.), 'gate': (gated(1), 0.),
            'loose': (gated(2), 0.), 'scaled': (p*(u+v), 0.),
            'random': (p*(u+v), var)}


FIELDS = ('vs_linear', 'vs_shared', 'vs_quarter', 'vs_random', 'vs_scaled', 'gain_mse',
          'eligible_edges', 'kept_edges')


def scores(x, levels):
    code = x[..., 0].astype(int)
    m = levels[code]
    a, b, t = (x[..., i] for i in (1, 2, 3))
    distance = abs(np.diff(code, axis=-1))
    eligible = (distance > 0).sum(-1).mean(-1)
    kept = (distance == 1).sum(-1).mean(-1)
    loss, mse = {}, {}
    for name, (d, var) in updates(code, levels).items():
        z = m+d
        loss[name] = ((z-t)*((z+t)*a-2*b)+var*a).sum(-1).mean(-1)
        mse[name] = ((z-t)**2+var).mean((-1, -2))
    return {name: np.stack([y, y-loss['shared'], y-loss['quarter'], y-loss['random'],
                            y-loss['scaled'], mse[name], eligible, kept], axis=-1)
            for name, y in loss.items()}


def run(out, data, levels, stress=False):
    writer = csv.writer(out, lineterminator='\n')
    columns = ['blocks_per_sign'] if stress else ['before', 'after']
    writer.writerow(['rho', *columns, 'direction', 'method', *FIELDS,
                     *[k+'_se' for k in FIELDS]])
    cases = [(p,) for p in PERIODS] if stress else CASES
    labels = [(*c, d) for c in cases for d in ('positive', 'negative')]
    labels.append(('iid',)*(len(columns)+1))
    labels.extend((*c, 'both') for c in cases)
    blocks = [scores(x, levels) for x in data]
    for method in blocks[0]:
        y = np.stack([row[method] for row in blocks])
        paired = y[:, :, :-1].reshape(*y.shape[:2], len(cases), 2, -1).mean(3)
        z = np.concatenate([y, paired], axis=2)
        def emit(rho, label, values):
            se = values.std(0, ddof=1)/np.sqrt(len(values))
            writer.writerow([rho, *label, method, *[f'{v:.10g}' for v in (*values.mean(0), *se)]])
        for rho, block in zip(ENDS if stress else RHOS, z, strict=True):
            for label, row in zip(labels, block.transpose(1, 0, 2), strict=True):
                emit(rho, label, row)
        if not stress:
            emit('all', ('all', 'all', 'paired'), paired.mean((0, 2)))


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    with open(sys.argv[1]) as stream:
        levels = read_tables(stream)['shared', 'before']
    run(sys.stdout, collect(RHOS, TEST, scales), levels)
    with open(sys.argv[2], 'w') as stream:
        run(stream, periodic(scales), levels, stress=True)
