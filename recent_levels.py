"""Select the decoder for old writes by voting over recent ternary decisions."""
import csv
import sys
from multiprocessing import Pool

import numpy as np

from block_energy import paired_schedules
from block_fallback import terms
from block_quantize import CASES, LABELS, encode, unpack
from key_codebook import ENDS, RHOS
from minimax_levels import TRAIN
from phase_levels import BLOCKS
from tail_scale import read_scales

TEST = range(43700, 43748)


def sample(seed, rho, scales, batch=8):
    means = paired_schedules(seed, batch, CASES)
    (x, _, _), a, b, _, recent = terms(seed, rho, means, batch, with_recent=True)
    target = np.interp(x, [-.4, 0., .4], scales[1:])
    record, _ = encode(x, scales, 'gain', 2)
    codes = unpack(record, 2, BLOCKS)
    vote = np.sign(recent.sum(-1))
    known = np.sign(np.stack([*means, np.zeros_like(means[0])])[..., -1])
    return np.stack([codes, a, b, target, *[np.broadcast_to(z[..., None], x.shape)
                                           for z in (vote, known)]], axis=-1)


def collect(rhos, seeds, scales):
    with Pool(4) as pool:
        return np.array([pool.starmap(sample, [(s, r, scales) for s in seeds]) for r in rhos])


def fit(x, scales, sign=None, split=True):
    codes = x[..., 0].astype(int)
    index = codes + 4*(np.arange(BLOCKS) >= (24 if split else BLOCKS))
    w = np.ones_like(codes, float)
    w[..., -1, :, :] = 2
    if sign is not None:
        w *= x[..., 4] == sign
    a, b = [np.bincount(index.ravel(), (w*x[..., i]).ravel(), minlength=8) for i in (1, 2)]
    n = 8 if split else 4
    if (a[:n] <= 0).any():
        raise ValueError('empty calibration group')
    return np.clip(b[:n]/a[:n], scales[1], scales[-1]).reshape(-1, 4)


def calibrate(x, scales):
    return {'shared': fit(x, scales, split=False), 'fixed': fit(x, scales),
            'negative': fit(x, scales, -1), 'positive': fit(x, scales, 1),
            'pool_neg': fit(x, scales, -1, False), 'pool_pos': fit(x, scales, 1, False)}


def gains(x, tables):
    code = x[..., 0].astype(int)
    late = np.arange(BLOCKS) >= 24
    fixed = tables['fixed'][late.astype(int), code]

    def select(sign):
        lookup = np.stack([tables[k] for k in ('negative', 'fixed', 'positive')])
        return lookup[sign.astype(int)+1, late.astype(int), code]

    vote = select(x[..., 4])
    pooled = np.stack([tables[k][0] for k in ('pool_neg', 'shared', 'pool_pos')])
    return {'shared': tables['shared'][0, code], 'fixed': fixed,
            'pooled_vote': pooled[x[..., 4].astype(int)+1, code],
            'vote': vote, 'early': np.where(late, fixed, vote),
            'late': np.where(late, vote, fixed), 'reverse': select(-x[..., 4]),
            'known': select(x[..., 5])}


def scores(x, tables):
    a, b, t = [x[..., i] for i in (1, 2, 3)]
    loss = {k: ((m-t)*((m+t)*a-2*b)).sum(-1).mean(-1) for k, m in gains(x, tables).items()}
    vote, known = x[..., 0, 4], x[..., 0, 5]
    return {k: np.stack([v, v-loss['shared'], v-loss['fixed'], v-loss['reverse'],
                         (vote == known).mean(-1), (vote == 0).mean(-1)], axis=-1)
            for k, v in loss.items()}


def run(out, data, tables):
    fields = ('vs_linear', 'vs_shared', 'vs_fixed', 'vs_reverse', 'vote_match', 'tie')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['rho', 'before', 'after', 'direction', 'method', *fields,
                     *[k+'_se' for k in fields]])
    labels = [(*c, d) for c in CASES for d in ('positive', 'negative')]
    labels += [(*LABELS[-1], 'iid')]+[(*c, 'both') for c in CASES]
    for rho, x in zip(RHOS, data, strict=True):
        for name, y in scores(x, tables).items():
            paired = y[:, :-1].reshape(len(y), len(CASES), 2, -1).mean(2)
            z = np.concatenate([y, paired], axis=1)
            stats = np.column_stack([z.mean(0), z.std(0, ddof=1)/np.sqrt(len(z))])
            for label, row in zip(labels, stats, strict=True):
                writer.writerow([rho, *label, name, *[f'{v:.10g}' for v in row]])


def comparison(out, train, test, tables):
    """Match endpoint distributions. Average paired differences within seed first."""
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['sample', 'method', 'vs_shared', 'vs_fixed', 'vs_shared_se', 'vs_fixed_se'])
    ends = [RHOS.index(r) for r in ENDS]
    for label, data in [('train', train), ('test', test[ends])]:
        for name, y in scores(data, tables).items():
            delta = y[:, :, :-1, 1:3].mean((0, 2))
            se = delta.std(0, ddof=1)/np.sqrt(len(delta))
            writer.writerow([label, name, *delta.mean(0), *se])


if __name__ == '__main__':
    scales = read_scales(sys.stdin)
    train = collect(ENDS, TRAIN, scales)
    tables = calibrate(train, scales)
    test = collect(RHOS, TEST, scales)
    run(sys.stdout, test, tables)
    with open(sys.argv[1], 'w') as stream:
        comparison(stream, train, test, tables)
