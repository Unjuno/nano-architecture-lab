"""Select a short-window spectral test in conjunction with the full-history test."""
import argparse
import csv
import sys

import numpy as np

from age_gate import prefixes
from compressed_power import LENGTHS
from key_switch import streams
from rank_gain import perturb
from rank_shift import FIELDS, rotate, score_active
from rank_window import rolling

WIDTHS = (16, 18, 20, 22, 24, 28)
CUTS = (.01, .015, .02, .025, .03)
DIMS = (15, 12, 10)
METRICS = (*FIELDS, 'vs_short', 'vs_strict')


def masks(levels, cuts):
    full = levels[:1] >= .03**2
    short = levels[1:, None, :] >= np.square(cuts)[None, :, None]
    short = short.reshape(-1, levels.shape[1])
    return np.vstack((full, short, full & short))


def trial(dim, seed, widths, cuts, noise=0., batch=32):
    rows = []
    for a, b, keys in streams(dim, seed, batch, aligned=True):
        if a == b:
            continue
        data = perturb(rotate(keys, dim, 15-dim), seed, noise)
        traces = rolling(data[:, 1:], windows=(0, *widths))
        for (n, p, s), (m, levels) in zip(prefixes(data, LENGTHS), traces, strict=True):
            assert n == m
            rows.append(score_active(data[:, 1:n+1], p[:, 1:], s[:, 1:],
                                     masks(levels, cuts), dim))
    avg = np.mean(rows, axis=0)
    scores = avg[1:].reshape(2, len(widths), len(cuts), len(FIELDS))
    risk = scores[..., FIELDS.index('risk')]
    return np.concatenate([scores, (risk-risk[:1])[..., None],
                           (risk-risk[:, :, -1:])[..., None]], axis=-1)


def select(rows):
    margins = {}
    for row in rows:
        if row['method'] == 'both':
            key = int(row['width']), float(row['cut'])
            margins.setdefault(key, {})[int(row['dim'])] = float(row['margin'])
    if not margins or any(set(v) != set(DIMS) for v in margins.values()):
        raise ValueError('expected a complete set of dimensions')
    return min(margins, key=lambda k: (max(margins[k].values()), k))


def run(out, seeds, widths=WIDTHS, cuts=CUTS, noises=(0.,)):
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['dim', 'noise', 'method', 'width', 'cut', *METRICS,
                     *[f+'_se' for f in METRICS]])
    for noise in noises:
        for dim in DIMS:
            x = np.array([trial(dim, seed, widths, cuts, noise) for seed in seeds])
            stats = np.concatenate([x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x))], axis=-1)
            for method, grid in zip(('short', 'both'), stats):
                for width, block in zip(widths, grid):
                    for cut, row in zip(cuts, block):
                        writer.writerow([dim, noise, method, width, cut,
                                         *[f'{v:.10g}' for v in row]])
            out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stress', action='store_true')
    mode.add_argument('--selection', type=argparse.FileType('r'))
    args = parser.parse_args()
    if args.stress:
        run(sys.stdout, range(33000, 33032), (20,), CUTS, (0., .1))
    elif args.selection:
        width, cut = select(csv.DictReader(args.selection))
        run(sys.stdout, range(32900, 32932), (width,), tuple(sorted({cut, .03})),
            (0., .05, .1))
    else:
        run(sys.stdout, range(32800, 32816))
