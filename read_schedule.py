"""Experiment 255. Does a more accurate output-side estimate help the joint control?"""
import sys

import numpy as np

from guarded_sequence import ANGLES, CORRS, series
from probe_design import FIELDS, GROUPS, SCALES, solve
from probe_layouts import READS, estimate, paired_map
from seed_report import report


TEST = range(1294200, 1298296)
MODES = ('J', 'U', 'F', 'D', 'Uw', 'Fw', 'Uo', 'Fo')
STATS = ('write', 'read', 'negative', 'raw_write_mse', 'read_mse', 'cross',
         'raw_total_mse', 'write_mse')


def draw(seeds):
    raw = np.stack([np.random.default_rng([seed, 255]).standard_normal((9, 8, 16))
                    for seed in seeds])/4.
    source = raw.reshape(len(seeds), 9, -1)
    groups = []
    for energies in GROUPS.values():
        layouts = []
        for mode in READS:
            y = (paired_map(mode, energies) @ source).reshape(len(seeds), 4, 8, 16)
            layouts.append(np.stack(estimate(y, mode), -1))
        groups.append(np.stack(layouts, 1))
    return np.stack(groups, 1)


def controls(estimates):
    """Add two matched controls per layout U and F, revealing only one energy."""
    truth = np.array([[w, 1.-w] for w, *_ in GROUPS.values()])[None, :, None, :]
    pair = estimates[:, :, :2]
    write = np.where([True, False], pair, truth)
    read = np.where([False, True], pair, truth)
    return np.concatenate([estimates, write, read], 2)


def trial(seeds):
    estimates = draw(seeds)
    ratios = controls(estimates)
    # The 254 solver returns J, T, M and all requested calibrations. Keep J
    # as a common reference. The fixed alternatives T and M are not tested.
    panel = np.concatenate([solve(series(seeds, 0, 16, a), ratios) for a in ANGLES], 1)
    return np.take(panel, [0, *range(3, 10)], axis=-2), estimates


def metrics(panel, estimates):
    if (panel.shape[1:] != (4, 2, 4, 8, 3) or estimates.shape != (len(panel), 4, 3, 2)
            or not np.isfinite(panel).all() or not np.isfinite(estimates).all()):
        raise ValueError('invalid layout panel')
    if (np.max(abs(estimates[:, :, 1, 1]-estimates[:, :, 2, 1])) > 1.e-10
            or np.max(abs(estimates[:, 3, 1]-estimates[:, 3, 2])) > 1.e-10
            or np.max(abs(panel[:, :, :, 1, 6:]-panel[:, :, :, 2, 6:])) > 1.e-9
            or np.max(abs(panel[:, :, :, 3, 2]-panel[:, :, :, 3, 3])) > 1.e-9):
        raise ArithmeticError('identical estimators or matched controls differ')
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        for j, sigma in enumerate(SCALES):
            for k, group in enumerate(GROUPS):
                tag = f'a={a:.2f} r={r:+.1f} sigma={sigma:.2f} {group}'
                x = panel[:, i, j, k]
                loss = dict(zip(MODES, x[..., 0].T, strict=True))
                for name, values in zip(MODES, x.transpose(1, 2, 0), strict=True):
                    for field, vector in zip(FIELDS, values, strict=True):
                        desc[tag+' '+name, field] = vector
                for left, right in (('F', 'U'), ('D', 'F'), ('Fw', 'Uw'), ('Fo', 'Uo')):
                    if (left, group) in (('D', 'N'), ('Fo', 'L'), ('Fo', 'P')):
                        continue
                    primary[tag+' '+left+'_minus_'+right] = loss[left]-loss[right]
    for i, (group, (w, *_)) in enumerate(GROUPS.items()):
        for j, name in enumerate(READS):
            raw, read = estimates[:, i, j].T
            dw, do = raw-w, read-(1.-w)
            values = (raw, read, raw < 0., dw**2, do**2, dw*do, (dw+do)**2,
                      (np.maximum(raw, 0.)-w)**2)
            for key, vector in zip(STATS, values, strict=True):
                desc[group+' '+name, key] = vector
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=255, count_repeats=True)
