"""Experiment 254. Can four unknown-signal readings locate both noise sources?"""
import sys

import numpy as np

from four_probes import SIGNS, estimate
from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from noise_location import Choice, Location
from noise_regret import protected_history
from query_moments import outer
from seed_report import report
from trace_read import dot


TEST = range(1290000, 1294096)
# Fractions of total energy: stored, common to four, common to two, independent.
GROUPS = {'L': (.10, .10, .00, .80), 'H': (.45, .10, .35, .10),
          'P': (.45, .45, .00, .10), 'N': (.45, .00, .00, .55)}
SCALES = (.5, 1.)
MODES = 'JTMSBU'
FIELDS = ('loss', 'gate', 'response')
ESTIMATES = ('write', 'read', 'negative', 'write_mse', 'read_mse')


def draw(seeds):
    """Use the same output-side errors across sign designs. The signal cancels."""
    raw = np.stack([np.random.default_rng([seed, 254]).standard_normal((9, 8, 16))
                    for seed in seeds], axis=0)/4.
    stored, common, local, independent = np.split(raw, [2, 3, 5], axis=1)
    pairs = [0, 0, 1, 1]
    groups = []
    for w, c, h, r in GROUPS.values():
        signal = np.sqrt(w)*stored[:, pairs]
        offset = np.sqrt(c)*common+np.sqrt(h)*local[:, pairs]+np.sqrt(r)*independent
        observed = []
        for design, signs in SIGNS.items():
            x = np.asarray(signs)[:, None, None]*signal+offset
            observed.append(np.stack(estimate(x, design), -1))
        groups.append(np.stack(observed, 1))
    return np.stack(groups, 1)


def solve(keys, ratios):
    state, archive, key, anchor, baseline = protected_history(keys)
    args = dict(alpha=ALPHA, corr=np.array(CORRS)[None, :, None])
    profile = Profile.create(state, archive, key, anchor, **args)
    fraction = np.array([weights[0] for weights in GROUPS.values()])[:, None, None]
    panels = []
    for scale in SCALES:
        total = scale**2
        location = Location.create(profile, total)
        w = total*fraction
        j = location.optima(w)
        t = location.choose_write(location.choose_gate(dot(baseline, key), w), w)
        middle = location.optima(.275*total)
        raw, read = (total*ratios).transpose(3, 2, 1, 0)
        calibrated = location.calibrated(np.maximum(raw, 0.)[..., None], read[..., None])
        actions = Choice(*(np.concatenate([np.stack(np.broadcast_arrays(a, b, c)), d], 0)
                           for a, b, c, d in zip(j, t, middle, calibrated, strict=True)))
        z = location.direction(actions)
        y = actions.gate
        if (np.max(abs(dot(anchor, z))) > 1.e-9
                or np.max(abs(dot(key, z)-actions.response)) > 1.e-9):
            raise ArithmeticError('protected response mismatch')
        current = state.advance(key, z, **args)
        second = current.gram+w[..., None, None]*outer(z, z)
        past = archive.advance(key, z, **args).score(second)+total-w
        latest = 1.+y*(y*(dot(key, (second @ key[..., None])[..., 0])+total-w)
                       -2.*dot(key, current.recent))
        loss = latest+past
        check = location.value(actions, w)-location.value(j, w)
        if np.min(loss-loss[0]) < -1.e-9 or np.max(abs(loss-loss[0]-check)) > 1.e-9:
            raise ArithmeticError('known-source control or loss decomposition failed')
        # One fixed policy evaluated in L and H pays its midpoint loss on average.
        paired = location.value(middle, w)[:2].mean(0)
        if np.max(abs(paired-location.value(middle, .275*total))) > 1.e-9:
            raise ArithmeticError('equal-prior midpoint identity failed')
        panels.append(np.stack((loss, y, actions.response), -1).transpose(2, 3, 1, 0, 4))
    return np.stack(panels, 2)


def trial(seeds):
    ratios = draw(seeds)
    return np.concatenate([solve(series(seeds, 0, 16, a), ratios) for a in ANGLES], 1), ratios


def metrics(panel, ratios):
    if (panel.shape[1:] != (4, 2, 4, 6, 3) or ratios.shape != (len(panel), 4, 3, 2)
            or not np.isfinite(panel).all() or not np.isfinite(ratios).all()):
        raise ValueError('invalid four-read panel')
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        for j, sigma in enumerate(SCALES):
            case = f'a={a:.2f} r={r:+.1f} sigma={sigma:.2f}'
            x = panel[:, i, j]
            loss = dict(zip(MODES, x[..., 0].transpose(2, 0, 1), strict=True))
            for k, group in enumerate(GROUPS):
                tag = case+' '+group
                for m, name in enumerate(MODES):
                    for field, values in zip(FIELDS, x[:, k, m].T, strict=True):
                        desc[tag+' '+name, field] = values
                for left in 'SBT':
                    primary[tag+' '+left+'_minus_U'] = (loss[left]-loss['U'])[:, k]
                if k < 2:
                    primary[tag+' T_minus_J'] = (loss['T']-loss['J'])[:, k]
            primary[case+' pair_B_minus_M'] = (loss['B']-loss['M'])[:, :2].mean(1)
            primary[case+' pair_M_minus_U'] = (loss['M']-loss['U'])[:, :2].mean(1)
            gap = loss['B']-loss['U']
            primary[case+' interaction'] = gap[:, 1]-gap[:, 2]
    for k, (group, (w, *_)) in enumerate(GROUPS.items()):
        for j, name in enumerate(SIGNS):
            raw, read = ratios[:, k, j].T
            fields = raw, read, raw < 0., (np.maximum(raw, 0.)-w)**2, (read-(1.-w))**2
            for key, value in zip(ESTIMATES, fields, strict=True):
                desc[group+' '+name, key] = value
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=254, count_repeats=True)
