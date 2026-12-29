"""Experiment 251. Calibrate the last protected write from independent noisy observations."""
import sys

import numpy as np

from dated_rank import compress
from dated_sketch import amplify
from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from noise_choice import best, estimate, robust
from query_moments import Archive, StateMoments
from seed_report import report
from trace_read import dot


TEST = range(1277400, 1281496)
SIGMAS = (.10, .30, .60, 1., 2.)
LOW, HIGH = .09, 1.
MODES = 'STJVMENCH'
FIELDS = ('loss', 'gate', 'response')
PAIRS = ('SN', 'TN', 'VN', 'EN', 'NC', 'NH', 'SH', 'TH')


def samples(seeds):
    """Independent pair of noisy reads at each scale, coupled across scales."""
    noise = np.stack([np.random.default_rng([seed, 251]).normal(size=(2, 16, 16))
                      for seed in seeds], 1)/4.
    scale = np.asarray(SIGMAS)[:, None, None, None]
    return estimate(scale*noise[0], scale*noise[1])


def terminal(state, archive, key, anchor, baseline, estimates):
    args = dict(alpha=ALPHA, corr=np.array(CORRS)[None, :, None])
    profile = Profile.create(state, archive, key, anchor, **args)
    sigma = np.asarray(SIGMAS)[:, None, None]
    truth = best(profile, sigma**2)
    row, matrix = (x[..., None] for x in estimates)
    # S solves for the write with an open gate, T fixes the initial read gate.
    first = profile.direction(1.)
    seq = profile.gate(first, sigma)
    reverse = profile.gate(baseline, sigma)
    fixed = best(profile, LOW)
    midpoint = best(profile, (LOW+HIGH)/2.)
    minimax = robust(profile, LOW, HIGH)
    calibrated = (best(profile, row), best(profile, np.clip(row, LOW, HIGH)),
                  best(profile, matrix))
    gates = np.stack(np.broadcast_arrays(seq, reverse, truth, fixed, midpoint,
                                         minimax, *calibrated))
    z = profile.direction(gates)
    z[0] = first
    if np.max(abs(dot(z, anchor))) > 1.e-9:
        raise ArithmeticError('unprotected terminal write')
    end = state.advance(key, z, **args)
    past = archive.advance(key, z, **args).score(end.gram)+sigma**2
    current = 1.+gates*(gates*(dot(key, (end.gram @ key[..., None])[..., 0])+sigma**2)
                        -2.*dot(key, end.recent))
    loss = current+past
    excess = profile.old_excess(z)+profile.latest(z, gates, sigma)
    optimal = profile.value(truth, sigma)
    regret = loss-loss[2]
    if (np.max(abs(regret-excess+optimal)) > 1.e-9 or regret.min() < -1.e-9
            or np.max(loss[7, 1:4]-loss[6, 1:4]) > 1.e-9
            or np.max(abs(loss[3, 1]-loss[2, 1])) > 1.e-9):
        raise ArithmeticError('inconsistent loss or projection onto the interval')
    worst = np.maximum(regret[:, 1], regret[:, 3])
    if (np.max(worst[5]-np.minimum(worst[3], worst[4])) > 1.e-9
            or np.max(regret[5, 2]-worst[5]) > 1.e-9):
        raise ArithmeticError('invalid minimax regret')
    return np.stack((loss, gates, dot(z, key)), -1).transpose(2, 3, 1, 0, 4)


def protected_history(keys):
    """State, past statistics and baseline for the unperformed last write."""
    n, steps, d = keys.shape
    state = StateMoments.empty(n, 1, d)
    archive = Archive.empty(n, 1, d)
    sketch = amplify(compress(keys[:, :63], 8), 6)
    anchor = keys[:, 63]
    rates = np.array(CORRS)[None, :, None]
    for i, k in enumerate(keys.transpose(1, 0, 2)):
        current = k[:, None]
        if i < 64:
            z = current*(.5 if i < 63 else 1.)
        else:
            z = sketch.direction(k, anchor)[:, None]
            if i == steps-1:
                if (archive.count, sketch.count) != (505, 505):
                    raise ValueError('expected 505 weighted queries')
                return state, archive, current, anchor[:, None], z
            sketch = sketch.append(k)
        corr = .6 if i < 64 else rates
        state = state.advance(current, z, alpha=ALPHA, corr=corr)
        archive = archive.advance(current, z, alpha=ALPHA, corr=corr)
        if i == 63:
            archive = Archive(*(6*x for x in archive))
        else:
            archive = archive.append(current, state.recent)
    raise ValueError('missing terminal key')


def evaluate(keys, estimates):
    return terminal(*protected_history(keys), estimates)


def trial(seeds):
    estimates = samples(seeds)
    data = np.concatenate([evaluate(series(seeds, 0, 16, a), estimates) for a in ANGLES], 1)
    return data, np.stack(estimates, -1).transpose(1, 0, 2)


def metrics(panel, estimates):
    if (panel.shape[1:] != (4, 5, 9, 3) or estimates.shape != (len(panel), 5, 2)
            or not np.isfinite(panel).all() or not np.isfinite(estimates).all()):
        raise ValueError('invalid calibration panel')
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        case = f'a={a:.2f} r={r:+.1f}'
        loss = dict(zip(MODES, panel[:, i, :, :, 0].transpose(2, 0, 1), strict=True))
        for j, sigma in enumerate(SIGMAS):
            tag = case+f' sigma={sigma:.2f}'
            for k, mode in enumerate(MODES):
                for name, x in zip(FIELDS, panel[:, i, j, k].T, strict=True):
                    desc[tag+' '+mode, name] = x
            for left, right in PAIRS:
                primary[f'{tag} {left}_minus_{right}'] = loss[left][:, j]-loss[right][:, j]
            primary[tag+' over80'] = (.2*loss['N']+.8*loss['J']-loss['H'])[:, j]
        for mode in 'VME':
            desc[case+' '+mode, 'worst'] = (loss[mode]-loss['J'])[:, [1, 3]].max(1)
        for mode in 'VM':
            primary[f'{case} worst_{mode}_minus_E'] = (desc[case+' '+mode, 'worst']
                                                       -desc[case+' E', 'worst'])
    for j, sigma in enumerate(SIGMAS):
        label = f'sigma={sigma:.2f}'
        row, matrix = estimates[:, j].T
        for name, x in zip(('row', 'matrix', 'below', 'above'),
                           (row, matrix, row < LOW, row > HIGH), strict=True):
            desc[label, name] = x
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=251, count_repeats=True)
