"""Experiment 252. Signed measurements with shared noise before or after a query."""
import sys

import numpy as np

from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from noise_choice import best, robust
from noise_regret import protected_history
from seed_report import report
from signed_probes import contrast, orientations
from trace_read import dot


TEST = range(1281600, 1285696)
SIGMAS = (.5, 1.)
MODES = 'JTDHBAMPE'
FIELDS = ('loss', 'gate', 'response')
PAIRS = ('TD', 'HT', 'HB', 'HA', 'AB', 'TB', 'BD', 'HM', 'MP', 'TP', 'TM')


def samples(seeds):
    """Couple independent errors in the original row coordinates, before signing.

    D uses independent errors only. Shared variance .75 is either all before
    (H), all after (B, A), or divided evenly (M, P). Positive repeats coincide
    across all three configurations. No calibration observation is written.
    """
    before, after, left, right = np.stack([
        np.random.default_rng([seed, 252]).standard_normal((4, 16, 16))
        for seed in seeds], axis=1)/4.

    def measure(f, h, flips):
        s = orientations(16, flips)
        shared = np.sqrt(f)*before
        bias = np.sqrt(h)*after
        scale = np.sqrt(1.-f-h)
        first = shared+bias+scale*left
        second = s[:, None]*(shared+scale*right)+bias
        return contrast(first, second, s)

    independent = measure(0., 0., 0)
    same = measure(.75, 0., 0)
    groups = []
    for f in (0., .375, .75):
        same_sign = measure(f, .75-f, 0)
        half = measure(f, .75-f, 8)
        all_rows = measure(f, .75-f, 16)
        if np.max(abs(same_sign-same)) > 1.e-12:
            raise ArithmeticError('a shared term survived positive repeats')
        if f == .75:
            if max(np.max(abs(x-same)) for x in (half, all_rows)) > 1.e-12:
                raise ArithmeticError('upstream noise survived a signed contrast')
        else:
            groups.extend([half, all_rows])
    if np.max(abs(independent-4.*same)) > 1.e-12:
        raise ArithmeticError('expected identical contrasts at matched effective noise')
    ratios = np.stack((independent, same, *groups), -1)
    return ratios[:, None, :]*np.square(SIGMAS)[None, :, None]


def evaluate(keys, estimates):
    state, archive, key, anchor, baseline = protected_history(keys)
    args = dict(alpha=ALPHA, corr=np.array(CORRS)[None, :, None])
    profile = Profile.create(state, archive, key, anchor, **args)
    sigma = np.asarray(SIGMAS)[:, None, None]
    observed = estimates.transpose(2, 1, 0)[..., None]
    j = best(profile, sigma**2)
    t = profile.gate(baseline, sigma)
    e = robust(profile, .25, 1.)
    gates = np.stack(np.broadcast_arrays(j, t, *best(profile, observed), e))
    z = profile.direction(gates)
    if np.max(abs(dot(z, anchor))) > 1.e-9:
        raise ArithmeticError('unprotected terminal write')
    end = state.advance(key, z, **args)
    past = archive.advance(key, z, **args).score(end.gram)+sigma**2
    current = 1.+gates*(gates*(dot(key, (end.gram @ key[..., None])[..., 0])+sigma**2)
                        -2.*dot(key, end.recent))
    loss = current+past
    regret = loss-loss[0]
    reference = profile.value(gates, sigma)-profile.value(j, sigma)
    if np.max(abs(regret-reference)) > 1.e-9 or regret.min() < -1.e-9:
        raise ArithmeticError('inconsistent optimal loss')
    if (np.max(abs(gates[2, 0]-gates[3, 1])) > 1.e-9
            or np.max(abs(regret[-1, 0]-regret[-1, 1])) > 1.e-9):
        raise ArithmeticError('ambiguous readings or equal-regret identity failed')
    return np.stack((loss, gates, dot(z, key)), -1).transpose(2, 3, 1, 0, 4)


def trial(seeds):
    estimates = samples(seeds)
    data = np.concatenate([evaluate(series(seeds, 0, 16, a), estimates) for a in ANGLES], 1)
    return data, estimates


def metrics(panel, estimates):
    if (panel.shape[1:] != (4, 2, 9, 3) or estimates.shape != (len(panel), 2, 6)
            or not np.isfinite(panel).all() or not np.isfinite(estimates).all()):
        raise ValueError('invalid signed calibration panel')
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
            primary[tag+' over80'] = (.2*loss['H']+.8*loss['D']-loss['B'])[:, j]
        primary[case+' low_E_minus_D'] = (loss['E']-loss['D'])[:, 0]
        primary[case+' high_H_minus_E'] = (loss['H']-loss['E'])[:, 1]
    for i, mode in enumerate('DHBAMP'):
        ratio = estimates[:, 1, i]
        desc[mode, 'estimate_ratio'] = ratio
        desc[mode, 'ratio_mse'] = (ratio-1.)**2
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=252, count_repeats=True)
