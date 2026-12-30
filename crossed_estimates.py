"""Experiment 256. Exchange only the output-side estimates between two calibrations."""
import sys

import numpy as np

from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from loss_curvature import Curvature, curvature, prediction
from noise_location import Choice, Location
from noise_regret import protected_history
from probe_design import FIELDS, GROUPS, SCALES
from probe_layouts import READS, estimate, paired_map
from query_moments import outer
from seed_report import report
from trace_read import dot


TEST = range(1298400, 1306592)
MIX = GROUPS['P']
MODES = ('J', 'CU', 'CF', 'CD', 'XF', 'XD', 'KF', 'KD')
CONTRASTS = ('C', 'X', 'K', 'I')


def draw(seeds):
    raw = np.array([[np.random.default_rng([seed, 256, j]).normal(size=(9, 128))
                     for j in (0, 1)] for seed in seeds])/4.
    observations = []
    for name in READS:
        y = (paired_map(name, MIX) @ raw).reshape(len(seeds), 2, 4, 8, 16)
        observations.append(np.stack(estimate(y, name), -1))
    return np.stack(observations, 2)


def controls(estimates):
    """[seed, replicate, layout, energy]. X permutes O without touching W."""
    if estimates.shape[1:] != (2, 3, 2) or not np.isfinite(estimates).all():
        raise ValueError('expected two finite calibrations of three layouts')
    pair = estimates[:, :, 1:]
    crossed = pair.copy()
    crossed[..., 1] = pair[:, ::-1, :, 1]
    known = pair.copy()
    known[..., 1] = 1.-MIX[0]
    return np.concatenate([estimates, crossed, known], 2)


def evaluate(keys, ratios):
    state, archive, key, anchor, _ = protected_history(keys)
    args = dict(alpha=ALPHA, corr=np.asarray(CORRS)[None, :, None])
    profile = Profile.create(state, archive, key, anchor, **args)
    rows = []
    derivatives = []
    for sigma in SCALES:
        total = sigma*sigma
        model = Location.create(profile, total)
        w = MIX[0]*total
        j = model.optima(w)
        derivatives.append(np.stack(curvature(model, w, j), -1))
        raw, read = (total*ratios).reshape(len(keys), 14, 2).transpose(2, 1, 0)
        estimated = model.calibrated(np.maximum(raw, 0.)[..., None], read[..., None])
        choice = Choice(*(np.concatenate([a[None], b], 0)
                          for a, b in zip(j, estimated, strict=True)))
        y, t, _ = choice
        z = model.direction(choice)
        if np.max(abs(dot(z, anchor))) > 1.e-9 or np.max(abs(dot(z, key)-t)) > 1.e-9:
            raise ArithmeticError('protected response mismatch')
        current = state.advance(key, z, **args)
        second = current.gram+w*outer(z, z)
        past = archive.advance(key, z, **args).score(second)+total-w
        latest = 1.+y*(y*(dot(key, (second @ key[..., None])[..., 0])+total-w)
                       -2.*dot(key, current.recent))
        loss = latest+past
        excess = model.value(choice, w)-model.value(j, w)
        if np.min(loss-loss[0]) < -1.e-9 or np.max(abs(loss-loss[0]-excess)) > 1.e-9:
            raise ArithmeticError('oracle or loss decomposition failed')
        # Evaluate separately, then average losses, gates and responses per seed.
        x = np.stack((loss, y, t), -1).transpose(1, 2, 0, 3)
        average = x[:, :, 1:].reshape(len(keys), 2, 2, 7, 3).mean(2)
        rows.append(np.concatenate([x[:, :, :1], average], 2))
    return np.stack(rows, 2), np.stack(derivatives, 2)


def trial(seeds):
    estimates = draw(seeds)
    ratios = controls(estimates)
    parts = [evaluate(series(seeds, 0, 16, a), ratios) for a in ANGLES]
    return (*(np.concatenate(z, 1) for z in zip(*parts, strict=True)), estimates)


def contrasts(x):
    c, crossed, known = (x[:, j]-x[:, j-1] for j in (2, 4, 6))
    return c, crossed, known, c-crossed


def metrics(panel, derivatives, estimates):
    n = len(panel)
    if (panel.shape[1:] != (4, 2, 8, 3) or derivatives.shape != (n, 4, 2, 3)
            or estimates.shape != (n, 2, 3, 2) or not np.isfinite(panel).all()
            or not np.isfinite(derivatives).all()):
        raise ValueError('invalid crossed calibration panel')
    ratios = controls(estimates)
    if (np.max(abs(estimates[:, :, 1, 1]-estimates[:, :, 2, 1])) > 1.e-10
            or np.min(panel[..., 0]-panel[..., :1, 0]) < -1.e-9):
        raise ArithmeticError('shared output estimate or oracle mismatch')
    # Keep W untruncated for the quadratic control variate, whose conditional
    # mean is exact. The evaluated actions themselves still truncate W at zero.
    dw, do = (ratios-np.array([MIX[0], 1.-MIX[0]])).transpose(3, 0, 1, 2)
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        for j, sigma in enumerate(SCALES):
            tag = f'a={a:.2f} r={r:+.1f} sigma={sigma:.2f}'
            x = panel[:, i, j]
            for name, values in zip(MODES, x.transpose(1, 2, 0), strict=True):
                for field, vector in zip(FIELDS, values, strict=True):
                    desc[tag+' '+name, field] = vector
            y = x[:, 0, 1]
            desc[tag, 'boundary'] = (y == 1.) | (y == 0.)
            matrix = Curvature(*derivatives[:, i, j].T)
            if (np.min(np.minimum(matrix.ww, matrix.oo)) < -1.e-10
                    or np.min(matrix.ww*matrix.oo-matrix.wo**2) < -1.e-10):
                raise ArithmeticError('invalid local regret curvature')
            for field, vector in zip(('Gww', 'Gwo', 'Goo'), matrix, strict=True):
                desc[tag, field] = vector
            total = sigma**2
            exact = contrasts(x[:, 1:, 0])
            expanded = Curvature(*(z[:, None, None] for z in matrix))
            local = contrasts(expanded.quadratic(total*dw, total*do).mean(1))
            expected = prediction(matrix, MIX[1]*total, MIX[3]*total, 8, 16)
            desc[tag, 'negative_C_prediction'] = expected[0] < 0.
            for label, value, q, mean in zip(CONTRASTS, exact, local, expected, strict=True):
                primary[tag+' '+label] = value
                primary[tag+' '+label+'_remainder'] = value-q
                primary[tag+' '+label+'_adjusted'] = value-q+mean
                desc[tag, label+'_local'] = q
                desc[tag, label+'_prediction'] = mean
            primary[tag+' X_minus_K'] = exact[1]-exact[2]
            primary[tag+' X_minus_K_adjusted'] = exact[1]-exact[2]-local[1]+local[2]
            primary[tag+' CF_minus_CU'] = x[:, 2, 0]-x[:, 1, 0]
            primary[tag+' CD_minus_CU'] = x[:, 3, 0]-x[:, 1, 0]
    for i, name in enumerate(READS):
        left, right = dw[:, :, i], do[:, :, i]
        desc[name, 'negative'] = (estimates[:, :, i, 0] < 0.).mean(1)
        desc[name, 'write_mse'] = (left**2).mean(1)
        desc[name, 'read_mse'] = (right**2).mean(1)
        desc[name, 'matched_product'] = (left*right).mean(1)
        desc[name, 'crossed_product'] = (left*right[:, ::-1]).mean(1)
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=256, count_repeats=True)
