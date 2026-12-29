"""Experiment 253. What changes when noise enters a protected write instead of its read?"""
import sys

import numpy as np

from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from noise_location import Choice, Location
from noise_regret import protected_history
from query_moments import outer
from seed_report import report
from trace_read import dot


TEST = range(1285800, 1289896)
WRITES = (0., .25, .50, .75, 1.)
MODES = 'JCTRWME'
FIELDS = ('loss', 'latest', 'past', 'gate', 'response', 'above')
CHECKS = ('supporting', 'minimum_worst', 'crossing', 'in_range',
          'crossing_gap', 'uncertified', 'disagreements', 'prediction_dot', 'nonpositive')


def evaluate(keys):
    state, archive, key, anchor, baseline = protected_history(keys)
    args = dict(alpha=ALPHA, corr=np.array(CORRS)[None, :, None])
    model = Location.create(Profile.create(state, archive, key, anchor, **args))
    w = np.asarray(WRITES)[:, None, None]
    j, c = model.optima(w, bounded=True)
    t = model.choose_write(model.choose_gate(dot(key, baseline), w), w)
    e, supporting, lower = model.minimax()
    fixed = [Choice(*(x[i] for x in j)) for i in (0, -1, 2)]
    controls = Choice(*(np.stack(np.broadcast_arrays(*x))
                        for x in zip(j, c, t, *fixed, e, strict=True)))
    z, y = model.direction(controls), controls.gate
    if (np.max(abs(dot(z, anchor))) > 1.e-9 or np.max(abs(dot(z, key)-controls.response)) > 1.e-9
            or np.min(c.response) < 0. or np.max(c.response) > 1.):
        raise ArithmeticError('lost a constraint on a protected write')

    # Independent residual noise propagates into every query through z.
    end = state.advance(key, z, **args)
    second = end.gram+w[..., None, None]*outer(z, z)
    past = archive.advance(key, z, **args).score(second)+(1.-w)
    current = 1.+y*(y*(dot(key, (second @ key[..., None])[..., 0])+(1.-w))
                   -2.*dot(key, end.recent))
    loss = current+past
    regret = loss-loss[0]
    formula = model.value(controls, w)-model.value(j, w)
    if (np.max(abs(regret-formula)) > 1.e-9 or regret.min() < -1.e-9
            or np.max(abs(regret[-1, [0, -1]]-lower)) > 1.e-9
            or np.max(regret[-1]-lower) > 1.e-9
            or np.max(lower-np.maximum(regret[3:6, 0], regret[3:6, -1])) > 1.e-9):
        raise ArithmeticError('optimality, decomposition or minimax check failed')
    result = np.stack((loss, current, past, y, controls.response,
                       controls.response > 1.+1.e-9), -1)
    threshold = model.crossing()
    inside = (threshold >= 0.) & (threshold <= 1.)
    point = np.clip(threshold, 0., 1.)
    at_one = Choice(np.full_like(point, .5), np.ones_like(point), model.split(point)[0])
    diff = model.value(at_one, point)-model.value(model.optima(point), point)
    if np.min(diff) < -1.e-9:
        raise ArithmeticError('a feasible response beat the computed optimum')
    magnitude = abs(j.response)
    if np.any((magnitude[1:] > 1.+1.e-9) & (magnitude[:-1] <= 1.-1.e-9)):
        raise ArithmeticError('a second crossing of unit response is impossible')
    failures = (((threshold > w+1.e-9) & (magnitude < 1.-1.e-9)) |
                ((threshold < w-1.e-9) & (magnitude > 1.+1.e-9)))
    b = 1.-model.model.share*model.model.cost.energy
    checks = (supporting, lower, threshold, inside, np.where(inside, diff, 0.),
              inside & (diff > 1.e-9), failures.sum(0), b, (j.response <= 0.).sum(0))
    return result.transpose(2, 3, 1, 0, 4), np.stack(checks, -1)


def trial(seeds):
    blocks = [evaluate(series(seeds, 0, 16, a)) for a in ANGLES]
    return tuple(np.concatenate(x, 1) for x in zip(*blocks, strict=True))


def metrics(panel, bounds):
    if (panel.shape[1:] != (4, 5, 7, 6) or bounds.shape != (len(panel), 4, len(CHECKS))
            or not np.isfinite(panel).all() or not np.isfinite(bounds).all()):
        raise ValueError('invalid noise partition panel')
    primary, desc = {}, {}
    for i, (a, r) in enumerate((a, r) for a in ANGLES for r in CORRS):
        case = f'a={a:.2f} r={r:+.1f}'
        x = panel[:, i]
        loss = dict(zip(MODES, x[..., 0].transpose(2, 0, 1), strict=True))
        for j, w in enumerate(WRITES):
            tag = case+f' w={w:.2f}'
            for k, mode in enumerate(MODES):
                for name, value in zip(FIELDS, x[:, j, k].T, strict=True):
                    desc[tag+' '+mode, name] = value
            for left, right in ('TJ', 'TR', 'TE', 'RW'):
                if j == 0 and right == 'R':
                    continue  # All-read R is exactly J here.
                primary[f'{tag} {left}_minus_{right}'] = (loss[left]-loss[right])[:, j]
            primary[tag+' response_minus_one'] = x[:, j, 0, 4]-1.
            for k, name in enumerate(FIELDS[:3]):
                primary[f'{tag} {name}_C_minus_J'] = x[:, j, 1, k]-x[:, j, 0, k]
        for name, values in zip(CHECKS, bounds[:, i].T, strict=True):
            desc[case, name] = values
        primary[case+' crossing_minus_half'] = bounds[:, i, 2]-.5
        primary[case+' crossing_minus_one'] = bounds[:, i, 2]-1.
        for mode in 'RWM':
            regrets = loss[mode]-loss['J']
            worst = np.maximum(regrets[:, 0], regrets[:, -1])
            desc[case+' '+mode, 'worst'] = worst
            primary[f'{case} worst_{mode}_minus_E'] = worst-bounds[:, i, 1]
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        result = metrics(*(np.concatenate(x) for x in zip(*batches, strict=True)))
        report(sys.stdout, out, TEST, *result, rng_seed=253, count_repeats=True)
