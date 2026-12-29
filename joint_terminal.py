"""Experiment 250. Combine protected writing with gating the latest read."""
import sys

import numpy as np

from dated_rank import compress
from dated_sketch import amplify
from gate_profile import Profile
from guarded_sequence import ALPHA, ANGLES, CORRS, series
from guarded_write import optimal
from key_history import KeyHistory
from prefix_history import repeated
from query_moments import Archive, StateMoments
from seed_report import report
from trace_read import dot

TEST = range(1273200, 1277296)
SIGMAS = (0., .30, 1.)
PATHS = ('A', 'B')
MODES = 'ROWSTCJ'
FIELDS = ('loss', 'new', 'past', 'gate', 'response', 'length2')


def terminal(state, history, key, anchor, corr, baseline):
    args = dict(alpha=ALPHA, corr=corr)
    cost = Profile.create(state, history, key, anchor, **args)
    sigma = np.array(SIGMAS)[:, None, None, None]
    raw = np.broadcast_to(baseline, (len(SIGMAS), *cost.old_best.shape))
    one = np.ones(raw.shape[:-1])
    y = cost.gate(raw, sigma)
    x = cost.direction(one)
    together, limited, bound = cost.optima(sigma)
    gate = np.stack([one, y, one, cost.gate(x, sigma), y, limited, together])
    z = np.stack([raw, raw, x, x, cost.direction(y), bound, cost.direction(together)])
    if np.max(abs(dot(z, anchor))) > 1.e-9:
        raise ArithmeticError('terminal write changed the protected direction')
    if np.max(abs(x-cost.cost.direction())) > 1.e-8:
        raise ArithmeticError('inconsistent ungated write')
    impact = dot(bound, key)
    if (impact < -1.e-9).any() or (impact > 1.+1.e-9).any():
        raise ArithmeticError('limited response outside unit interval')
    # Score unprofiled moments, including both observations of the noisy state.
    end = state.advance(key, z, **args)
    past = history.advance(key, z, **args).score(end.gram)+sigma**2
    second = dot(key, (end.gram @ key[..., None])[..., 0])
    current = 1.+gate*(gate*(second+sigma**2)-2.*dot(key, end.recent))
    loss = current+past
    extra = cost.old_excess(z)
    best = cost.value(together, sigma)
    if (np.max(abs(current-cost.latest(z, gate, sigma))) > 1.e-9
            or np.max(abs(current[-1]+extra[-1]-best)) > 1.e-9
            or np.max(abs(loss-loss[-1]-current-extra+best)) > 1.e-9
            or np.min(loss[:2]-loss[-2]) < -1.e-9
            or np.min(loss-loss[-1]) < -1.e-9):
        raise ArithmeticError('minimum or decomposition mismatch')
    panel = np.stack([loss, current, past, gate, dot(key, z), dot(z, z)], -1)
    return panel.transpose(2, 3, 4, 1, 0, 5)


def evaluate(keys):
    n, steps, d = keys.shape
    state = StateMoments.empty(n, 1, 1, d)
    history = Archive.empty(n, 1, 1, d)
    full = repeated(KeyHistory.collect(keys[:, :63]), 6)
    short = amplify(compress(keys[:, :63], 8), 6)
    m = keys[:, 63]
    r = np.array(CORRS)[None, :, None, None]
    for t, k in enumerate(keys.transpose(1, 0, 2)):
        current = k[:, None, None]
        if t <= 63:
            z = current*(.5 if t < 63 else 1.)
            state = state.advance(current, z, alpha=ALPHA, corr=.6)
            history = history.advance(current, z, alpha=ALPHA, corr=.6)
            if t < 63:
                history = history.append(current, state.recent)
            else:
                history = Archive(*(6*x for x in history))
            continue
        z = np.stack([optimal(k, m, full.cost()), short.direction(k, m)], 1)[:, None]
        if t == steps-1:
            if (history.count, short.count, full.count) != (505, 505, 505):
                raise ValueError('expected 505 weighted queries')
            return terminal(state, history, current, m[:, None, None], r, z)
        if np.max(abs(dot(z, m[:, None, None]))) > 1.e-10:
            raise ArithmeticError('intermediate direction is not protected')
        state = state.advance(current, z, alpha=ALPHA, corr=r)
        history = history.advance(current, z, alpha=ALPHA, corr=r).append(current, state.recent)
        full, short = full.append(k), short.append(k)
    raise ValueError('missing terminal write')


def trial(seeds):
    return np.concatenate([evaluate(series(seeds, 0, 16, a)) for a in ANGLES], 1)


def metrics(panel):
    if panel.shape[1:] != (4, 2, 3, 7, 6):
        raise ValueError('incomplete write and gate panel')
    primary, desc = {}, {}
    for i, (angle, corr) in enumerate((a, r) for a in ANGLES for r in CORRS):
        case = f'a={angle:.2f} r={corr:+.1f}'
        for j, history in enumerate(PATHS):
            base = case+' '+history
            selected = panel[:, i, j]
            calibrated = selected[:, 1, -1]
            for h, sigma in enumerate(SIGMAS):
                label = base+f' sigma={sigma:.2f}'
                row = selected[:, h]
                for k, mode in enumerate(MODES):
                    for f, y in zip(FIELDS, row[:, k].T, strict=True):
                        desc[label+' '+mode, f] = y
                loss = dict(zip(MODES, row[:, :, 0].T, strict=True))
                raw, out, write, seq, reverse, limited, joint = loss.values()
                desc[label, 'J_above'] = row[:, -1, 4] > 1.+1.e-8
                desc[label, 'C_full'] = abs(row[:, -2, 4]-1.) <= 1.e-8
                desc[label, 'J_open'] = row[:, -1, 3] >= 1.-1.e-8
                if h == 0:
                    primary[base+' R_minus_W'] = raw-write
                else:
                    for a, b in ('RO', 'OW', 'ST', 'SJ', 'TJ', 'SC', 'CJ'):
                        primary[label+f' {a}_minus_{b}'] = loss[a]-loss[b]
                    primary[label+' interaction'] = raw-out-write+joint
                    primary[label+' over80'] = (limited-joint)-.8*(seq-joint)
                    for k in (1, 2):
                        primary[label+' '+FIELDS[k]+'_C_minus_J'] = row[:, -2, k]-row[:, -1, k]
                    primary[label+' response_minus_one'] = row[:, -1, 4]-1.
                if h != 1:
                    # Hold both decisions fixed at sigma=.30 under a different noise level.
                    frozen = calibrated[:, 0]+(sigma**2-.09)*(1.+calibrated[:, 3]**2)
                    desc[label, 'frozen'] = frozen
                    primary[label+' V_minus_S'] = frozen-seq
                    primary[label+' V_minus_J'] = frozen-joint
        for h, sigma in enumerate(SIGMAS):
            for mode in ('RW' if not h else 'OCJ'):
                k = MODES.index(mode)
                primary[case+f' sigma={sigma:.2f} {mode}_A_minus_B'] = (
                    panel[:, i, 0, h, k, 0]-panel[:, i, 1, h, k, 0])
    return primary, desc


if __name__ == '__main__':
    batches = []
    for i in range(0, len(TEST), 32):
        batches.append(trial(TEST[i:i+32]))
        if len(batches) % 8 == 0:
            print(i+32, 'seeds', file=sys.stderr, flush=True)
    with open(sys.argv[1], 'w', newline='') as out:
        report(sys.stdout, out, TEST, *metrics(np.concatenate(batches)),
               rng_seed=250, count_repeats=True)
